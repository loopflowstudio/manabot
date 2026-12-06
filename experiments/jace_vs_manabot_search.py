"""Replay-verified Jace S2 and mirror duels on two frozen TLA checkpoints.

The two S2 frontiers own native branches. The shared search loop alone decides
how to split them, allocate the remaining leaves, value cutoffs and back up.
Etude records one complete crossed deal per result.
"""

from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import dataclass, field, replace
from decimal import Decimal
from hashlib import sha256
from itertools import islice
import os
from pathlib import Path
import platform
from time import perf_counter
from typing import Literal
from uuid import uuid4

from etude.eval.records import Benchmark, CheckpointPlayer, Environment, Match, Seating
from etude.eval.result import Result, Row
from etude.jobs import EvalJob, ExperimentState
from etude.report import Matches, Matrix, Report, Score, markdown_file
import numpy as np

from experiments.search_sweep import CHAMPION_CHECKPOINT, GPU_CHECKPOINT
from manabot.backends.inference import load_evaluator, select_device
from manabot.env.match import Match as EngineMatch
from manabot.env.observation import step_buffers
from manabot.eval.tla_trophy_deals import (
    Deal,
    held_out_deal,
    held_out_pairing,
    scoring_sources,
)
from manabot.experiment.setup import machine_setup
from manabot.infra.artifacts import verify_file
from manabot.infra.provenance import source_bundle_sha256
from manabot.model.world import validate_agent_setup
from manabot.policy.game_input import game_input
from manabot.policy.inference import InferenceLayout, PolicyEvaluator, V11Policy
from manabot.recipes.tla_trophy_pools import corpus_input, corpus_path
from manabot.sim.search.mirror_tree import mirror_tree
import managym
from managym.decision import DecisionFrame
from managym.policy import encode_policy_observations
from managym.recording import ScalarCapture, read_record
from managym.replay import walk
from managym.search import (
    FloatArray,
    PhysicalSearchWorld,
    Root,
    physical_search_worlds,
    policy_probabilities,
    regularized_update,
    restrict_prior,
    rollout_values,
    sample_search_target,
)

ARENA = "jace-vs-manabot-search"
type Method = Literal["raw", "flat", "tree", "serial", "vector"]
type Forward = Callable[[managym.ObservationBatch], tuple[np.ndarray, np.ndarray]]
type Load = tuple[managym.GameSnapshot, managym.RestoreOptions]
type Phase = Literal["timing", "screen", "calibration", "confirmation"]


@dataclass(frozen=True)
class Arm:
    method: Method
    worlds: int = 16
    probe: int = 4
    split: int = 2
    rule: Literal["uniform_scaled", "min_p", "nucleus"] = "uniform_scaled"
    backup: Literal["expectimax", "minimax", "mirror"] = "expectimax"
    prior_alpha: float = 0
    beta: float = 1
    greedy_root: bool = False
    greedy_tail: bool = False
    commands: int = 114


S2 = Arm("vector")
QUICK = Arm("flat")
LOOSE = replace(QUICK, beta=0.02)
GREEDY = replace(LOOSE, greedy_root=True)
ARMS = {
    "raw": Arm("raw"),
    "quick": QUICK,
    "loose": LOOSE,
    "greedy-root": GREEDY,
    "greedy-tail": replace(GREEDY, greedy_tail=True),
    "tree": Arm("tree", worlds=2),
    "s2": S2,
    "serial": replace(S2, method="serial"),
    "straight": replace(S2, split=0),
    "minimax": replace(S2, backup="minimax"),
    "mirror-backup": replace(S2, backup="mirror", probe=0),
    "min-p": replace(S2, rule="min_p"),
    "nucleus": replace(S2, rule="nucleus"),
    "prior": replace(S2, prior_alpha=0.02),
    "no-probe": replace(S2, probe=0),
}


def survivors(p: FloatArray, arm: Arm, capacity: int) -> list[int]:
    order = np.argsort(-p, kind="stable")
    if arm.rule == "nucleus":
        keep = order[: 1 + np.searchsorted(np.cumsum(p[order]) + 1e-12, 0.95)]
    elif arm.rule == "min_p":
        keep = order[p[order] >= 0.1 * p[order[0]]]
    else:
        keep = order[p[order] > 0.5 / len(p)]
    return sorted(keep[:capacity].tolist() or [int(order[0])])


@dataclass
class Readings:
    # Slots stay in insertion order, including slots that already terminated.
    live: list[int]
    actors: list[int]
    terminal: dict[int, float]
    batches: list[managym.ObservationBatch]


class SerialFrontier:
    def __init__(self, loads: list[Load], layout: managym.ObservationLayout) -> None:
        self.layout = layout
        self.envs = [snapshot.restore(options) for snapshot, options in loads]

    def fork(self, parents: list[int]) -> None:
        snapshots = {i: self.envs[i].snapshot() for i in set(parents)}
        self.envs.extend(
            snapshots[i].restore(managym.RestoreOptions.exact()) for i in parents
        )

    def step(self, actions: dict[int, int], hero: int) -> Readings:
        obs = []
        result = Readings([], [], {}, [])
        for i, action in sorted(actions.items()):
            child = self.envs[i]
            observation, _, done, cut, _ = child.step(action)
            if cut:
                raise ValueError("truncated S2 branch")
            if done:
                winner = child.winner_index()
                result.terminal[i] = 0.5 if winner is None else float(winner == hero)
            else:
                result.live.append(i)
                result.actors.append(observation.agent.player_index)
                obs.append(observation)
        result.batches = [
            encode_policy_observations(obs[i : i + 256], self.layout)
            for i in range(0, len(obs), 256)
        ]
        return result


@dataclass
class Slots:
    start: int
    size: int
    vector: managym.VectorEnv
    outcomes: dict[str, np.ndarray]


class VectorFrontier:
    def __init__(self, loads: list[Load], layout: managym.ObservationLayout) -> None:
        self.layout = layout
        self.pools: list[Slots] = []
        self.load(loads)

    def load(self, loads: list[Load]) -> None:
        start = sum(pool.size for pool in self.pools)
        for offset in range(0, len(loads), 256):
            group = loads[offset : offset + 256]
            n = len(group)
            snapshot = group[0][0]
            vector = managym.VectorEnv(
                n,
                threads=1,
                skip_trivial=True,
                decision_memory_include_own=snapshot.decision_memory_include_own,
                decision_events=self.layout.policy_history,
            )
            outputs = step_buffers(n)
            vector.set_observation_layout(outputs, self.layout)
            vector.load_slots_into_buffers(
                [managym.SlotLoad.snapshot(i, *load) for i, load in enumerate(group)]
            )
            self.pools.append(Slots(start + offset, n, vector, outputs))

    def fork(self, parents: list[int]) -> None:
        if not parents:
            return
        wanted = set(parents)
        snapshots = {}
        for pool in self.pools:
            mask = [pool.start + i in wanted for i in range(pool.size)]
            if any(mask):
                snapshots.update(
                    {
                        pool.start + i: snap
                        for i, snap in enumerate(pool.vector.snapshot_slots(mask))
                        if snap is not None
                    }
                )
        self.load(
            [(snapshots[parent], managym.RestoreOptions.exact()) for parent in parents]
        )

    def step(self, actions: dict[int, int], hero: int) -> Readings:
        result = Readings([], [], {}, [])
        rows = []
        for pool in self.pools:
            slots = range(pool.start, pool.start + pool.size)
            active = [i in actions for i in slots]
            if not any(active):
                continue
            pool.vector.step_into_buffers([actions.get(i, 0) for i in slots], active)
            if pool.outcomes["truncated"].any():
                raise ValueError("truncated S2 branch")
            actors = pool.vector.current_agent_indices()
            winners = pool.vector.winner_indices()
            views = pool.vector.observation_rows()
            for local, i in enumerate(slots):
                if not active[local]:
                    continue
                if pool.outcomes["terminated"][local]:
                    winner = winners[local]
                    result.terminal[i] = 0.5 if winner < 0 else float(winner == hero)
                else:
                    result.live.append(i)
                    result.actors.append(actors[local])
                    rows.append(views[local])
        for at in range(0, len(rows), 256):
            group = rows[at : at + 256]
            batch = group[0][0]
            if batch.batch_size != len(group) or any(
                src is not batch or pos != i for i, (src, pos) in enumerate(group)
            ):
                batch = batch.gather(group)
            result.batches.append(batch)
        return result


def selective_values(
    arm: Arm,
    worlds: list[PhysicalSearchWorld],
    n: int,
    hero: int,
    layout: managym.ObservationLayout,
    forward: Forward,
    seed: int,
    offset: int,
) -> tuple[np.ndarray, int, int]:
    """Return per-world, per-offer hero win probabilities in Jace's [0,1] units."""
    loads = [
        (
            world.snapshot,
            managym.RestoreOptions.exact(
                reseed=(seed * 1_000_003 + (offset + w) * 9973) % (1 << 64)
            ),
        )
        for w, world in enumerate(worlds)
        for _ in range(n)
    ]
    frontier = (SerialFrontier if arm.method == "serial" else VectorFrontier)(
        loads, layout
    )
    trees = list(range(len(loads)))
    counts = [1] * len(trees)
    # A split creates new value nodes. The first child inherits its parent's native slot.
    nodes = trees.copy()
    values = [float("nan")] * len(trees)
    splits: list[tuple[int, bool, FloatArray, list[int]]] = []
    actions = {i: i % n for i in trees}
    commands = 0
    for ply in range(1, 25):
        commands += len(actions)
        read = frontier.step(actions, hero)
        for slot, score in read.terminal.items():
            values[nodes[slot]] = score
        if not read.live:
            break
        probabilities, estimates = [], []
        for batch in read.batches:
            logits, critic = forward(batch)
            probabilities.extend(policy_probabilities(logits, batch.action_counts))
            estimates.extend(critic)
        actions = {}
        parents = []
        for slot, actor, p, v in zip(
            read.live, read.actors, probabilities, estimates, strict=True
        ):
            if ply == 24:
                values[nodes[slot]] = (1 + (v if actor == hero else -v)) / 2
                continue
            tree = trees[slot]
            kept = (
                survivors(p, arm, 5 - counts[tree])
                if ply <= arm.split and counts[tree] < 4
                else [int(p.argmax())]
            )
            actions[slot] = kept[0]
            if len(kept) > 1:
                children = list(range(len(values), len(values) + len(kept)))
                splits.append((nodes[slot], actor == hero, p[kept], children))
                values.extend([float("nan")] * len(kept))
                nodes[slot] = children[0]
                counts[tree] += len(kept) - 1
                for action, node in zip(kept[1:], children[1:], strict=True):
                    parents.append(slot)
                    actions[len(nodes)] = action
                    nodes.append(node)
                    trees.append(tree)
        frontier.fork(parents)
    for node, maximizing, p, children in reversed(splits):
        q = [values[c] for c in children]
        if arm.backup == "mirror":
            # Mirror optimizes signed returns from the acting chooser's perspective.
            signed = (2 * np.asarray(q) - 1) * (1 if maximizing else -1)
            target = regularized_update(
                p / p.sum(), signed, np.full_like(p, 1 / len(p)), alpha=0.02, beta=1
            )
            values[node] = float(np.average(q, weights=target))
        elif maximizing:
            values[node] = max(q)
        elif arm.backup == "minimax":
            values[node] = min(q)
        else:
            values[node] = float(np.average(q, weights=p))
    matrix = np.array(values[: len(loads)]).reshape(len(worlds), n)
    if not np.all((matrix >= 0) & (matrix <= 1)):
        raise ValueError("S2 returned invalid hero win probabilities")
    return matrix, commands, len(splits)


@dataclass
class Choice:
    action: int
    commands: int = 0
    worlds: int = 0
    splits: int = 0
    values: list[float] = field(default_factory=list)


def search(
    arm: Arm,
    env: managym.Env,
    hero: int,
    prior: FloatArray,
    layout: managym.ObservationLayout,
    forward: Forward,
    seed: int,
) -> Choice:
    top = int(prior.argmax())
    if arm.method == "raw":
        return Choice(sample_search_target(prior, seed=seed))
    if arm.method != "flat" and prior[top] >= 0.98:
        return Choice(top)

    def draws() -> Iterator[PhysicalSearchWorld]:
        frame = DecisionFrame.from_json(env.semantic_decision_frame_json())
        yield from physical_search_worlds(
            env,
            frame,
            env.semantic_viewer_state_hash(frame.actor),
            seed=seed,
            check=lambda: None,
        )

    samples = draws()
    if arm.method == "flat":
        restricted, actions = restrict_prior(prior, 0.01)
        if len(actions) == 1:
            return Choice(actions[0])
        worlds = list(islice(samples, arm.worlds))
        root = Root.from_physical_worlds(hero, worlds, actions)

        def tail(batch: managym.ObservationBatch) -> tuple[np.ndarray, np.ndarray]:
            logits, values = forward(batch)
            if arm.greedy_tail:
                greedy = np.full_like(logits, -np.inf)
                for i, count in enumerate(batch.action_counts):
                    greedy[i, logits[i, :count].argmax()] = 0
                return greedy, values
            return logits, values

        (result,) = rollout_values(
            [root], tail, layout, depth=12, threads=1, check=lambda: None
        )
        q = np.full_like(prior, np.nan)
        q[actions] = result.pooled
        target = regularized_update(
            restricted, q, np.full_like(q, 1 / len(q)), alpha=0.02, beta=arm.beta
        )
        action = (
            int(target.argmax())
            if arm.greedy_root
            else sample_search_target(target, seed=seed)
        )
        return Choice(action, int(result.commands.sum()), len(worlds))
    if arm.method == "tree":

        def evaluate(
            batch: managym.ObservationBatch,
        ) -> tuple[list[FloatArray], np.ndarray]:
            logits, v = forward(batch)
            return policy_probabilities(logits, batch.action_counts), v

        snaps = [s.snapshot for s in islice(samples, arm.worlds)]
        tree = mirror_tree(
            snaps,
            prior,
            layout,
            evaluate,
            lambda p: p,
            budget=arm.commands,
            depth=24,
            seed=seed,
            restore=managym.RestoreOptions._rollout(),
            skip_trivial=True,
            include_own=snaps[0].decision_memory_include_own,
            check=lambda: None,
        )
        return Choice(
            sample_search_target(tree.policy, seed=seed), tree.commands, len(snaps)
        )

    first = min(arm.probe or arm.worlds, arm.worlds)
    choice = Choice(top)
    total = np.zeros_like(prior)
    for count in (first, arm.worlds - first):
        if not count:
            continue
        matrix, work, splits = selective_values(
            arm,
            list(islice(samples, count)),
            len(prior),
            hero,
            layout,
            forward,
            seed,
            choice.worlds,
        )
        total += matrix.sum(axis=0)
        choice.worlds += count
        choice.commands += work
        choice.splits += splits
        q = total / choice.worlds
        scores = q + arm.prior_alpha * np.log(np.maximum(prior, 1e-8))
        choice.action = max(range(len(prior)), key=lambda i: (scores[i], prior[i]))
        choice.values = q.tolist()
        if (
            choice.action == top
            and prior[top] >= 0.90
            and np.diff(np.sort(q)[-2:])[0] >= 0.05
        ):
            break
    return choice


class Panel(Deal):
    phase: Phase
    backend: Literal["mlx", "cuda"]
    calibration_host: str | None = None
    # These become part of Etude's match identity even on repeated timing passes.
    timing_arms: tuple[str, ...] = ()


def allocated(name: str) -> Arm:
    base, _, count = name.partition("@")
    arm = ARMS[base]
    if count:
        allocation = int(count)
        if allocation < 1 or base not in ("s2", "quick", "loose", "tree"):
            raise ValueError(f"invalid allocation {name}")
        arm = replace(arm, **{"commands" if base == "tree" else "worlds": allocation})
    return arm


def timed_choice(
    arm: Arm,
    model: PolicyEvaluator[V11Policy],
    env: managym.Env,
    obs: managym.Observation,
    seed: int,
) -> tuple[Choice, Row]:
    calls = rows = 0
    started = perf_counter()
    layout = model.policy.observation_space.layout

    def forward(batch: managym.ObservationBatch) -> tuple[np.ndarray, np.ndarray]:
        nonlocal calls, rows
        calls += 1
        rows += batch.batch_size
        return model.forward(model.prepare(batch))

    batch = encode_policy_observations([obs], layout)
    logits, _ = forward(batch)
    (prior,) = policy_probabilities(logits, batch.action_counts)
    if len(prior) != len(obs.action_space.actions):
        raise ValueError("checkpoint did not cover the native offers")
    choice = search(arm, env, obs.agent.player_index, prior, layout, forward, seed)
    elapsed = perf_counter() - started
    return choice, {
        "seconds": elapsed,
        "action": choice.action,
        "seed": str(seed),
        "simulated_commands": choice.commands,
        "worlds": choice.worlds,
        "splits": choice.splits,
        "skip": arm.method != "raw" and choice.worlds == 0,
        "calls": calls,
        "rows": rows,
        "offers": len(prior),
        "max_prior": float(prior.max()),
        "selected_prior": float(prior[choice.action]),
        "override": choice.action != int(prior.argmax()),
        "rare_root": bool(
            len(prior) >= 3 and prior.max() < 0.98 and prior.min() < 0.01
        ),
    }


def play(match: Match[Panel]) -> Result:
    match_started = perf_counter()
    deal = Panel.model_validate(match.config)
    if deal.calibration_host and platform.node() != deal.calibration_host:
        raise ValueError(
            f"confirmation requires calibration host {deal.calibration_host}, got {platform.node()}"
        )
    left, right = match.players
    if (
        not isinstance(left, CheckpointPlayer)
        or not isinstance(right, CheckpointPlayer)
        or left.checkpoint != right.checkpoint
    ):
        raise ValueError("both seats require the same frozen checkpoint")
    ref = left.checkpoint
    assert ref.artifact.sha256 and ref.artifact.size_bytes
    verify_file(ref.path, ref.artifact.sha256, ref.artifact.size_bytes)
    device = select_device(deal.backend, checkpoints=(ref.path,))
    if device == "cuda":
        import torch

        torch.set_num_threads(1)
    model = load_evaluator(
        ref.path,
        deal.precision,
        device=device,
        layout=InferenceLayout.fastest(device, attention_on=True, rows=2),
        compiled=False,
    )
    if not model.supports_search:
        raise ValueError("checkpoint does not admit signed-outcome search")
    game = game_input(model.policy.observation_space, seat_mana=True)
    pairing = held_out_pairing(deal, corpus_path(), corpus_input().sha256, arena=ARENA)
    players = (left.name, right.name)
    out = Path(os.environ["ETUDE_OUTPUT_DIR"]) / "arena" / match.key / uuid4().hex
    out.mkdir(parents=True)
    plays: list[Row] = []
    decisions: list[Row] = []
    timings: list[Row] = []
    offers: list[Row] = []
    records = []
    for leg in range(4):
        spec = pairing.matchup.match(leg).model_copy(
            update={
                "decklists": "open",
                "mana_payment": (game.settings.mana_payment,) * 2,
                "mana_floats": (game.settings.mana_floats,) * 2,
            }
        )
        setup = EngineMatch(spec).to_rust()
        validate_agent_setup(model.policy, setup, allow_deck_repetition=True)
        options = dict(
            decision_memory=game.decision_memory,
            decision_memory_include_own=game.decision_memory_include_own,
        )
        env = managym.Env(seed=deal.seed, skip_trivial=True, **options)
        record = out / f"leg-{leg}.jsonl"
        counts = [0, 0]
        with closing(
            ScalarCapture(
                deal.seed, games_path=record, failure_directory=out, **options
            )
        ) as capture:
            obs, _ = capture.reset(env, setup)
            timed_choice(ARMS["raw"], model, env, obs, 0)
            started = perf_counter()
            with capture.guard():
                for revision in range(pairing.max_commands):
                    actor = obs.agent.player_index
                    seat = actor ^ (leg % 2)
                    seed = int(
                        np.random.SeedSequence(
                            [deal.seed, actor, counts[actor]]
                        ).generate_state(1, dtype=np.uint64)[0]
                    )
                    counts[actor] += 1
                    key = {
                        "deal": deal.seed,
                        "game": leg,
                        "revision": revision,
                        "seat": seat,
                    }
                    if deal.timing_arms and revision % 16 == 0:
                        arms = deal.timing_arms
                        shift = (revision // 16 + leg + deal.seed) % len(arms)
                        viewer_hash = env.semantic_viewer_state_hash(actor)
                        for order, name in enumerate(arms[shift:] + arms[:shift]):
                            chosen, stats = timed_choice(
                                allocated(name), model, env, obs, seed
                            )
                            timings.append(
                                {
                                    **key,
                                    **stats,
                                    "arm": name,
                                    "viewer_hash": viewer_hash,
                                    "order": order,
                                }
                            )
                            offers.extend(
                                {**key, "arm": name, "offer": i, "q": q}
                                for i, q in enumerate(chosen.values)
                            )
                    name = players[seat]
                    chosen, stats = timed_choice(allocated(name), model, env, obs, seed)
                    decisions.append({**key, **stats, "arm": name})
                    obs, _, ended, truncated, _ = capture.step(env, chosen.action)
                    if truncated:
                        raise ValueError(f"truncated game at {key}")
                    if ended:
                        break
                else:
                    raise ValueError("game exceeded its Command limit")
        replay = walk(read_record(record))
        for _ in replay:
            pass
        if (
            replay.stop is None
            or replay.stop.status != "complete"
            or replay.stop.winner != env.winner_index()
        ):
            raise ValueError(f"leg {leg} failed replay: {replay.stop}")
        elapsed = perf_counter() - started
        blob = record.read_bytes()
        records.append(blob)
        for seat, name in enumerate(players):
            winner = replay.stop.winner
            plays.append(
                {
                    "seat": seat,
                    "game": leg,
                    "deal": deal.seed,
                    "score": 0.5
                    if winner is None
                    else float(winner == (seat ^ (leg % 2))),
                    "arm": name,
                    "opposing_arm": players[1 - seat],
                    "game_seconds": elapsed,
                    "valid": True,
                    "replay_sha256": sha256(blob).hexdigest(),
                }
            )
    hardware = platform.node()
    if device == "cuda":
        hardware += " " + torch.cuda.get_device_name()
    return Result(
        tables={
            "plays": plays,
            "decisions": decisions,
            "timings": timings,
            "offers": offers,
        },
        blobs=records,
        execution={
            "hardware": hardware,
            "device": device,
            "precision": deal.precision,
            "weights": ref.artifact.sha256,
            "verified_games": len(records),
            "match_seconds": perf_counter() - match_started,
        },
    )


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    from experiments.jace_vs_manabot_search import play

    phase = os.environ.get("JACE_PHASE", "timing")
    champion = {"64": False, "384": True}[os.environ.get("JACE_WIDTH", "64")]
    checkpoint = CHAMPION_CHECKPOINT if champion else GPU_CHECKPOINT
    backend = os.environ.get("JACE_BACKEND", "cuda" if champion else "mlx")
    if champion and backend != "cuda":
        raise ValueError("width 384 requires compact CUDA bf16")
    indices = range(28, 32)
    timing = ()
    if phase == "timing":
        timing = ("serial", "s2", "quick", "tree")
        pairs = [("raw", "raw")]
    elif phase == "screen":
        pairs = [(arm, "raw") for arm in ("serial", "s2", "quick", "tree")]
        if not champion:
            pairs += [
                ("s2", arm)
                for arm in (
                    "quick",
                    "loose",
                    "tree",
                    "straight",
                    "minimax",
                    "prior",
                    "min-p",
                    "nucleus",
                    "no-probe",
                )
            ]
            pairs += [
                ("mirror-backup", "no-probe"),
                ("loose", "quick"),
                ("greedy-root", "loose"),
                ("greedy-tail", "greedy-root"),
            ]
    elif phase in ("calibration", "confirmation"):
        opponent = os.environ["JACE_OPPONENT"]
        base = opponent.partition("@")[0]
        if base not in ("quick", "loose", "tree"):
            raise ValueError("select a screened mirror opponent")
        if phase == "calibration":
            opponents = (opponent,)
            if allocations := os.environ.get("JACE_MIRROR_WORLDS"):
                opponents = tuple(f"{base}@{int(n)}" for n in allocations.split(","))
            timing = (
                *opponents,
                *(
                    f"s2@{int(n)}"
                    for n in os.environ.get("JACE_WORLDS", "1,2,4,8,16").split(",")
                ),
            )
            pairs = [("raw", "raw")]
        else:
            count = int(os.environ["JACE_WORLDS"])
            if allocated(opponent) == ARMS[base]:
                opponent = base
            candidate = "s2" if count == S2.worlds else f"s2@{count}"
            indices = range(64, 88)
            pairs = [(candidate, opponent)]
            if not champion:
                pairs += [
                    ("s2", "quick"),
                    ("s2", base),
                    (candidate, "raw"),
                    (opponent, "raw"),
                ]
    else:
        raise ValueError(f"unknown JACE_PHASE {phase}")
    names = {n for pair in pairs for n in pair}
    for name in (*names, *timing):
        allocated(name)
    players = {
        n: CheckpointPlayer(name=n, checkpoint=checkpoint, config={"arm": n})
        for n in names
    }
    tag = f"{'w384' if champion else 'w64'}-{backend}-{phase}"
    seatings = tuple(
        Seating[Panel](
            name=f"{first} vs {second} deal {i}",
            players=(players[first], players[second]),
            config=Panel(
                **held_out_deal(i, "bf16" if champion else "float32").model_dump(),
                phase=phase,
                backend=backend,
                calibration_host=os.environ.get("JACE_HOST")
                if phase == "confirmation"
                else None,
                timing_arms=timing,
            ),
            games=1,
            tags=(tag,),
        )
        for i in indices
        for first, second in dict.fromkeys(pairs)
    )
    # A corrected scoring source has a fresh Etude identity. Submit only the
    # failed seatings when the earlier source already delivered the rest.
    if wanted := os.environ.get("JACE_RETRY_SEATINGS"):
        names_to_retry = set(wanted.split(","))
        seatings = tuple(s for s in seatings if s.name in names_to_retry)
        missing = names_to_retry - {s.name for s in seatings}
        if missing:
            raise ValueError(f"unknown retry seatings: {sorted(missing)}")
    # Two calibration allocations at the same deal retain distinct tournament memberships.
    schedule = "-".join(timing) if timing else "-".join(sorted(names))
    hours = 12 if backend == "mlx" else 4
    if backend == "cuda" and phase == "confirmation" and not champion:
        hours = 16
    return [
        EvalJob(
            play=play,
            workers=1,
            tournament=Benchmark(
                name=f"{ARENA}-{tag}-{schedule}",
                seatings=seatings,
                environment=Environment(
                    name=ARENA,
                    files=source_bundle_sha256(
                        [
                            *scoring_sources(),
                            Path(__file__).resolve(),
                            Path(__file__).with_name("search_sweep.py"),
                        ]
                    ),
                    config={"pools": corpus_input().sha256, "decklists": "open"},
                ),
            ),
            inputs=(corpus_input(),),
            setup=machine_setup(" --extra artifacts --extra evaluation --extra mlx"),
            extras=("artifacts", "evaluation", "mlx"),
            max_hours=hours,
            max_usd=Decimal("1" if backend == "mlx" else "8"),
            max_attempts=1,
        )
    ]


def report() -> Report:
    return Report(
        title="Flat mirror spent the GPU budget better than Jace S2",
        summary=(
            "Loose flat won the width-384 duel 51–17 after matching budgets in "
            "calibration, while one-world S2 used more time in live play."
        ),
        tier="experiment",
        verdict="rejected",
        tags=("search", "jace-s2", "mirror-search", "cuda", "tla"),
        revisit=(
            "batch-friendly S2 with probe off and at least four worlds",
            "light prior regularization in matched-time S2",
        ),
        lead=Matrix(
            title="Jace S2 versus loose flat on the width-384 champion",
            rows="arm",
            columns="opposing_arm",
            matches=Matches(tag="w384-cuda-confirmation"),
            caption="Loose flat won 51 of 96 scheduled games, so Jace S2 could not catch up even with 28 games missing.",
        ),
        body=markdown_file("reports/jace_vs_manabot_search.md"),
        evals=tuple(
            Matrix(
                title=f"{width} {backend} {phase}",
                rows="arm",
                columns="opposing_arm",
                matches=Matches(tag=f"{width}-{backend}-{phase}"),
            )
            for width, backend in (("w64", "mlx"), ("w64", "cuda"), ("w384", "cuda"))
            for phase in ("screen", "confirmation")
        ),
        score=Score(
            table="plays", value="score", reference=0.5, unit="games", range=(0, 1)
        ),
        ml=(),
        perf=(),
    )
