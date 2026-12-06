"""Mirror beta sweep and w384 model+search benchmark vs native-v4 on open-deck TLA.

Part 1 sweeps magnetic-mirror regularization ``beta`` on flat mirror search and
checks the winning loose ``beta`` on the 98%-skipped full mirror tree at matched
wall time, then confirms the winning candidate directly against incumbent
``beta = 1.0`` on 32 fresh held-out deals (w384 champion primary, w64 control).

Part 2 benchmarks the frozen w384 champion against the viewer-safe ``native-v4``
heuristic on 40 fresh held-out open-deck TLA deals across raw policy, incumbent
Quick (``beta = 1.0``), winning Quick-tier (~0.2 s/dec), and winning
Thorough-tier (~0.8-1.0 s/dec) search.

All Etude jobs target rented CUDA GPUs (``colab-g4-s8`` or ``rp-pro6000-s8``,
``workers=1``, single-threaded Torch/rollouts, eager compact CUDA); ``mini-r2``
is never used for evaluation or benchmarking.
"""

from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from itertools import islice
import os
from pathlib import Path
import platform
import re
from time import perf_counter
from typing import Literal
from uuid import uuid4

from etude.eval.records import (
    Benchmark,
    CheckpointPlayer,
    Code,
    Environment,
    Match,
    Player,
    Seating,
)
from etude.eval.result import Result, Row
from etude.jobs import EvalJob, ExperimentState
from etude.report import Curve, Matches, Matrix, Ranking, Report, Score, markdown_file
from etude.spec import Variable
import numpy as np

from experiments.search_sweep import CHAMPION_CHECKPOINT, GPU_CHECKPOINT
from manabot.backends.inference import load_evaluator, select_device
from manabot.env.match import Match as EngineMatch
from manabot.eval.tla_trophy_deals import (
    Deal,
    held_out_deal,
    held_out_pairing,
    scoring_sources,
    trophy_heuristic,
)
from manabot.experiment.setup import machine_setup
from manabot.infra.artifacts import verify_file
from manabot.infra.provenance import source_bundle_sha256
from manabot.model.world import validate_agent_setup
from manabot.policy.game_input import game_input
from manabot.policy.inference import InferenceLayout, PolicyEvaluator, V11Policy
from manabot.recipes.tla_trophy_pools import corpus_input, corpus_path
from manabot.sim.heuristic import HEURISTIC_VERSION, require_heuristic_version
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

ARENA = "search-beta-and-heuristic"
USD_CAP = Decimal("20")
ALPHA = 0.02
FLAT_DEPTH = 12
FLAT_PRIOR_FLOOR = 0.01
TREE_DEPTH = 24
TREE_SKIP_THRESHOLD = 0.98
DECISION_TIMEOUT_SECONDS = 120.0
BETA_GRID = ("0.02", "0.05", "0.1", "0.25", "1.0")

# Held-out open-deck TLA deal indices, disjoint from all prior search studies
# (0-11 search_sweep, 12-27 search_filtering, 28-95 tree/jace, 200-271 world_sampling).
CALIBRATION_DEALS = range(280, 284)  # 4 deals (16 games), common raw trajectory
SCREEN_DEALS = range(280, 292)  # 12 deals (48 games per pairing)
CONFIRM_DEALS = range(300, 332)  # 32 fresh deals (128 games per pairing)
HEURISTIC_DEALS = range(340, 380)  # 40 fresh deals (160 games per arm)

type Method = Literal["raw", "flat", "tree", "heuristic"]
type Phase = Literal["calibration", "screen", "tree-screen", "confirm", "heuristic"]
type Backend = Literal["cuda", "mlx", "cpu"]
type Forward = Callable[[managym.ObservationBatch], tuple[np.ndarray, np.ndarray]]

FLAT_RE = re.compile(
    r"^flat(?P<worlds>\d+)(?:d(?P<depth>\d+))?-b(?P<beta>\d+(?:\.\d+)?)$"
)
TREE_RE = re.compile(
    r"^tree(?P<worlds>\d+)c(?P<commands>\d+)(?:d(?P<depth>\d+))?-b(?P<beta>\d+(?:\.\d+)?)$"
)


@dataclass(frozen=True)
class Arm:
    method: Method
    worlds: int = 0
    depth: int = FLAT_DEPTH
    beta: float = 1.0
    alpha: float = ALPHA
    prior_floor: float = FLAT_PRIOR_FLOOR
    commands: int = 114
    skip_threshold: float = TREE_SKIP_THRESHOLD


def parse_arm(name: str) -> Arm:
    """Parse a declarative search arm name into its immutable parameters."""
    if name == "raw":
        return Arm("raw")
    if name == "heuristic":
        return Arm("heuristic")
    if match := FLAT_RE.match(name):
        worlds = int(match.group("worlds"))
        depth = int(match.group("depth") or FLAT_DEPTH)
        beta = float(match.group("beta"))
        if worlds < 1 or depth < 1 or beta <= 0:
            raise ValueError(f"invalid flat arm {name!r}")
        return Arm(
            method="flat",
            worlds=worlds,
            depth=depth,
            beta=beta,
            alpha=ALPHA,
            prior_floor=FLAT_PRIOR_FLOOR,
        )
    if match := TREE_RE.match(name):
        worlds = int(match.group("worlds"))
        commands = int(match.group("commands"))
        depth = int(match.group("depth") or TREE_DEPTH)
        beta = float(match.group("beta"))
        if worlds < 1 or commands < 1 or depth < 1 or beta <= 0:
            raise ValueError(f"invalid tree arm {name!r}")
        return Arm(
            method="tree",
            worlds=worlds,
            depth=depth,
            beta=beta,
            alpha=ALPHA,
            prior_floor=0.0,
            commands=commands,
            skip_threshold=TREE_SKIP_THRESHOLD,
        )
    raise ValueError(f"unknown arm specification {name!r}")


@dataclass(frozen=True)
class Choice:
    action: int
    commands: int = 0
    worlds: int = 0
    deepest_ply: int = 0
    retained_offers: int = 0


def search(
    arm: Arm,
    env: managym.Env,
    hero: int,
    prior: FloatArray,
    layout: managym.ObservationLayout,
    forward: Forward,
    seed: int,
    started: float,
) -> Choice:
    """Select one legal offer under the requested policy or mirror-search arm."""
    if arm.method == "raw":
        return Choice(
            sample_search_target(prior, seed=seed),
            retained_offers=len(prior),
        )

    def check() -> None:
        if perf_counter() - started >= DECISION_TIMEOUT_SECONDS:
            raise TimeoutError(
                f"{arm.method} exceeded {DECISION_TIMEOUT_SECONDS}s at seed {seed}"
            )

    def draws() -> Iterator[PhysicalSearchWorld]:
        frame = DecisionFrame.from_json(env.semantic_decision_frame_json())
        yield from physical_search_worlds(
            env,
            frame,
            env.semantic_viewer_state_hash(frame.actor),
            seed=seed,
            check=check,
        )

    if arm.method == "flat":
        restricted, actions = restrict_prior(prior, arm.prior_floor)
        if len(actions) == 1:
            return Choice(actions[0], retained_offers=1)
        worlds = list(islice(draws(), arm.worlds))
        if len(worlds) != arm.worlds:
            raise ValueError("physical sampler returned an incomplete world batch")
        root = Root.from_physical_worlds(hero, worlds, actions)
        (result,) = rollout_values(
            [root], forward, layout, depth=arm.depth, threads=1, check=check
        )
        q = np.full_like(prior, np.nan)
        q[actions] = result.pooled
        target = regularized_update(
            restricted,
            q,
            np.full_like(q, 1 / len(q)),
            alpha=arm.alpha,
            beta=arm.beta,
        )
        return Choice(
            sample_search_target(target, seed=seed),
            commands=int(result.commands.sum()),
            worlds=len(worlds),
            deepest_ply=arm.depth,
            retained_offers=len(actions),
        )

    if arm.method == "tree":
        top = int(prior.argmax())
        if prior[top] >= arm.skip_threshold:
            return Choice(top, retained_offers=1)

        def evaluate(
            batch: managym.ObservationBatch,
        ) -> tuple[list[FloatArray], np.ndarray]:
            logits, values = forward(batch)
            return policy_probabilities(logits, batch.action_counts), values

        snaps = [sample.snapshot for sample in islice(draws(), arm.worlds)]
        if len(snaps) != arm.worlds:
            raise ValueError("physical sampler returned an incomplete world batch")
        tree = mirror_tree(
            snaps,
            prior,
            layout,
            evaluate,
            lambda p: p,
            budget=arm.commands,
            depth=arm.depth,
            seed=seed,
            restore=managym.RestoreOptions._rollout(),
            skip_trivial=True,
            include_own=snaps[0].decision_memory_include_own,
            check=check,
            alpha=arm.alpha,
            beta=arm.beta,
        )
        return Choice(
            sample_search_target(tree.policy, seed=seed),
            commands=tree.commands,
            worlds=len(snaps),
            deepest_ply=tree.deepest_ply,
            retained_offers=len(prior),
        )

    raise ValueError(f"unsupported search method {arm.method!r}")


class Panel(Deal):
    phase: Phase
    deal_index: int
    backend: Backend = "cuda"
    calibration_host: str | None = None
    timing_arms: tuple[str, ...] = ()


def timed_policy_choice(
    arm: Arm,
    model: PolicyEvaluator[V11Policy],
    env: managym.Env,
    obs: managym.Observation,
    seed: int,
) -> tuple[Choice, Row]:
    """Run one root policy read plus optional search and return timing diagnostics."""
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
    choice = search(
        arm, env, obs.agent.player_index, prior, layout, forward, seed, started
    )
    elapsed = perf_counter() - started
    max_prior = float(prior.max())
    min_prior = float(prior.min())
    selected_prior = float(prior[choice.action])
    return choice, {
        "seconds": elapsed,
        "action": choice.action,
        "seed": str(seed),
        "simulated_commands": choice.commands,
        "worlds": choice.worlds,
        "deepest_ply": choice.deepest_ply,
        "skip": arm.method != "raw" and choice.worlds == 0,
        "calls": calls,
        "rows": rows,
        "offers": len(prior),
        "retained_offers": choice.retained_offers,
        "max_prior": max_prior,
        "selected_prior": selected_prior,
        "override": choice.action != int(prior.argmax()),
        "contested_root": bool(choice.retained_offers >= 2 and max_prior < 0.85),
        "rare_root": bool(len(prior) >= 3 and max_prior < 0.98 and min_prior < 0.01),
        "sub_1pct_pick": bool(selected_prior < 0.01),
    }


def timed_heuristic_choice(
    heuristic: managym.Heuristic,
    obs: managym.Observation,
    seed: int,
) -> tuple[Choice, Row]:
    """Run one viewer-safe native-v4 heuristic choice with matching row schema."""
    started = perf_counter()
    action = int(heuristic.select_action(obs))
    elapsed = perf_counter() - started
    offer_count = len(obs.action_space.actions)
    return Choice(action, retained_offers=offer_count), {
        "seconds": elapsed,
        "action": action,
        "seed": str(seed),
        "simulated_commands": 0,
        "worlds": 0,
        "deepest_ply": 0,
        "skip": False,
        "calls": 0,
        "rows": 0,
        "offers": offer_count,
        "retained_offers": offer_count,
        "max_prior": None,
        "selected_prior": None,
        "override": False,
        "contested_root": False,
        "rare_root": False,
        "sub_1pct_pick": False,
    }


def resolve_players(
    players: tuple[Player, ...],
) -> tuple[CheckpointPlayer, tuple[str, str], managym.Heuristic | None]:
    """Validate seated players: either same checkpoint twice or checkpoint + native-v4."""
    if len(players) != 2:
        raise ValueError("each match requires exactly two players")
    checkpoints = [p for p in players if isinstance(p, CheckpointPlayer)]
    if not checkpoints:
        raise ValueError("match requires at least one frozen checkpoint player")
    primary = checkpoints[0]
    if any(cp.checkpoint != primary.checkpoint for cp in checkpoints[1:]):
        raise ValueError("checkpoint seats in a match must share one frozen checkpoint")
    heuristic: managym.Heuristic | None = None
    names: list[str] = []
    for player in players:
        if isinstance(player, CheckpointPlayer):
            arm_name = str(player.config.get("arm", player.name))
            parse_arm(arm_name)
            names.append(arm_name)
        elif isinstance(player, Code) and player.name == "heuristic":
            require_heuristic_version(player.config.get("version"))
            max_actions = player.config.get("max_actions")
            if max_actions is not None and (
                type(max_actions) is not int or max_actions < 1
            ):
                raise ValueError("heuristic max_actions must be a positive integer")
            heuristic = managym.Heuristic(max_actions=max_actions)
            names.append("heuristic")
        else:
            raise ValueError(f"unsupported player {player!r}")
    return primary, (names[0], names[1]), heuristic


def play(match: Match[Panel]) -> Result:
    """Play one replay-verified four-leg crossed deal and record per-decision metrics."""
    match_started = perf_counter()
    deal = Panel.model_validate(match.config)
    if deal.calibration_host and platform.node() != deal.calibration_host:
        raise ValueError(
            f"confirmation requires calibration host {deal.calibration_host}, got {platform.node()}"
        )
    primary, arm_names, heuristic = resolve_players(match.players)
    ref = primary.checkpoint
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
    seat_arms = (parse_arm(arm_names[0]), parse_arm(arm_names[1]))
    timing_specs = tuple((name, parse_arm(name)) for name in deal.timing_arms)

    out = Path(os.environ["ETUDE_OUTPUT_DIR"]) / "arena" / match.key / uuid4().hex
    out.mkdir(parents=True)
    plays: list[Row] = []
    decisions: list[Row] = []
    timings: list[Row] = []
    records: list[bytes] = []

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
            # Warmup policy forward outside the leg clock.
            timed_policy_choice(Arm("raw"), model, env, obs, 0)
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
                        "deal_index": deal.deal_index,
                        "game": leg,
                        "revision": revision,
                        "seat": seat,
                    }
                    if timing_specs and revision % 16 == 0:
                        shift = (revision // 16 + leg + deal.seed) % len(timing_specs)
                        rotated = timing_specs[shift:] + timing_specs[:shift]
                        viewer_hash = env.semantic_viewer_state_hash(actor)
                        for order, (name, spec_arm) in enumerate(rotated):
                            _, stats = timed_policy_choice(
                                spec_arm, model, env, obs, seed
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
                    arm = seat_arms[seat]
                    name = arm_names[seat]
                    if arm.method == "heuristic":
                        assert heuristic is not None
                        chosen, stats = timed_heuristic_choice(heuristic, obs, seed)
                    else:
                        chosen, stats = timed_policy_choice(arm, model, env, obs, seed)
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
        for seat, name in enumerate(arm_names):
            winner = replay.stop.winner
            plays.append(
                {
                    "seat": seat,
                    "game": leg,
                    "deal": deal.seed,
                    "deal_index": deal.deal_index,
                    "score": 0.5
                    if winner is None
                    else float(winner == (seat ^ (leg % 2))),
                    "arm": name,
                    "opposing_arm": arm_names[1 - seat],
                    "game_seconds": elapsed,
                    "valid": True,
                    "replay_sha256": sha256(blob).hexdigest(),
                }
            )
    hardware = platform.node()
    if device == "cuda":
        import torch

        hardware += " " + torch.cuda.get_device_name()
    total_seconds = perf_counter() - match_started
    return Result(
        tables={
            "plays": plays,
            "decisions": decisions,
            "timings": timings,
        },
        blobs=records,
        execution={
            "hardware": hardware,
            "device": device,
            "precision": deal.precision,
            "weights": ref.artifact.sha256,
            "heuristic_version": HEURISTIC_VERSION if heuristic is not None else None,
            "verified_games": len(records),
            "match_seconds": total_seconds,
            "verified_games_per_hour": (
                len(records) * 3600.0 / total_seconds if total_seconds > 0 else 0.0
            ),
        },
    )


def slice_indices(indices: range, spec: str | None) -> tuple[int, ...]:
    """Optionally slice a phase's deal indices with ``start:stop`` for multi-slot packing."""
    items = tuple(indices)
    if not spec:
        return items
    parts = spec.split(":")
    if len(parts) != 2:
        raise ValueError(f"BETA_DEAL_SLICE must be 'start:stop', got {spec!r}")
    start = int(parts[0]) if parts[0] else None
    stop = int(parts[1]) if parts[1] else None
    sliced = items[slice(start, stop)]
    if not sliced:
        raise ValueError(f"empty deal slice {spec!r} over {len(items)} deals")
    return sliced


def parse_pairings_filter(
    pairs: list[tuple[str, str]], spec: str | None
) -> list[tuple[str, str]]:
    """Optionally filter declared pairings with comma-separated ``left:right`` entries."""
    if not spec:
        return pairs
    wanted = []
    for item in spec.split(","):
        left, sep, right = item.partition(":")
        if not sep or not left or not right:
            raise ValueError(f"BETA_PAIRINGS entry must be 'left:right', got {item!r}")
        wanted.append((left.strip(), right.strip()))
    allowed = set(pairs)
    unknown = [pair for pair in wanted if pair not in allowed]
    if unknown:
        raise ValueError(
            f"BETA_PAIRINGS requested undeclared pairs {unknown}; available: {pairs}"
        )
    return list(dict.fromkeys(wanted))


def phase_schedule(
    phase: Phase, champion: bool
) -> tuple[range, list[tuple[str, str]], tuple[str, ...]]:
    """Return deal indices, pairings, and optional common-root timing arms for a phase."""
    winner = os.environ.get("BETA_WINNER", "0.05")
    tree_budget = os.environ.get("BETA_TREE_BUDGET", "2c256")
    quick_arm = os.environ.get("BETA_QUICK_ARM", f"flat32-b{winner}")
    thorough_arm = os.environ.get("BETA_THOROUGH_ARM", f"flat128-b{winner}")

    if phase == "calibration":
        if custom := os.environ.get("BETA_TIMING_ARMS"):
            timing = tuple(a.strip() for a in custom.split(",") if a.strip())
        elif champion:
            timing = (
                "flat16-b1.0",
                "flat32-b1.0",
                "flat32-b0.02",
                "flat96-b0.02",
                "flat128-b0.02",
                "flat160-b0.02",
                "flat192-b0.02",
                "tree2c114-b1.0",
                "tree2c256-b0.02",
                "tree4c256-b0.02",
                "tree4c384-b0.02",
                "tree4c512-b0.02",
            )
        else:
            timing = (
                "flat16-b1.0",
                "flat32-b1.0",
                "flat32-b0.02",
                "tree2c114-b1.0",
                "tree2c256-b0.02",
                "tree4c256-b0.02",
            )
        return CALIBRATION_DEALS, [("raw", "raw")], timing

    if phase == "screen":
        loose = [b for b in BETA_GRID if b != "1.0"]
        pairs = [(f"flat32-b{b}", "flat32-b1.0") for b in loose]
        pairs += [(f"flat32-b{b}", "raw") for b in BETA_GRID]
        return SCREEN_DEALS, pairs, ()

    if phase == "tree-screen":
        tree_best = f"tree{tree_budget}-b{winner}"
        tree_inc = f"tree{tree_budget}-b1.0"
        flat_best = f"flat32-b{winner}"
        pairs = [
            (tree_best, tree_inc),
            (tree_best, flat_best),
            (tree_best, "raw"),
        ]
        return SCREEN_DEALS, pairs, ()

    if phase == "confirm":
        pairs = [
            (f"flat32-b{winner}", "flat32-b1.0"),
            (f"flat16-b{winner}", "flat16-b1.0"),
        ]
        if champion and os.environ.get("BETA_INCLUDE_TREE") == "1":
            tree_best = f"tree{tree_budget}-b{winner}"
            pairs.append((tree_best, f"flat32-b{winner}"))
            pairs.append((tree_best, "flat32-b1.0"))
        return CONFIRM_DEALS, pairs, ()

    if phase == "heuristic":
        if not champion:
            raise ValueError("Part 2 heuristic benchmark targets the w384 champion")
        arms = ("raw", "flat16-b1.0", quick_arm, thorough_arm)
        pairs = [(arm, "heuristic") for arm in dict.fromkeys(arms)]
        return HEURISTIC_DEALS, pairs, ()

    raise ValueError(f"unknown BETA_PHASE {phase!r}")


PHASES: dict[str, Phase] = {
    "calibration": "calibration",
    "screen": "screen",
    "tree-screen": "tree-screen",
    "confirm": "confirm",
    "heuristic": "heuristic",
}
BACKENDS: dict[str, Backend] = {
    "cuda": "cuda",
    "mlx": "mlx",
    "cpu": "cpu",
}


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    from experiments.search_beta_and_heuristic import play

    phase_raw = os.environ.get("BETA_PHASE", "calibration")
    if phase_raw not in PHASES:
        raise ValueError(f"unknown BETA_PHASE {phase_raw!r}")
    phase = PHASES[phase_raw]

    width_raw = os.environ.get("BETA_WIDTH", "384")
    if width_raw not in ("64", "384"):
        raise ValueError(f"BETA_WIDTH must be '64' or '384', got {width_raw!r}")
    champion = width_raw == "384"

    device_raw = os.environ.get("BETA_DEVICE", "cuda")
    if device_raw not in BACKENDS:
        raise ValueError(f"unsupported BETA_DEVICE {device_raw!r}")
    backend = BACKENDS[device_raw]
    if backend != "cuda" and os.environ.get("BETA_ALLOW_LOCAL") != "1":
        raise ValueError(
            "All evaluation jobs must target rented CUDA GPUs (not mini-r2). "
            "Set BETA_ALLOW_LOCAL=1 only for local offline smoke checks."
        )

    checkpoint = CHAMPION_CHECKPOINT if champion else GPU_CHECKPOINT
    precision: Literal["bf16", "float32"] = "bf16" if champion else "float32"

    base_indices, base_pairs, timing = phase_schedule(phase, champion)
    indices = slice_indices(base_indices, os.environ.get("BETA_DEAL_SLICE"))
    pairs = parse_pairings_filter(base_pairs, os.environ.get("BETA_PAIRINGS"))

    all_arm_names = {name for pair in pairs for name in pair} | set(timing)
    for name in all_arm_names:
        parse_arm(name)

    def make_player(name: str, *, suffix: str = "") -> Player:
        if name == "heuristic":
            return trophy_heuristic(HEURISTIC_VERSION)
        return CheckpointPlayer(
            name=f"{name}{suffix}",
            checkpoint=checkpoint,
            config={"arm": name},
        )

    width_tag = "w384" if champion else "w64"
    tag = f"{width_tag}-{phase}"
    calibration_host = (
        os.environ.get("BETA_HOST")
        if phase in ("confirm", "tree-screen", "heuristic")
        else None
    )

    seatings: list[Seating[Panel]] = []
    for index in indices:
        for first, second in dict.fromkeys(pairs):
            if first == second:
                seated = (
                    make_player(first, suffix="-first"),
                    make_player(second, suffix="-second"),
                )
            else:
                seated = (make_player(first), make_player(second))
            seatings.append(
                Seating[Panel](
                    name=f"{first} vs {second} deal {index}",
                    players=seated,
                    config=Panel(
                        **held_out_deal(index, precision).model_dump(),
                        phase=phase,
                        deal_index=index,
                        backend=backend,
                        calibration_host=calibration_host,
                        timing_arms=timing,
                    ),
                    games=1,
                    tags=(tag,),
                )
            )

    if wanted := os.environ.get("BETA_RETRY_SEATINGS"):
        names_to_retry = {item.strip() for item in wanted.split(",") if item.strip()}
        seatings = [s for s in seatings if s.name in names_to_retry]
        missing = names_to_retry - {s.name for s in seatings}
        if missing:
            raise ValueError(f"unknown retry seatings: {sorted(missing)}")

    default_hours = 1.5 if phase == "calibration" else 4.0
    max_hours = float(os.environ.get("BETA_HOURS", str(default_hours)))
    requested_usd = Decimal(os.environ.get("BETA_MAX_USD", "6"))
    remaining_usd = max(Decimal("0"), USD_CAP - state.committed_usd)
    max_usd = min(requested_usd, remaining_usd)

    shard_parts = [f"{indices[0]}-{indices[-1]}"]
    if os.environ.get("BETA_PAIRINGS"):
        shard_parts.append(
            sha256(",".join(f"{a}:{b}" for a, b in pairs).encode()).hexdigest()[:8]
        )
    if os.environ.get("BETA_TIMING_ARMS"):
        shard_parts.append(sha256(",".join(timing).encode()).hexdigest()[:8])
    shard_label = "-".join(shard_parts)

    env_files = source_bundle_sha256(
        [
            *scoring_sources(),
            Path(__file__).resolve(),
            Path(__file__).with_name("search_sweep.py"),
        ]
    )
    environment = Environment(
        name=ARENA,
        files=env_files,
        config={
            "pools": corpus_input().sha256,
            "decklists": "open",
            "heuristic_version": HEURISTIC_VERSION,
        },
    )

    return [
        EvalJob(
            play=play,
            workers=1,
            tournament=Benchmark(
                name=f"{ARENA}-{tag}-{shard_label}",
                seatings=tuple(seatings),
                environment=environment,
            ),
            inputs=(corpus_input(),),
            setup=machine_setup(" --extra artifacts --extra evaluation"),
            extras=("artifacts", "evaluation"),
            max_hours=max_hours,
            max_usd=max_usd,
            max_attempts=1,
            # Single slot on a shared 8-slot GPU: avoid thread oversubscription and
            # avoid the compiled bucketed-batch guard failure (c59c67).
            environment=(
                Variable(name="OMP_NUM_THREADS", value="1"),
                Variable(name="MKL_NUM_THREADS", value="1"),
                Variable(name="MANABOT_TORCH_COMPILE", value="0"),
            ),
        )
    ]


def report() -> Report:
    return Report(
        title="Looser mirror search wins without adding latency",
        summary=(
            "Beta 0.02 won all four fresh flat-search duels at the same budget, "
            "and loose 32-world search added 12.5 points over raw w384 against native-v4."
        ),
        tier="experiment",
        verdict="promoted",
        tags=("search", "mirror-search", "regularization", "tla", "heuristic"),
        revisit=("128-world Thorough", "closed-deck search lift over raw policy"),
        lead=Ranking(
            title="The width-384 champion against native-v4",
            by="arm",
            matches=Matches(tag="w384-heuristic"),
            caption="Loose 32-world search scored 68.8% against native-v4, up from 56.3% for raw play.",
        ),
        body=markdown_file("reports/search_beta_and_heuristic.md"),
        evals=(
            Curve(
                title="w384 calibration mean seconds per decision",
                split="arm",
                matches=Matches(tag="w384-calibration"),
                score=Score(
                    table="timings",
                    value="seconds",
                    unit="seconds per decision",
                ),
            ),
            *(
                Matrix(
                    title=f"{width} {phase}",
                    rows="arm",
                    columns="opposing_arm",
                    matches=Matches(tag=f"{width}-{phase}"),
                )
                for width in ("w384", "w64")
                for phase in ("screen", "tree-screen", "confirm")
            ),
            Ranking(
                title="w384 model + search vs native-v4 heuristic (40 fresh deals)",
                by="arm",
                matches=Matches(tag="w384-heuristic"),
            ),
        ),
        score=Score(
            table="plays", value="score", reference=0.5, unit="games", range=(0, 1)
        ),
        ml=(),
        perf=(),
    )
