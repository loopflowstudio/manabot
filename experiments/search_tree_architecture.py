"""Matched-time mirror search on four-leg open-deck TLA deals.

The frozen flat incumbent and interior filter come from MTG-720. Calibration
plays raw against raw and times all arms on the same decisions. Confirmation
plays four direct duels on fresh deals with the calibrated world counts.
"""

from __future__ import annotations

from contextlib import closing
from decimal import Decimal
from functools import partial
from hashlib import sha256
from itertools import islice, product
import os
from pathlib import Path
import platform
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from etude.eval.records import Benchmark, CheckpointPlayer, Environment, Match, Seating
from etude.eval.result import Result, Row
from etude.jobs import EvalJob, ExperimentState
from etude.report import Matches, Matrix, Report, Score, markdown_file
import numpy as np
from pydantic import BaseModel, Field

from manabot.env.match import Match as EngineMatch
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
from manabot.policy.inference import InferenceLayout
from manabot.recipes.tla_trophy_pools import corpus_input, corpus_path
import managym
from managym.decision import DecisionFrame
from managym.recording import ScalarCapture, read_record
from managym.replay import walk

if TYPE_CHECKING:
    from manabot.policy.inference import PolicyEvaluator, V11Policy
    from manabot.sim.search.mirror_tree import Leaf
    from managym.search import FloatArray

type Arm = Literal["flat", "critic", "hybrid", "pooled", "adaptive"]
type Interior = Literal["plain", "floor", "top2", "mass95", "sharp"]
ARMS: tuple[Arm, ...] = ("flat", "critic", "hybrid", "pooled", "adaptive")
DUELS: tuple[tuple[Arm, Arm], ...] = (
    ("hybrid", "critic"),
    ("hybrid", "flat"),
    ("pooled", "critic"),
    ("adaptive", "critic"),
)
ARENA = "tla-mirror-architecture"


class Setting(BaseModel, frozen=True, extra="forbid"):
    tree_filter: Literal["plain", "top2"]
    flat_filter: Interior
    flat_gate: Literal["floor", "confidence", "none"]
    flat_floor: float = Field(ge=0, lt=1)
    flat_rollouts: int = Field(gt=0)
    flat_depth: int = Field(gt=0)
    critic: int = Field(default=4, gt=0)
    hybrid: int = Field(default=4, gt=0)
    pooled: int = Field(default=4, ge=2)
    adaptive: int = Field(default=4, gt=0)


class ArchitectureDeal(Deal):
    settings: Setting
    # Each timing pass is measured, even when the rounded widths do not change.
    phase: Literal["initial", "retime1", "retime2", "confirm"]
    machine: str
    measured: tuple[Arm, ...]


def filtered(p: FloatArray, rule: Interior) -> FloatArray:
    from managym.search import restrict_prior

    if rule == "plain":
        return p
    if rule == "floor":
        return restrict_prior(p, 0.01)[0]
    if rule == "sharp":
        return p**2 / np.sum(p**2)
    order = np.argsort(-p, kind="stable")
    n = 2 if rule == "top2" else 1 + int(np.searchsorted(np.cumsum(p[order]), 0.95))
    result = np.zeros_like(p)
    result[order[:n]] = p[order[:n]]
    return result / result.sum()


def choose(
    arm: Arm,
    config: Setting,
    model: PolicyEvaluator[V11Policy],
    env: managym.Env,
    obs: managym.Observation,
    seed: int,
) -> tuple[int, Row]:
    from manabot.sim.search.mirror_tree import mirror_tree
    from managym.policy import encode_policy_observations
    from managym.search import (
        Root,
        physical_search_worlds,
        policy_probabilities,
        regularized_update,
        restrict_prior,
        rollout_values,
        sample_search_target,
        worlds_for_rollouts,
    )

    started = perf_counter()
    forwards = rows = tree_commands = tail_commands = worlds = shared = sets = 0
    inference = effective = prior_delta = 0.0
    layout = model.policy.observation_space.layout

    def check() -> None:
        if perf_counter() - started >= 120:
            raise TimeoutError(f"{arm} exceeded 120 seconds at decision seed {seed}")

    def forward(batch: managym.ObservationBatch) -> tuple[np.ndarray, np.ndarray]:
        nonlocal rows, forwards, inference
        start = perf_counter()
        result = model.forward(model.prepare(batch))
        inference += perf_counter() - start
        rows += batch.batch_size
        forwards += 1
        return result

    def evaluate(
        batch: managym.ObservationBatch,
    ) -> tuple[list[FloatArray], np.ndarray]:
        logits, values = forward(batch)
        return policy_probabilities(logits, batch.action_counts), values

    (prior,), _ = evaluate(encode_policy_observations([obs], layout))
    if len(prior) < 2 or np.any(prior <= 0):
        raise ValueError("search requires a nonforced root with full policy support")
    raw = sample_search_target(prior, seed=seed)
    entropy = float(-(prior @ np.log(prior)) / np.log(len(prior)))
    gate = config.flat_gate if arm == "flat" else "confidence"
    skip = (gate == "confidence" and prior.max() >= 0.98) or (
        gate == "floor" and np.count_nonzero(prior >= config.flat_floor) <= 1
    )
    floor = config.flat_floor if arm == "flat" else 0
    base, actions = restrict_prior(prior, floor)
    if skip or len(actions) == 1:
        action = int(prior.argmax())
    else:
        frame = DecisionFrame.from_json(env.semantic_decision_frame_json())
        samples = physical_search_worlds(
            env,
            frame,
            env.semantic_viewer_state_hash(frame.actor),
            seed=seed,
            check=check,
        )
        if arm == "flat":
            worlds = worlds_for_rollouts(config.flat_rollouts, len(actions))
        else:
            worlds = getattr(config, arm)
            if arm == "adaptive":
                worlds = (worlds + 1) // 2 if entropy < 0.5 else 2 * worlds
        drawn = list(islice(samples, worlds))
        if len(drawn) != worlds:
            raise ValueError("physical sampler returned an incomplete world batch")

        if arm == "flat":

            def flat_forward(
                batch: managym.ObservationBatch,
            ) -> tuple[np.ndarray, np.ndarray]:
                logits, values = forward(batch)
                if config.flat_filter != "plain":
                    if config.flat_filter == "sharp":
                        return 2 * logits, values
                    for row, p in zip(
                        logits,
                        policy_probabilities(logits, batch.action_counts),
                        strict=True,
                    ):
                        row[: len(p)][filtered(p, config.flat_filter) == 0] = -np.inf
                return logits, values

            (rollout,) = rollout_values(
                [Root.from_physical_worlds(frame.actor, drawn, actions)],
                flat_forward,
                layout,
                depth=config.flat_depth,
                check=check,
            )
            q = np.full_like(prior, np.nan)
            q[actions] = rollout.pooled
            target = regularized_update(
                base, q, np.full_like(q, 1 / len(q)), alpha=0.02, beta=1
            )
            tail_commands = int(rollout.commands.sum())
        else:

            def interior(p: FloatArray) -> FloatArray:
                if config.tree_filter == "top2" and p.max() >= 0.98:
                    result = np.zeros_like(p)
                    result[p.argmax()] = 1
                    return result
                return filtered(p, config.tree_filter)

            def tails(leaves: list[Leaf]) -> list[float]:
                nonlocal tail_commands
                rng = np.random.default_rng(np.random.SeedSequence([seed, 740]))
                roots = []
                for leaf in leaves:
                    first = int(rng.choice(len(leaf.prior), p=leaf.prior))
                    chooser = leaf.snapshot.acting_player
                    assert chooser is not None
                    roots.append(
                        Root(
                            chooser,
                            [leaf.snapshot],
                            [1.0],
                            [first],
                            [[int(rng.bit_generator.random_raw())]],
                        )
                    )
                results = rollout_values(roots, forward, layout, depth=8, check=check)
                tail_commands = sum(int(r.commands.item()) for r in results)
                return [float(r.pooled.item()) for r in results]

            snapshots = [w.snapshot for w in drawn]
            tree = mirror_tree(
                snapshots,
                prior,
                layout,
                evaluate,
                interior,
                depth=3,
                budget=None,
                seed=seed,
                restore=managym.RestoreOptions._rollout(),
                skip_trivial=True,
                include_own=snapshots[0].decision_memory_include_own,
                check=check,
                pool_hero=arm == "pooled",
                leaf_values=tails if arm == "hybrid" else None,
            )
            target = tree.policy
            tree_commands = tree.commands
            sets, shared = len(tree.effective_worlds), tree.shared_sets
            effective = float(sum(tree.effective_worlds))
            prior_delta = tree.max_shared_prior_delta
        action = sample_search_target(target, seed=seed)
    check()
    elapsed = perf_counter() - started
    kind = obs.action_space.action_space_type
    return action, {
        "arm": arm,
        "action": action,
        "seconds": elapsed,
        "raw_action": raw,
        "changed": action != raw,
        "skipped": worlds == 0,
        "worlds": worlds,
        "entropy": entropy,
        "tree_commands": tree_commands,
        "rollout_commands": tail_commands,
        "rows": rows,
        "forwards": forwards,
        "inference_seconds": inference,
        "hero_sets": sets,
        "shared_sets": shared,
        "effective_worlds_sum": effective,
        # Largest batch rounding gap between pooled members with one input.
        "shared_prior_delta": prior_delta,
        "blockers": kind == managym.ActionSpaceEnum.DECLARE_BLOCKER,
        "stack_priority": kind == managym.ActionSpaceEnum.PRIORITY
        and bool(obs.stack_objects),
    }


def play(match: Match[ArchitectureDeal]) -> Result:
    # The courier must not upload a growing replay during a timed decision.
    with TemporaryDirectory(prefix="mirror-deal-") as directory:
        work = Path(directory)
        try:
            return play_deal(match, work)
        except BaseException:
            if any(work.iterdir()):
                failure = (
                    Path(os.environ["ETUDE_OUTPUT_DIR"])
                    / ARENA
                    / match.key
                    / uuid4().hex
                )
                shutil.copytree(work, failure)
            raise


def play_deal(match: Match[ArchitectureDeal], out: Path) -> Result:
    from manabot.backends.inference import load_evaluator, select_device

    deal = ArchitectureDeal.model_validate(match.config)
    left, right = match.players
    if (
        not isinstance(left, CheckpointPlayer)
        or not isinstance(right, CheckpointPlayer)
        or left.checkpoint != right.checkpoint
    ):
        raise ValueError("both search seats must share one frozen checkpoint")
    checkpoint = left.checkpoint
    if checkpoint.artifact.sha256 is None or checkpoint.artifact.size_bytes is None:
        raise ValueError("checkpoint is missing its artifact identity")
    verify_file(
        checkpoint.path, checkpoint.artifact.sha256, checkpoint.artifact.size_bytes
    )
    device = select_device()
    model = load_evaluator(
        checkpoint.path,
        deal.precision,
        device=device,
        layout=InferenceLayout.fastest(device, attention_on=True, rows=2),
        compiled=False,
    )
    if (
        model.policy.value_semantic != "signed_outcome"
        and model.policy.config.value_kind != "categorical_wdl"
    ):
        raise ValueError("search requires signed critic cutoffs")
    game = game_input(model.policy.observation_space, seat_mana=True)
    options = dict(
        decision_memory=game.decision_memory,
        decision_memory_include_own=game.decision_memory_include_own,
    )
    pairing = held_out_pairing(deal, corpus_path(), corpus_input().sha256, arena=ARENA)
    decisions: list[Row] = []
    plays: list[Row] = []
    blobs: list[bytes] = []
    arms = (left.name, right.name)
    calibration = deal.phase != "confirm"
    warmed: set[str] = set()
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
        env = managym.Env(seed=deal.seed, skip_trivial=True, **options)
        record = out / f"leg-{leg}.jsonl"
        counts = [0, 0]
        with closing(
            ScalarCapture(
                deal.seed, games_path=record, failure_directory=out, **options
            )
        ) as capture:
            obs, _ = capture.reset(env, setup)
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
                    if calibration:
                        offset = (leg + revision) % len(deal.measured)
                        candidates = deal.measured[offset:] + deal.measured[:offset]
                    else:
                        candidates = (arms[seat],)
                    for arm in candidates:
                        if arm not in ARMS:
                            raise ValueError(f"unknown architecture arm {arm}")
                        pick = partial(
                            choose, arm, deal.settings, model, env, obs, seed
                        )
                        if arm not in warmed:
                            pick()
                            warmed.add(arm)
                        action, stats = pick()
                        if calibration:
                            action = int(stats["raw_action"])
                        decisions.append(
                            {
                                "seat": seat,
                                "leg": leg,
                                "revision": revision,
                                "deal": deal.seed,
                                **stats,
                            }
                        )
                    obs, _, ended, truncated, _ = capture.step(env, action)
                    if truncated:
                        raise ValueError("game truncated")
                    if ended:
                        break
                else:
                    raise ValueError("game exceeded the Command limit")
        replay = walk(read_record(record))
        for _ in replay:
            pass
        if (
            replay.stop is None
            or replay.stop.status != "complete"
            or replay.stop.winner != env.winner_index()
        ):
            raise ValueError(f"failed to replay deal {deal.seed} leg {leg}")
        blobs.append(record.read_bytes())
        replay_digest = sha256(blobs[-1]).hexdigest()
        for seat in (0, 1):
            winner = replay.stop.winner
            plays.append(
                {
                    "seat": seat,
                    "leg": leg,
                    "deal": deal.seed,
                    "arm": arms[seat],
                    "opponent": arms[1 - seat],
                    "replay_sha256": replay_digest,
                    "score": 0.5
                    if winner is None
                    else float(winner == (seat ^ (leg % 2))),
                }
            )
    hardware = platform.machine()
    if device == "cuda":
        import torch

        hardware = torch.cuda.get_device_name()
    return Result(
        tables={"decisions": decisions, "plays": plays},
        blobs=blobs,
        execution={
            "device": device,
            "hardware": hardware,
            "precision": deal.precision,
            "compiled": model.execution.compiled,
        },
    )


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    # Aggregate repository reports can discover this study before a filter is selected.
    selection = os.environ.get("MANABOT_TREE_SETTINGS")
    if selection is None:
        return []
    from experiments.search_sweep import CHAMPION_CHECKPOINT, GPU_CHECKPOINT
    from experiments.search_tree_architecture import play

    settings = Setting.model_validate_json(selection)
    model = os.environ.get("MANABOT_TREE_CHECKPOINT", "w64")
    checkpoint = {"w64": GPU_CHECKPOINT, "w384": CHAMPION_CHECKPOINT}[model]
    precision = "float32" if model == "w64" else "bf16"
    phase = os.environ.get("MANABOT_TREE_PHASE", "initial")
    machine = os.environ.get("MANABOT_TREE_MACHINE", "mini-r2")
    pairs = DUELS
    if model == "w384":
        qualified = set(os.environ["MANABOT_TREE_FINALISTS"].split(","))
        if not qualified or not qualified <= {"hybrid", "pooled", "adaptive"}:
            raise ValueError(
                "champion replication needs the qualifying w64 candidate names"
            )
        pairs = tuple(pair for pair in DUELS if pair[0] in qualified)
    measured = tuple(
        arm for arm in ARMS if any(arm in pair for pair in pairs) or arm == "flat"
    )
    if phase != "confirm":
        pairs = (("raw", "raw"),)
    indices = (
        range(28, 32)
        if phase != "confirm"
        else range(32, 64)
        if model == "w64"
        else range(64, 96)
    )
    seats = []
    for index, (first, second) in product(indices, pairs):
        config = ArchitectureDeal.model_validate(
            held_out_deal(index, precision).model_dump()
            | {
                "settings": settings,
                "phase": phase,
                "machine": machine,
                "measured": measured,
            }
        )
        # Calibration needs two distinct player identities even though both sample raw.
        names = (first, second) if first != second else ("raw-first", "raw-second")
        seats.append(
            Seating[ArchitectureDeal](
                name=f"{first} vs {second} on deal {index}",
                players=tuple(
                    CheckpointPlayer(
                        name=name, checkpoint=checkpoint, config={"arm": name}
                    )
                    for name in names
                ),
                config=config,
                games=1,
                tags=(f"{model}-{phase}",),
            )
        )
    environment = Environment(
        name=ARENA,
        files=source_bundle_sha256([*scoring_sources(), Path(__file__).resolve()]),
        config={"pools": corpus_input().sha256, "decklists": "open"},
    )
    return [
        EvalJob(
            tournament=Benchmark(
                name=f"{ARENA}-{model}-{phase}-{machine}-{environment.identity[:12]}",
                seatings=tuple(seats),
                environment=environment,
            ),
            play=play,
            workers=1,
            inputs=(corpus_input(),),
            setup=machine_setup(" --extra artifacts --extra evaluation --extra mlx"),
            extras=("artifacts", "evaluation", "mlx"),
            max_hours=float(os.environ.get("MANABOT_TREE_HOURS", "8")),
            max_usd=min(
                Decimal(os.environ.get("MANABOT_TREE_MAX_USD", "15")),
                max(Decimal(0), Decimal(15) - state.committed_usd),
            ),
            max_attempts=1,
        )
    ]


def report() -> Report:
    return Report(
        title="Better-batched mirror trees barely changed the moves",
        summary=(
            "Critic trees processed more rows per inference second, but pooling "
            "and adaptive worlds mostly replayed the same moves and rollout tails cost more."
        ),
        tier="experiment",
        verdict="inconclusive",
        tags=("search", "mirror-tree", "adaptive-worlds", "cuda", "tla"),
        revisit=(
            "adaptive worlds at loose beta",
            "per-world strategy divergence",
            "compiled CUDA tree and rollout timing",
        ),
        lead=Matrix(
            title="Width-64 mirror-tree confirmation",
            rows="arm",
            columns="opponent",
            matches=Matches(tag="w64-confirm"),
            caption="Pooling and adaptive worlds stayed near even, and the slower hybrid failed to beat flat rollouts.",
        ),
        body=markdown_file("reports/search_tree_architecture.md"),
        evals=tuple(
            Matrix(
                title=f"{model} matched-time mirror search",
                rows="arm",
                columns="opponent",
                matches=Matches(tag=f"{model}-confirm"),
            )
            for model in ("w64", "w384")
        ),
        score=Score(
            table="plays", value="score", unit="games", range=(0, 1), reference=0.5
        ),
        perf=(),
        ml=(),
    )
