"""Measure Academy search latency, score recorded prefixes, and play TLA finalists.

The recording uses Academy's physical draw and neural rollout loop. Offline
scores slice the same depth/world/action cube. Playing strength uses Etude's
four-leg replay-checked arena with the same physical draw.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, is_dataclass, replace
from decimal import Decimal
import gzip
from itertools import islice, product
import json
from math import ceil
import os
from pathlib import Path
import resource
import sys
from time import perf_counter
from typing import Literal
from uuid import uuid4

from etude.checkpoints import CheckpointRef
from etude.eval.records import (
    Benchmark,
    CheckpointPlayer,
    Environment,
    Match,
    Seating,
    checkpoint_player,
)
from etude.eval.result import Emit, Result, Tables
from etude.eval.source import source_commit
from etude.jobs import EvalJob, ExperimentState, TrainingJob, checkpoint_inputs_for
from etude.records import ArtifactRef
from etude.report import Anchors, Flame, Report, Score, Series
import numpy as np
from pydantic import BaseModel, Field

from experiments.eval_throughput import checkpoint_ref, completed_games
from manabot.backends.inference import select_device
from manabot.env.match import Match as EngineMatch
from manabot.eval.batch_play import play_deals
from manabot.eval.pairing import PairingSpec
from manabot.eval.tla_trophy_deals import (
    Deal,
    held_out_deal,
    held_out_pairing,
    scoring_sources,
)
from manabot.experiment.setup import machine_setup
from manabot.infra.files import atomic_json, atomic_output
from manabot.infra.profiler import ForwardMetrics, Profiler
from manabot.infra.provenance import REPO_ROOT, source_bundle_sha256
from manabot.policy.prepare import Prepared
from manabot.recipes.tla_trophy_pools import corpus_input, corpus_path
from manabot.sim.matchup import selected_match
from manabot.sim.policy_provider import BaselineFactory, BaselineSession
from manabot.sim.registration import EvalPrecision
from manabot.sim.search.local_update_receipt import LocalSearchConfig
import managym
from managym.decision import DecisionFrame
from managym.policy import (
    PolicyDescriptor,
    PolicyRunner,
    PolicySpec,
    encode_policy_observations,
)
from managym.search import (
    FORWARD_ROWS,
    FloatArray,
    RolloutTimings,
    Root,
    SearchConfig,
    SearchError,
    physical_search_worlds,
    policy_probabilities,
    regularized_update,
    restrict_prior,
    rollout_values,
    sample_search_target,
    search_decision_stages,
    search_source_identity,
)

ARENA = "ataraxos-search-sweep"
POSITIONS = (42, 43, 44, 45)
TURNS = (3, 6, 9)
WORLD_GRID = (8, 16, 32, 64, 128, 256, 512)
DEPTH_GRID = (6, 12, 20, 40)
FLOOR_GRID = (0.0, 0.003, 0.01, 0.03)
ALPHA_GRID = (0.0, 0.002, 0.02, 0.1)
BETA_GRID = (0.01, 0.02, 0.25, 0.5, 1.0)
GPU_DEALS = 12
GPU_SLOTS = 8
GPU_PRECISION: EvalPrecision = "float32"
ATARAXOS_ROLLOUTS = 1000
GPU_CHECKPOINT = CheckpointRef(
    experiment="tla_trophies_floor",
    job="tau-x2",
    seed=40902,
    name="out/policies/00001000-raw.safetensors",
    artifact=ArtifactRef(
        uri="r2://manabot/jobs/tla_trophies_floor/tau-x2@40902/out/policies/00001000-raw.safetensors",
        sha256="e99899b91d7a20a86ff69645dc094eb475894afb491b9eee5d08f84506a20bbd",
        size_bytes=5671666,
    ),
    at={"updates": 1000},
)
CHAMPION_CHECKPOINT = CheckpointRef(
    experiment="tla_fdn_champion",
    job="w384l8",
    seed=65501,
    name="out/policies/00000800-raw.safetensors",
    artifact=ArtifactRef(
        uri="r2://manabot/jobs/tla_fdn_champion/w384l8@65501/out/policies/00000800-raw.safetensors",
        sha256="07581df36235ce7ce25735521ae7c09be7d709f84ec38f9413eb55bbaf1b929b",
        size_bytes=106746778,
    ),
    at={"updates": 800},
)


@dataclass(frozen=True)
class Budget:
    worlds: int
    depth: int
    prior_floor: float
    alpha: float = 0.02
    beta: float = 1.0


def profiler_seconds(profiler: Profiler) -> dict[str, float]:
    """Export nested profiler totals under Etude's `time/` Flame prefix."""
    return {
        f"time/{path}": node.running_total()
        for path, node in profiler.node_cache.items()
    }


class TimedSession(BaselineSession):
    """A real Academy session with nested `Profiler` and CUDA event timing."""

    def __init__(
        self,
        spec: PolicySpec,
        *,
        seed: int,
        bucketed_shapes: bool | None = None,
        live_tokens: bool | None = None,
    ) -> None:
        profiler = Profiler(enabled=True)
        metrics = ForwardMetrics()
        super().__init__(
            spec,
            seed=seed,
            profiler=profiler,
            metrics=metrics,
            bucketed_shapes=bucketed_shapes,
            live_tokens=live_tokens,
        )
        self.profiler = profiler
        self.forward_metrics = metrics
        self.reset_timings()
        assert self.evaluator is not None
        forward = self.evaluator.forward

        def timed_forward(
            prepared: Prepared[np.ndarray],
        ) -> tuple[np.ndarray, np.ndarray]:
            started = perf_counter()
            result = forward(prepared)
            self.forward_seconds += perf_counter() - started
            return result

        self.evaluator = replace(self.evaluator, forward=timed_forward)

    def reset_rollout_counters(self) -> None:
        self.rows: list[int] = []
        self.evaluation_seconds = 0.0
        self.forward_seconds = 0.0
        self.forward_metrics.reset()

    def reset_timings(self) -> None:
        self.reset_rollout_counters()
        self.profiler.reset()

    def evaluate(
        self, batch: managym.ObservationBatch
    ) -> tuple[np.ndarray, np.ndarray]:
        started = perf_counter()
        result = super().evaluate(batch)
        self.evaluation_seconds += perf_counter() - started
        self.rows.append(batch.batch_size)
        return result


@dataclass(frozen=True)
class Position:
    deal_seed: int
    commands: int
    env: managym.Env
    obs: managym.Observation

    @property
    def seed(self) -> int:
        return (self.deal_seed << 32) + self.commands


class PositionRecord(BaseModel):
    deal_seed: int
    commands: int
    turn: int
    viewer_state_hash: str
    prior: list[float]
    world_seconds: float
    rollout_seconds: float
    evaluation_seconds: float
    evaluation_rows: list[int]
    simulated_commands: int
    stepping_seconds: float | None = None
    encoding_seconds: float | None = None
    forward_seconds: float | None = None
    transfer_bytes: int | None = None
    transfer_copies: int | None = None
    cuda_transfer_seconds: float | None = None
    cuda_model_seconds: float | None = None
    cuda_total_seconds: float | None = None


@dataclass(frozen=True)
class Recording:
    position: PositionRecord
    values: FloatArray  # [depth, worlds, all native offers], in signed outcome units


@contextmanager
def open_session(
    checkpoint: Path,
    *,
    bucketed_shapes: bool | None = None,
    live_tokens: bool | None = None,
) -> Iterator[tuple[PolicyDescriptor, TimedSession]]:
    spec = PolicySpec("manabot", str(checkpoint))
    factory = BaselineFactory(spec)
    setup = EngineMatch(selected_match()).to_rust()
    factory.admit(setup)
    descriptor = factory.describe()
    if not descriptor.supports_search:
        raise ValueError(
            descriptor.search_reason or "Checkpoint does not support search."
        )
    with closing(
        TimedSession(
            spec,
            seed=0,
            bucketed_shapes=bucketed_shapes,
            live_tokens=live_tokens,
        )
    ) as session:
        yield descriptor, session


def positions(seeds: Sequence[int], turns: Sequence[int]) -> Iterator[Position]:
    """Take the first two-to-eight-offer decision on each declared turn."""
    setup = EngineMatch(selected_match()).to_rust()
    last_turn = max(turns)
    for seed in seeds:
        heuristic = managym.Heuristic()
        env = managym.Env(seed=seed, skip_trivial=True)
        obs, _ = env.reset(setup)
        remaining = set(turns)
        for commands in range(1000):
            turn = obs.turn.turn_number
            if turn > last_turn or not remaining:
                break
            if turn in remaining and 2 <= len(obs.action_space.actions) <= 8:
                remaining.remove(turn)
                yield Position(seed, commands, env.clone_env(), obs)
            obs, _, terminated, truncated, _ = env.step(heuristic.select_action(obs))
            if terminated or truncated:
                break
        if remaining:
            raise ValueError(
                f"TLA deal {seed} did not reach positions on turns {sorted(remaining)}"
            )


def peak_rss_bytes() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (
        1 if sys.platform == "darwin" else 1024
    )


def demo(
    position: Position,
    descriptor: PolicyDescriptor,
    session: TimedSession,
    budget: Budget,
    *,
    probe_worlds: int,
    threads: int,
    source: str,
) -> Iterator[dict[str, object]]:
    """Time the actual staged Academy path, with cumulative stage timings."""
    runner = PolicyRunner(session, descriptor, position.obs.agent.player_index)
    runner.search_runtime = source
    spec = SearchConfig(
        worlds=budget.worlds, depth=budget.depth, alpha=budget.alpha, beta=budget.beta
    )
    initial_digest = position.env.state_digest()
    session.reset_timings()
    completed = False
    try:
        for decision in search_decision_stages(
            runner,
            position.env,
            position.obs,
            spec,
            seed=position.seed,
            probe_worlds=probe_worlds,
            threads=threads,
            prior_floor=budget.prior_floor,
        ):
            summary = decision.mirror
            assert summary is not None
            completed = True
            if position.env.state_digest() != initial_digest:
                raise RuntimeError("Search changed the live game position.")
            yield {
                **asdict(summary),
                "deal_seed": position.deal_seed,
                "commands": position.commands,
                "turn": position.obs.turn.turn_number,
                "action": decision.action,
                "values": decision.search_scores,
                "target": decision.probabilities,
                "evaluation_seconds": session.evaluation_seconds,
                "evaluation_rows": sum(session.rows),
                "forwards": len(session.rows),
                "peak_rss_bytes": peak_rss_bytes(),
            }
    except SearchError as error:
        if not completed or error.reason != "mirror_deadline_exceeded":
            raise
        yield {
            "deadline": error.reason,
            "deal_seed": position.deal_seed,
            "commands": position.commands,
        }


def ataraxos_budget(
    legal_offers: int, *, rollouts: int = ATARAXOS_ROLLOUTS, depth: int = 40
) -> Budget:
    """Give every offer the same number of worlds, rounding up to the target."""
    return Budget(
        ceil(rollouts / legal_offers), depth, 0, alpha=0.002, beta=0.02
    )


def record_position(
    position: Position,
    session: TimedSession,
    *,
    worlds: int,
    depth: int,
    threads: int,
    forward_rows: int = FORWARD_ROWS,
) -> Recording:
    """Keep all offers and capture each depth in a single rollout."""
    SearchConfig(worlds=worlds, depth=depth)
    if not session.profiler.stack:
        session.reset_timings()
    env, obs = position.env, position.obs
    initial_digest = env.state_digest()
    viewer = obs.agent.player_index
    viewer_hash = env.semantic_viewer_state_hash(viewer)
    frame = DecisionFrame.from_json(env.semantic_decision_frame_json())
    with session.profiler.track("root"):
        root_batch = encode_policy_observations([obs], session.observation_layout())
        logits, _ = session.evaluate(root_batch)
        (prior,) = policy_probabilities(logits, root_batch.action_counts)
    if len(prior) != len(frame.offers):
        raise ValueError("Recording requires one prior per native offer.")
    actions = list(range(len(prior)))

    def check() -> None:
        pass

    started = perf_counter()
    with session.profiler.track("worlds"):
        samples = list(
            islice(
                physical_search_worlds(
                    env, frame, viewer_hash, seed=position.seed, check=check
                ),
                worlds,
            )
        )
    world_seconds = perf_counter() - started
    root = Root.from_physical_worlds(viewer, samples, actions)
    # The rollout counters exclude the root policy read and physical draws.
    session.reset_rollout_counters()
    timings = RolloutTimings()
    started = perf_counter()
    with session.profiler.track("rollout"):
        (result,) = rollout_values(
            [root],
            session.evaluate,
            root_batch.layout,
            depth=depth,
            threads=threads,
            forward_rows=forward_rows,
            check=check,
            timings=timings,
            profiler=session.profiler,
        )
    rollout_seconds = perf_counter() - started
    if env.state_digest() != initial_digest:
        raise RuntimeError("Recording changed the live game position.")
    metrics = session.forward_metrics
    return Recording(
        PositionRecord(
            deal_seed=position.deal_seed,
            commands=position.commands,
            turn=obs.turn.turn_number,
            viewer_state_hash=viewer_hash,
            prior=prior.tolist(),
            world_seconds=world_seconds,
            rollout_seconds=rollout_seconds,
            evaluation_seconds=session.evaluation_seconds,
            evaluation_rows=session.rows,
            simulated_commands=int(result.commands.sum()),
            stepping_seconds=timings.stepping_seconds,
            encoding_seconds=timings.encoding_seconds,
            forward_seconds=session.forward_seconds,
            transfer_bytes=metrics.transfer_bytes if metrics.calls else None,
            transfer_copies=metrics.transfer_copies if metrics.calls else None,
            cuda_transfer_seconds=metrics.cuda_transfer_seconds
            if metrics.calls
            else None,
            cuda_model_seconds=metrics.cuda_model_seconds if metrics.calls else None,
            cuda_total_seconds=metrics.cuda_total_seconds if metrics.calls else None,
        ),
        result.by_depth,
    )


def save_recordings(
    output: Path,
    descriptor: PolicyDescriptor,
    session: TimedSession,
    recordings: Sequence[Recording],
) -> None:
    metadata = {
        "revision": source_commit([__file__]),
        "source": search_source_identity(),
        "policy": descriptor.id,
        "artifacts": descriptor.artifacts,
        "evaluator": session.runner_identity,
        "peak_rss_bytes": peak_rss_bytes(),
        "positions": [record.position.model_dump(mode="json") for record in recordings],
    }
    with atomic_output(output) as stream:
        np.savez_compressed(
            stream,
            metadata=json.dumps(metadata),
            **{
                f"values_{index}": record.values
                for index, record in enumerate(recordings)
            },
        )


def read_recordings(path: Path) -> list[Recording]:
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        return [
            Recording(PositionRecord.model_validate(position), archive[f"values_{i}"])
            for i, position in enumerate(metadata["positions"])
        ]


@dataclass(frozen=True)
class Prefix:
    target: FloatArray
    paired_se: float | None
    searched_actions: int


def score_prefix(record: Recording, budget: Budget) -> Prefix:
    depth, worlds, offers = record.values.shape
    prior = np.asarray(record.position.prior, dtype=np.float64)
    if not (
        1 <= budget.depth <= depth
        and 1 <= budget.worlds <= worlds
        and 0 <= budget.prior_floor <= 1
        and prior.shape == (offers,)
    ):
        raise ValueError("Budget or prior does not fit the recording.")
    restricted, actions = restrict_prior(prior, budget.prior_floor)
    if len(actions) == 1:
        return Prefix(restricted, None, 0)
    samples = record.values[budget.depth - 1, : budget.worlds]
    values = np.full_like(prior, np.nan)
    values[actions] = samples[:, actions].mean(axis=0)
    target = regularized_update(
        restricted,
        values,
        np.full_like(prior, 1 / offers),
        alpha=budget.alpha,
        beta=budget.beta,
    )
    top, runner_up = sorted(actions, key=lambda action: -target[action])[:2]
    se = None
    if budget.worlds > 1:
        paired = samples[:, top] - samples[:, runner_up]
        se = float(paired.std(ddof=1) / np.sqrt(budget.worlds))
    return Prefix(target, se, len(actions))


def ataraxos(
    descriptor: PolicyDescriptor,
    session: TimedSession,
    *,
    repeats: int,
    seeds: Sequence[int] = (42,),
    turns: Sequence[int] = TURNS,
    rollouts: int = ATARAXOS_ROLLOUTS,
    depth: int = 40,
    threads: int = 8,
) -> Iterator[dict[str, object]]:
    """Time a full decision with each native offer searched and no play deadline."""
    source = search_source_identity()
    revision = source_commit([__file__])
    selected = list(positions(seeds, turns))
    # Warm up every position before the timed sequence so Etude's Flame wall-time
    # span covers timed decisions only.
    for position in selected:
        offers = len(position.obs.action_space.actions)
        budget = ataraxos_budget(offers, rollouts=rollouts, depth=depth)
        session.reset_timings()
        record_position(
            position, session, worlds=budget.worlds, depth=budget.depth, threads=threads
        )
    for position in selected:
        offers = len(position.obs.action_space.actions)
        budget = ataraxos_budget(offers, rollouts=rollouts, depth=depth)
        for repeat in range(1, repeats + 1):
            session.reset_timings()
            started = perf_counter()
            with session.profiler.track("search"):
                record = record_position(
                    position,
                    session,
                    worlds=budget.worlds,
                    depth=budget.depth,
                    threads=threads,
                )
                with session.profiler.track("update"):
                    prefix = score_prefix(record, budget)
                    action = sample_search_target(prefix.target, seed=position.seed)
            seconds = perf_counter() - started
            phases = profiler_seconds(session.profiler)
            yield {
                **record.position.model_dump(mode="json"),
                **asdict(budget),
                "revision": revision,
                "source": source,
                "policy": descriptor.id,
                "evaluator": session.runner_identity,
                "legal_offers": offers,
                "rollouts": budget.worlds * offers,
                "action": action,
                "target": prefix.target.tolist(),
                "seconds": seconds,
                "phases": phases,
                "peak_rss_bytes": peak_rss_bytes(),
                "repeat": repeat,
            }


def score_grid(records: Sequence[Recording]) -> Iterator[dict[str, object]]:
    """Compare targets to the full-support maximum-budget update."""
    depth, worlds = (
        min(record.values.shape[0] for record in records),
        min(record.values.shape[1] for record in records),
    )
    for alpha, beta in product(ALPHA_GRID, BETA_GRID):
        reference = [
            score_prefix(r, Budget(worlds, depth, 0, alpha, beta)) for r in records
        ]
        for w, d, floor in product(
            sorted({worlds, *(w for w in WORLD_GRID if w <= worlds)}),
            sorted({depth, *(d for d in DEPTH_GRID if d <= depth)}),
            FLOOR_GRID,
        ):
            budget = Budget(w, d, floor, alpha, beta)
            prefixes = [score_prefix(r, budget) for r in records]
            ses = [p.paired_se for p in prefixes if p.paired_se is not None]
            yield {
                **asdict(budget),
                "positions": len(records),
                "mode_agreement": float(
                    np.mean(
                        [
                            p.target.argmax() == full.target.argmax()
                            for p, full in zip(prefixes, reference, strict=True)
                        ]
                    )
                ),
                "mean_total_variation": float(
                    np.mean(
                        [
                            0.5 * np.abs(p.target - full.target).sum()
                            for p, full in zip(prefixes, reference, strict=True)
                        ]
                    )
                ),
                "mean_paired_se": float(np.mean(ses)) if ses else None,
                "confidence_skips": sum(p.searched_actions == 0 for p in prefixes),
                "mean_searched_actions": float(
                    np.mean([p.searched_actions for p in prefixes])
                ),
            }


def throughput(
    position: Position,
    session: TimedSession,
    budgets: Sequence[int],
    *,
    depth: int,
    threads: int,
) -> Iterator[dict[str, object]]:
    record_position(position, session, worlds=2, depth=2, threads=threads)
    for worlds in budgets:
        run = record_position(
            position, session, worlds=worlds, depth=depth, threads=threads
        )
        row = run.position
        assert row.forward_seconds is not None
        yield {
            **row.model_dump(mode="json", exclude={"evaluation_rows"}),
            "worlds": worlds,
            "depth": depth,
            "peak_rss_bytes": peak_rss_bytes(),
            "evaluator": session.runner_identity,
            "forward_calls": len(row.evaluation_rows),
            "max_forward_rows": max(row.evaluation_rows, default=0),
            "evaluation_rows": sum(row.evaluation_rows),
            "preparation_and_checks_seconds": row.evaluation_seconds
            - row.forward_seconds,
            "commands_per_second": row.simulated_commands / row.rollout_seconds,
        }


def pairing_spec(match: Match[Deal]) -> PairingSpec:
    source = corpus_input()
    spec = held_out_pairing(
        Deal.model_validate(match.config), corpus_path(), source.sha256, arena=ARENA
    )
    matchup = spec.matchup.model_copy(update={"decklists": "open"})
    return replace(spec, matchup=matchup, game_seconds=900)


def seatings(checkpoint: CheckpointRef, deals: int) -> tuple[Seating[Deal], ...]:
    base = checkpoint_player(checkpoint).model_copy(update={"name": "base-policy"})
    panels = []
    for beta in (0.02, 1.0):
        config = LocalSearchConfig(
            worlds=16,
            depth=12,
            prior_floor=0.01,
            alpha=0.02,
            beta=beta,
            decision_seconds=120,
            sampling="physical_deal",
        )
        tag = f"beta-{beta:g}"
        name = f"search-{tag}"
        player = base.model_copy(
            update={
                "name": name,
                "config": {
                    "local_update": config.model_dump(mode="json"),
                },
            }
        )
        panels.extend(
            Seating[Deal](
                name=f"{name} deal {i + 1}",
                players=(player, base),
                config=held_out_deal(i, GPU_PRECISION),
                games=1,
                tags=(tag,),
            )
            for i in range(deals)
        )
    return tuple(panels)


def play(matches: Sequence[Match[Deal]], emit: Emit[Deal]) -> None:
    """Etude worker entry point. Keep throughput and replay evidence in its run."""
    if not matches:
        return
    if select_device() != "cuda":
        raise ValueError("Paired strength is measured on CUDA.")
    output = Path(os.environ["ETUDE_OUTPUT_DIR"])
    profile = output / "cuda-ataraxos.json"
    if not profile.exists():
        import torch

        player = matches[0].players[0]
        assert isinstance(player, CheckpointPlayer)
        with open_session(player.checkpoint.path) as (descriptor, session):
            if not session.runner_identity.endswith(f":cuda:{GPU_PRECISION}"):
                raise ValueError(
                    f"Unexpected CUDA evaluator: {session.runner_identity}"
                )
            atomic_json(
                profile,
                {
                    "gpu": torch.cuda.get_device_name(),
                    "cuda": torch.version.cuda,
                    "checkpoint": player.checkpoint.artifact.sha256,
                    "positions": list(ataraxos(descriptor, session, repeats=3)),
                },
            )

    def emit_result(match: Match[Deal], result: Tables | Result | Exception) -> None:
        if isinstance(result, Result):
            try:
                completed_games(match, result)
            except ValueError as error:
                emit(match, error)
                return
            result = replace(
                result,
                execution={
                    **result.execution,
                    "device": "cuda",
                    "precision": GPU_PRECISION,
                },
            )
        emit(match, result)

    batch = play_deals(matches, emit_result, pairing_spec, slots=GPU_SLOTS)
    atomic_json(output / f"wave-{uuid4().hex}.json", asdict(batch))


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    """Freeze the same checkpoint, search budget and deals for both beta arms."""
    from experiments.search_sweep import play

    return [
        EvalJob(
            play_batch=play,
            workers=1,
            tournament=Benchmark(
                name=ARENA,
                environment=Environment(
                    name=ARENA,
                    files=source_bundle_sha256(
                        [
                            *scoring_sources(),
                            Path(__file__).resolve(),
                            REPO_ROOT / "manabot/eval/search_seat.py",
                        ]
                    ),
                    config={
                        "pools": corpus_input().sha256,
                        "decks": "open",
                        "precision": GPU_PRECISION,
                    },
                ),
                seatings=seatings(GPU_CHECKPOINT, GPU_DEALS),
            ),
            inputs=(corpus_input(),),
            setup=machine_setup(" --extra artifacts --extra evaluation"),
            extras=("artifacts", "evaluation"),
            max_hours=3,
            max_usd=Decimal("4"),
            max_attempts=1,
        )
    ]


class BenchConfig(BaseModel):
    """Configuration for one timed Ataraxos-budget search job."""

    seeds: tuple[int, ...] = (42,)
    turns: tuple[int, ...] = TURNS
    rollouts: int = ATARAXOS_ROLLOUTS
    depth: int = 40
    repeats: int = 3
    threads: int = 8
    device: Literal["cuda", "mlx", "cpu"] = "cuda"
    bucketed_shapes: bool | None = None
    live_tokens: bool | None = None
    torch_profile: bool = True
    compare_baseline: bool = False
    compare_repeats: int = 5
    compare_forward_rows: int = Field(
        default=FORWARD_ROWS, exclude_if=lambda rows: rows == FORWARD_ROWS
    )


COMPACT_COMPARISON = {
    "bucketed_shapes": True,
    "live_tokens": True,
    "torch_profile": False,
    "compare_baseline": True,
}

BENCH_CHECKPOINTS: tuple[tuple[str, CheckpointRef, dict[str, object]], ...] = (
    ("ataraxos-w64", GPU_CHECKPOINT, {"bucketed_shapes": False, "live_tokens": False}),
    ("ataraxos-w64-compact", GPU_CHECKPOINT, COMPACT_COMPARISON),
    (
        "ataraxos-w384l8-matched",
        CHAMPION_CHECKPOINT,
        {**COMPACT_COMPARISON, "compare_forward_rows": 256},
    ),
)


def _capture_frontier_batch(
    position: Position, session: TimedSession, *, rollouts: int, threads: int
) -> managym.ObservationBatch:
    """Run one ply of the Ataraxos rollout and return its packed frontier batch."""
    env, obs = position.env, position.obs
    viewer = obs.agent.player_index
    viewer_hash = env.semantic_viewer_state_hash(viewer)
    frame = DecisionFrame.from_json(env.semantic_decision_frame_json())
    layout = session.observation_layout()
    offers = len(frame.offers)
    worlds = ataraxos_budget(offers, rollouts=rollouts, depth=1).worlds
    samples = list(
        islice(
            physical_search_worlds(
                env, frame, viewer_hash, seed=position.seed, check=lambda: None
            ),
            worlds,
        )
    )
    root = Root.from_physical_worlds(viewer, samples, list(range(offers)))
    captured: list[managym.ObservationBatch] = []

    def capture(batch: managym.ObservationBatch) -> tuple[np.ndarray, np.ndarray]:
        captured.append(batch)
        return session.evaluate(batch)

    rollout_values([root], capture, layout, depth=1, threads=threads, check=lambda: None)
    if not captured:
        raise RuntimeError("Frontier capture produced no batch.")
    return captured[0]


def profile_cuda_forward(
    checkpoint: Path,
    position: Position,
    session: TimedSession,
    output_dir: Path,
    *,
    rollouts: int = ATARAXOS_ROLLOUTS,
    threads: int = 8,
    repeats: int = 20,
) -> dict[str, object]:
    """Capture one 1,000-row frontier batch and measure torch profiler + bare floor."""
    import torch

    from manabot.backends.torch.arrays import (
        device_fields,
        host_tensor,
        on_device,
        readback,
        to_numpy,
        transfer,
    )
    from manabot.backends.torch.checkpoint import BACKEND
    from manabot.backends.torch.placement import torch_forward_context
    from manabot.policy.prepare import prepare as host_prepare

    assert session.evaluator is not None
    device = torch.device("cuda")
    model = session.evaluator.policy
    batch = _capture_frontier_batch(
        position, session, rollouts=rollouts, threads=threads
    )

    prep_started = perf_counter()
    prepared = model.prepare(batch, inference=True)
    prep_ms = (perf_counter() - prep_started) * 1000.0

    # Audit Prepared dimensions and transfer sizes.
    live_objects = prepared.validity.sum(axis=1)
    live_facts = (prepared.facts.linked != 0).sum(axis=1)
    live_relations = prepared.relation_valid.sum(axis=1)
    device_batch, transfer_bytes, transfer_copies = transfer(prepared, device)
    torch.cuda.synchronize(device)
    audit: dict[str, object] = {
        "batch_size": int(batch.batch_size),
        "prepared_batch": int(prepared.batch),
        "legal_shape": list(prepared.legal.shape),
        "legal_actions_total": int(prepared.legal.sum()),
        "object_slots_shape": list(prepared.validity.shape),
        "live_objects_min": int(live_objects.min()),
        "live_objects_median": float(np.median(live_objects)),
        "live_objects_max": int(live_objects.max()),
        "live_objects_mean": float(live_objects.mean()),
        "live_objects_total": int(live_objects.sum()),
        "fact_slots_shape": list(prepared.facts.kinds.shape),
        "live_facts_median": float(np.median(live_facts)),
        "live_facts_max": int(live_facts.max()),
        "live_facts_total": int(live_facts.sum()),
        "relation_slots_shape": list(prepared.relation_valid.shape),
        "live_relations_median": float(np.median(live_relations)),
        "live_relations_max": int(live_relations.max()),
        "transfer_bytes": int(transfer_bytes),
        "transfer_copies": int(transfer_copies),
        "prepare_ms": prep_ms,
    }

    # Baseline reference outputs for numerical parity checks.
    with torch_forward_context(GPU_PRECISION, device):
        ref_scores, ref_values = session.evaluator.forward(prepared)
    legal_mask = prepared.legal.astype(bool)

    def parity(scores: np.ndarray, values: np.ndarray) -> dict[str, float]:
        return {
            "max_legal_logit_diff": float(
                np.max(np.abs(scores[legal_mask] - ref_scores[legal_mask]))
            ),
            "max_value_diff": float(np.max(np.abs(values - ref_values))),
        }

    def bench_fn(fn) -> dict[str, float]:
        for _ in range(5):
            fn()
        torch.cuda.synchronize(device)
        wall_ms: list[float] = []
        cuda_ms: list[float] = []
        for _ in range(repeats):
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            t0 = perf_counter()
            start_ev.record()
            fn()
            end_ev.record()
            torch.cuda.synchronize(device)
            wall_ms.append((perf_counter() - t0) * 1000.0)
            cuda_ms.append(float(start_ev.elapsed_time(end_ev)))
        return {
            "wall_median_ms": float(np.median(wall_ms)),
            "wall_min_ms": float(np.min(wall_ms)),
            "wall_max_ms": float(np.max(wall_ms)),
            "cuda_median_ms": float(np.median(cuda_ms)),
            "cuda_min_ms": float(np.min(cuda_ms)),
            "cuda_max_ms": float(np.max(cuda_ms)),
        }

    # Unpinned slab copy helper (to isolate pin_memory() allocation overhead).
    def replace_arrays(value: object, move):
        if isinstance(value, np.ndarray):
            return move(value)
        if is_dataclass(value) and not isinstance(value, type):
            return replace(
                value,
                **{
                    name: replace_arrays(getattr(value, name), move)
                    for name in device_fields(type(value))
                },
            )
        if isinstance(value, tuple):
            return tuple(replace_arrays(child, move) for child in value)
        return value

    def unpinned_transfer(
        prep: Prepared[np.ndarray],
    ) -> Prepared[torch.Tensor]:
        slab_type = getattr(prep, "slab_type", None)
        slabs: dict[int, tuple[int, torch.Tensor]] = {}

        def move(array: np.ndarray) -> torch.Tensor:
            owner = array.base
            if (
                slab_type is None
                or not isinstance(owner, slab_type)
                or not array.flags.c_contiguous
            ):
                return host_tensor(array).to(device)
            block = slabs.get(id(owner))
            if block is None:
                values = np.frombuffer(owner, array.dtype)
                block = (values.ctypes.data, host_tensor(values).to(device))
                slabs[id(owner)] = block
            address, values = block
            start = (array.ctypes.data - address) // array.itemsize
            return values.narrow(0, start, array.size).view(array.shape)

        return replace_arrays(prep, move)

    # 1. Torch profiler trace on 3 warmed-up calls of session.evaluator.forward.
    for _ in range(3):
        session.evaluator.forward(prepared)
    torch.cuda.synchronize(device)
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=True,
    ) as prof:
        for _ in range(3):
            session.evaluator.forward(prepared)
        torch.cuda.synchronize(device)

    trace_path = output_dir / "torch-trace.json"
    prof.export_chrome_trace(str(trace_path))
    with trace_path.open("rb") as src, gzip.open(
        output_dir / "torch-trace.json.gz", "wb"
    ) as dst:
        dst.write(src.read())
    trace_path.unlink()

    def _op_rows(sort_key: str, limit: int = 30) -> list[dict[str, object]]:
        rows = []
        for event in prof.key_averages(group_by_input_shape=False):
            cuda_self = getattr(event, "self_device_time_total", None)
            if cuda_self is None:
                cuda_self = getattr(event, "self_cuda_time_total", 0.0)
            cuda_total = getattr(event, "device_time_total", None)
            if cuda_total is None:
                cuda_total = getattr(event, "cuda_time_total", 0.0)
            rows.append(
                {
                    "key": event.key,
                    "count": int(event.count),
                    "self_cuda_ms": float(cuda_self) / 1000.0,
                    "total_cuda_ms": float(cuda_total) / 1000.0,
                    "self_cpu_ms": float(event.self_cpu_time_total) / 1000.0,
                    "total_cpu_ms": float(event.cpu_time_total) / 1000.0,
                }
            )
        rows.sort(key=lambda item: float(item[sort_key]), reverse=True)
        return rows[:limit]

    # 2. Bare-forward floor and host/transfer/readback breakdown.
    floor: dict[str, object] = {}
    with torch_forward_context(GPU_PRECISION, device):
        floor["bare_gpu_only"] = bench_fn(lambda: model(device_batch))
        floor["bare_h2d_pinned_only"] = bench_fn(lambda: transfer(prepared, device))
        floor["bare_h2d_unpinned_only"] = bench_fn(
            lambda: unpinned_transfer(prepared)
        )
        floor["bare_h2d_pinned_plus_gpu"] = bench_fn(
            lambda: model(on_device(prepared, device))
        )
        floor["bare_h2d_unpinned_plus_gpu"] = bench_fn(
            lambda: model(unpinned_transfer(prepared))
        )

        def full_readback() -> tuple[np.ndarray, np.ndarray]:
            scores_t, values_t = model(on_device(prepared, device))
            scores, values = readback(scores_t, values_t)
            return np.where(prepared.legal, scores, -np.inf), values

        floor["bare_full_readback"] = bench_fn(full_readback)
    floor["session_forward"] = bench_fn(lambda: session.evaluator.forward(prepared))

    # 3. Layout and precision ablations on the exact same 1,000-row ObservationBatch.
    ablations: dict[str, object] = {}

    def run_variant(
        name: str,
        *,
        bucketed: bool = False,
        live_tokens: bool = False,
        precision: EvalPrecision = GPU_PRECISION,
        used_columns: bool = False,
    ) -> None:
        try:
            variant, _ = BACKEND.load_policy(
                checkpoint, bucketed_shapes=bucketed, live_tokens=live_tokens
            )
            variant.to(device).eval()
            with torch_forward_context(precision, device):
                variant.cache_programs()

            def do_prepare() -> Prepared[np.ndarray]:
                if not used_columns:
                    return variant.prepare(batch, inference=True)
                spec = variant._admission_spec()
                from manabot.policy import admission

                rows = admission.native_rows(batch, spec, bucketed=bucketed, admit=True)
                return host_prepare(
                    rows,
                    spec.packed_input,
                    admit=True,
                    include_programs=True,
                    attention="used_columns",
                    facts="used_columns",
                    value_token=variant.value_token is not None,
                    memory_summaries=variant.memory_summaries,
                    memory_fold=variant.config.decision_memory == "gru",
                    binding=variant._binding(),
                    select_programs=False,
                )

            t0 = perf_counter()
            v_prep = do_prepare()
            v_prep_ms = (perf_counter() - t0) * 1000.0
            v_dev, v_bytes, v_copies = transfer(v_prep, device)
            torch.cuda.synchronize(device)
            with torch_forward_context(precision, device):
                v_scores_t, v_values_t = variant(v_dev)
                v_scores = np.where(v_prep.legal, to_numpy(v_scores_t), -np.inf)
                v_values = to_numpy(v_values_t)
                gpu_only = bench_fn(lambda: variant(v_dev))
                h2d_only = bench_fn(lambda: transfer(v_prep, device))

                def full() -> tuple[np.ndarray, np.ndarray]:
                    st, vt = variant(on_device(v_prep, device))
                    sc, va = readback(st, vt)
                    return np.where(v_prep.legal, sc, -np.inf), va

                full_timing = bench_fn(full)
            ablations[name] = {
                "prepare_ms": v_prep_ms,
                "transfer_bytes": int(v_bytes),
                "transfer_copies": int(v_copies),
                "object_slots_shape": list(v_prep.validity.shape),
                "fact_slots_shape": list(v_prep.facts.kinds.shape),
                "gpu_only": gpu_only,
                "h2d_only": h2d_only,
                "full_forward": full_timing,
                "parity": parity(v_scores, v_values),
            }
            variant.clear_cache()
            torch.cuda.empty_cache()
        except Exception as exc:
            ablations[name] = {"error": f"{type(exc).__name__}: {exc}"}

    run_variant("live_tokens", live_tokens=True)
    run_variant("bucketed_shapes", bucketed=True)
    run_variant("bucketed_and_live_tokens", bucketed=True, live_tokens=True)
    run_variant("used_columns", used_columns=True)
    run_variant("tf32_padded", precision="tf32")
    run_variant(
        "tf32_bucketed_and_live_tokens",
        bucketed=True,
        live_tokens=True,
        precision="tf32",
    )

    receipt: dict[str, object] = {
        "gpu": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "turn": position.obs.turn.turn_number,
        "audit": audit,
        "floor": floor,
        "ablations": ablations,
        "top_cuda_ops": _op_rows("self_cuda_ms"),
        "top_cpu_ops": _op_rows("self_cpu_ms"),
    }
    atomic_json(output_dir / "cuda-profile-receipt.json", receipt)
    return receipt


@contextmanager
def _trace_rollout_commands() -> Iterator[list[list[int]]]:
    """Record every active branch's sampled Command per ply without altering play."""
    recorded: list[list[int]] = []
    original = managym.VectorEnv

    class TracedVectorEnv:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self._inner = original(*args, **kwargs)  # type: ignore[arg-type]

        def __getattr__(self, key: str) -> object:
            return getattr(self._inner, key)

        def step_into_buffers(
            self, actions: Sequence[int], active: Sequence[bool]
        ) -> object:
            recorded.append(
                [a if enabled else -1 for a, enabled in zip(actions, active, strict=True)]
            )
            return self._inner.step_into_buffers(actions, active)

    managym.VectorEnv = TracedVectorEnv  # type: ignore[misc]
    try:
        yield recorded
    finally:
        managym.VectorEnv = original


def run_matched_comparison(
    checkpoint: Path,
    config: BenchConfig,
    output_dir: Path,
) -> dict[str, object]:
    """Compare padded baseline vs compact candidate with alternating repeats."""
    import hashlib

    import torch

    selected = list(positions(config.seeds, config.turns))
    pairs: list[dict[str, object]] = []
    parity_rows: list[dict[str, object]] = []

    with (
        open_session(checkpoint, bucketed_shapes=False, live_tokens=False) as (
            _,
            baseline_session,
        ),
        open_session(
            checkpoint,
            bucketed_shapes=config.bucketed_shapes,
            live_tokens=config.live_tokens,
        ) as (_, candidate_session),
    ):
        # Warm up both arms on every position.
        for position in selected:
            offers = len(position.obs.action_space.actions)
            budget = ataraxos_budget(
                offers, rollouts=config.rollouts, depth=config.depth
            )
            for sess in (baseline_session, candidate_session):
                sess.reset_timings()
                record_position(
                    position,
                    sess,
                    worlds=budget.worlds,
                    depth=budget.depth,
                    threads=config.threads,
                    forward_rows=config.compare_forward_rows,
                )

        # Exact behavior + sampled Command parity check on each position.
        for position in selected:
            offers = len(position.obs.action_space.actions)
            budget = ataraxos_budget(
                offers, rollouts=config.rollouts, depth=config.depth
            )
            arm_results: dict[str, tuple[Recording, Prefix, int, list[list[int]]]] = {}
            for arm_name, sess in (
                ("baseline", baseline_session),
                ("candidate", candidate_session),
            ):
                sess.reset_timings()
                with _trace_rollout_commands() as trace:
                    rec = record_position(
                        position,
                        sess,
                        worlds=budget.worlds,
                        depth=budget.depth,
                        threads=config.threads,
                        forward_rows=config.compare_forward_rows,
                    )
                pref = score_prefix(rec, budget)
                act = sample_search_target(pref.target, seed=position.seed)
                arm_results[arm_name] = (rec, pref, act, trace)
            b_rec, b_pref, b_act, b_trace = arm_results["baseline"]
            c_rec, c_pref, c_act, c_trace = arm_results["candidate"]
            b_bytes = json.dumps(b_trace, separators=(",", ":")).encode()
            c_bytes = json.dumps(c_trace, separators=(",", ":")).encode()
            differing = sum(
                ba != ca
                for bp, cp in zip(b_trace, c_trace, strict=True)
                for ba, ca in zip(bp, cp, strict=True)
            )
            total_cmds = sum(a >= 0 for ply in b_trace for a in ply)
            parity_rows.append(
                {
                    "turn": position.obs.turn.turn_number,
                    "legal_offers": offers,
                    "rollouts": budget.worlds * offers,
                    "baseline_action": b_act,
                    "candidate_action": c_act,
                    "action_match": b_act == c_act,
                    "baseline_commands": b_rec.position.simulated_commands,
                    "candidate_commands": c_rec.position.simulated_commands,
                    "baseline_trace_sha256": hashlib.sha256(b_bytes).hexdigest(),
                    "candidate_trace_sha256": hashlib.sha256(c_bytes).hexdigest(),
                    "command_trace_exact_match": b_bytes == c_bytes,
                    "differing_commands": differing,
                    "total_commands": total_cmds,
                    "max_prior_diff": float(
                        np.max(
                            np.abs(
                                np.asarray(b_rec.position.prior)
                                - np.asarray(c_rec.position.prior)
                            )
                        )
                    ),
                    "max_target_diff": float(np.max(np.abs(b_pref.target - c_pref.target))),
                    "max_ply0_value_diff": float(
                        np.max(np.abs(b_rec.values[0] - c_rec.values[0]))
                    ),
                    "max_leaf_value_diff": float(
                        np.max(np.abs(b_rec.values[-1] - c_rec.values[-1]))
                    ),
                }
            )

        # Alternating timed repeats (A-B, B-A, A-B, ...) per position.
        for position in selected:
            offers = len(position.obs.action_space.actions)
            budget = ataraxos_budget(
                offers, rollouts=config.rollouts, depth=config.depth
            )
            for pair_idx in range(1, config.compare_repeats + 1):
                order = (
                    (("baseline", baseline_session), ("candidate", candidate_session))
                    if pair_idx % 2 == 1
                    else (
                        ("candidate", candidate_session),
                        ("baseline", baseline_session),
                    )
                )
                pair_entry: dict[str, object] = {
                    "turn": position.obs.turn.turn_number,
                    "pair": pair_idx,
                    "order": [name for name, _ in order],
                }
                for arm_name, sess in order:
                    sess.reset_timings()
                    started = perf_counter()
                    with sess.profiler.track("search"):
                        rec = record_position(
                            position,
                            sess,
                            worlds=budget.worlds,
                            depth=budget.depth,
                            threads=config.threads,
                            forward_rows=config.compare_forward_rows,
                        )
                        with sess.profiler.track("update"):
                            pref = score_prefix(rec, budget)
                            act = sample_search_target(pref.target, seed=position.seed)
                    elapsed = perf_counter() - started
                    pair_entry[arm_name] = {
                        "seconds": elapsed,
                        "rollout_seconds": rec.position.rollout_seconds,
                        "forward_seconds": rec.position.forward_seconds,
                        "forward_calls": len(rec.position.evaluation_rows),
                        "forward_rows_max": max(rec.position.evaluation_rows, default=0),
                        "evaluation_seconds": rec.position.evaluation_seconds,
                        "stepping_seconds": rec.position.stepping_seconds,
                        "encoding_seconds": rec.position.encoding_seconds,
                        "transfer_bytes": rec.position.transfer_bytes,
                        "cuda_transfer_seconds": rec.position.cuda_transfer_seconds,
                        "cuda_model_seconds": rec.position.cuda_model_seconds,
                        "cuda_total_seconds": rec.position.cuda_total_seconds,
                        "simulated_commands": rec.position.simulated_commands,
                        "action": act,
                        "phases": profiler_seconds(sess.profiler),
                    }
                pairs.append(pair_entry)

    result: dict[str, object] = {
        "gpu": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "evaluator": candidate_session.runner_identity,
        "forward_rows": config.compare_forward_rows,
        "candidate": {
            "bucketed_shapes": config.bucketed_shapes,
            "live_tokens": config.live_tokens,
        },
        "parity": parity_rows,
        "pairs": pairs,
    }
    atomic_json(output_dir / "matched-comparison.json", result)
    return result


def bench(config: BenchConfig) -> None:
    """Etude TrainingJob entry point: log one decision row per searched position."""
    from etude.train.tracking import track

    previous_device = os.environ.get("MANABOT_EVAL_DEVICE")
    os.environ["MANABOT_EVAL_DEVICE"] = config.device
    try:
        with track(clocks=["decisions"], config=config) as run:
            checkpoint = run.input("policy")
            decisions: list[dict[str, object]] = []
            with open_session(
                checkpoint,
                bucketed_shapes=config.bucketed_shapes,
                live_tokens=config.live_tokens,
            ) as (descriptor, session):
                for index, row in enumerate(
                    ataraxos(
                        descriptor,
                        session,
                        repeats=config.repeats,
                        seeds=config.seeds,
                        turns=config.turns,
                        rollouts=config.rollouts,
                        depth=config.depth,
                        threads=config.threads,
                    ),
                    start=1,
                ):
                    decisions.append(row)
                    eval_rows = row["evaluation_rows"]
                    assert isinstance(eval_rows, list)
                    phases = row["phases"]
                    assert isinstance(phases, dict)
                    rollout_s = float(row["rollout_seconds"])  # type: ignore[arg-type]
                    sim_cmds = int(row["simulated_commands"])  # type: ignore[arg-type]
                    metrics_row: dict[str, object] = {
                        "decisions": index,
                        **phases,
                        "search/seconds": float(row["seconds"]),  # type: ignore[arg-type]
                        "search/rollout_seconds": rollout_s,
                        "search/commands_per_second": sim_cmds / rollout_s
                        if rollout_s > 0
                        else 0.0,
                        "search/simulated_commands": sim_cmds,
                        "search/forward_calls": len(eval_rows),
                        "search/forward_rows_total": sum(eval_rows),
                        "search/forward_rows_max": max(eval_rows, default=0),
                        "search/forward_rows_mean": float(np.mean(eval_rows))
                        if eval_rows
                        else 0.0,
                        "search/peak_rss_bytes": int(row["peak_rss_bytes"]),  # type: ignore[arg-type]
                        "search/turn": int(row["turn"]),  # type: ignore[arg-type]
                        "search/repeat": int(row["repeat"]),  # type: ignore[arg-type]
                    }
                    for key in (
                        "transfer_bytes",
                        "transfer_copies",
                        "cuda_transfer_seconds",
                        "cuda_model_seconds",
                        "cuda_total_seconds",
                    ):
                        if row.get(key) is not None:
                            metrics_row[f"search/{key}"] = row[key]
                    run.log(metrics_row)
                atomic_json(
                    run.out / "ataraxos-decisions.json",
                    {
                        "evaluator": session.runner_identity,
                        "policy": descriptor.id,
                        "decisions": decisions,
                    },
                )
                if config.torch_profile and config.device == "cuda":
                    first_position = next(
                        positions(config.seeds[:1], config.turns[:1])
                    )
                    profile_cuda_forward(
                        checkpoint,
                        first_position,
                        session,
                        run.out,
                        rollouts=config.rollouts,
                        threads=config.threads,
                    )
            if config.compare_baseline and config.device == "cuda":
                run_matched_comparison(checkpoint, config, run.out)
    finally:
        if previous_device is None:
            os.environ.pop("MANABOT_EVAL_DEVICE", None)
        else:
            os.environ["MANABOT_EVAL_DEVICE"] = previous_device


def training_jobs() -> list[TrainingJob[BenchConfig]]:
    """Timed Ataraxos search jobs with nested `time/` Flame telemetry."""
    from experiments.search_sweep import BenchConfig as JobConfig, bench

    smoke = JobConfig(
        turns=(3,),
        rollouts=16,
        depth=2,
        repeats=1,
        device="cpu",
        torch_profile=False,
        compare_baseline=False,
    )
    return [
        TrainingJob(
            name=name,
            train=bench,
            config=JobConfig(**overrides),
            smoke=smoke,
            inputs=checkpoint_inputs_for(checkpoint, "policy"),
            seeds=(42,),
            setup=machine_setup(" --extra artifacts --extra evaluation"),
            extras=("artifacts", "evaluation"),
            max_hours=0.5,
            max_usd=Decimal("1.50"),
            max_attempts=1,
        )
        for name, checkpoint, overrides in BENCH_CHECKPOINTS
    ]


def report() -> Report:
    return Report(
        evals=(Anchors(),),
        score=Score(
            table="plays", value="score", reference=0.5, unit="games", range=(0, 1)
        ),
        perf=(
            Flame(),
            Series(
                title="Decision time",
                keys=(
                    "time/search",
                    "time/search/rollout",
                    "time/search/rollout/forward",
                    "time/search/rollout/prepare",
                    "time/search/rollout/step",
                    "time/search/rollout/encode",
                    "time/search/rollout/sample",
                    "time/search/worlds",
                ),
                unit="seconds",
            ),
            Series(
                title="Forward breakdown",
                keys=(
                    "time/search/rollout/forward/transfer",
                    "time/search/rollout/forward/model",
                    "time/search/rollout/forward/sync",
                    "time/search/rollout/forward/readback",
                    "time/search/rollout/forward/mask",
                    "search/cuda_transfer_seconds",
                    "search/cuda_model_seconds",
                ),
                unit="seconds",
            ),
            Series(
                title="Rollout throughput",
                keys=("search/commands_per_second",),
                unit="Commands/s",
            ),
        ),
        ml=(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("demo", "record", "throughput"):
        command = commands.add_parser(name)
        command.add_argument("--checkpoint", required=True, type=Path)
        command.add_argument(
            "--seeds",
            type=int,
            nargs="+",
            default=POSITIONS if name == "record" else (42,),
        )
        command.add_argument(
            "--turns", type=int, nargs="+", default=TURNS if name == "record" else (3,)
        )
        command.add_argument(
            "--depth", type=int, default=40 if name == "record" else 12
        )
        command.add_argument("--threads", type=int, default=8)
    demo_cli = commands.choices["demo"]
    demo_cli.add_argument("--worlds", type=int, default=128)
    demo_cli.add_argument("--probe-worlds", type=int, default=16)
    demo_cli.add_argument("--prior-floor", type=float, default=0.01)
    demo_cli.add_argument("--repeats", type=int, default=1)
    record_cli = commands.choices["record"]
    record_cli.add_argument("--worlds", type=int, default=512)
    record_cli.add_argument("--out", required=True, type=Path)
    commands.choices["throughput"].add_argument(
        "--worlds", type=int, nargs="+", default=(16, 64, 128, 512)
    )
    commands.add_parser("score").add_argument("recording", type=Path)
    ataraxos_cli = commands.add_parser("ataraxos")
    ataraxos_cli.add_argument("--checkpoint", required=True, type=Path)
    play_cli = commands.add_parser("play")
    play_cli.add_argument("--checkpoint", required=True, type=Path)
    play_cli.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "score":
        print(json.dumps(list(score_grid(read_recordings(args.recording))), indent=2))
        return
    if args.command == "play":
        ref = checkpoint_ref(args.checkpoint, ARENA)
        matches = [
            match for panel in seatings(ref, GPU_DEALS) for match in panel.matches()
        ]
        os.environ["ETUDE_OUTPUT_DIR"] = str(args.out)

        def emit(match: Match[Deal], result: Tables | Result | Exception) -> None:
            if isinstance(result, Exception):
                raise result
            rows = result.tables if isinstance(result, Result) else result
            atomic_json(args.out / "matches" / f"{match.key}.json", rows["plays"])

        play(matches, emit)
        return
    with open_session(args.checkpoint) as (descriptor, session):
        if args.command == "ataraxos":
            for row in ataraxos(descriptor, session, repeats=3):
                print(json.dumps(row), flush=True)
            return
        selected = positions(args.seeds, args.turns)
        if args.command == "demo":
            source = search_source_identity()
            for position in selected:
                for _ in range(args.repeats):
                    budget = Budget(args.worlds, args.depth, args.prior_floor)
                    for row in demo(
                        position,
                        descriptor,
                        session,
                        budget,
                        probe_worlds=args.probe_worlds,
                        threads=args.threads,
                        source=source,
                    ):
                        print(json.dumps(row), flush=True)
        elif args.command == "throughput":
            for position in selected:
                for row in throughput(
                    position,
                    session,
                    args.worlds,
                    depth=args.depth,
                    threads=args.threads,
                ):
                    print(json.dumps(row), flush=True)
        else:
            recordings = [
                record_position(
                    position,
                    session,
                    worlds=args.worlds,
                    depth=args.depth,
                    threads=args.threads,
                )
                for position in selected
            ]
            save_recordings(args.out, descriptor, session, recordings)


if __name__ == "__main__":
    main()
