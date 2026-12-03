"""Measure Academy search latency, score recorded prefixes, and play TLA finalists.

The recording uses Academy's physical draw and neural rollout loop. Offline
scores slice the same depth/world/action cube. Playing strength uses Etude's
four-leg replay-checked arena with the same physical draw.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from itertools import islice, product
import json
from math import ceil
import os
from pathlib import Path
import resource
import sys
from time import perf_counter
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
from etude.jobs import EvalJob, ExperimentState
from etude.records import ArtifactRef
from etude.report import Anchors, Report, Score
import numpy as np
from pydantic import BaseModel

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
from manabot.infra.provenance import REPO_ROOT, source_bundle_sha256
from manabot.policy.prepare import Prepared
from manabot.recipes.tla_trophy_pools import corpus_input, corpus_path
from manabot.sim.matchup import selected_match
from manabot.sim.policy_provider import BaselineFactory, BaselineSession
from manabot.sim.registration import EvalPrecision
from manabot.sim.search.local_update_receipt import LocalSearchConfig
import managym
from managym.decision import DecisionFrame
from managym.policy import PolicyDescriptor, PolicyRunner, PolicySpec
from managym.search import (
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


@dataclass(frozen=True)
class Budget:
    worlds: int
    depth: int
    prior_floor: float
    alpha: float = 0.02
    beta: float = 1.0


FINALISTS = (Budget(16, 12, 0.01, beta=0.02), Budget(16, 12, 0.01, beta=1))


class TimedSession(BaselineSession):
    """A real Academy session with synchronous forward and preparation timing."""

    def __init__(self, spec: PolicySpec, *, seed: int) -> None:
        super().__init__(spec, seed=seed)
        self.rows: list[int] = []
        self.seconds = 0.0
        self.forward_seconds = 0.0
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

    def evaluate(
        self, batch: managym.ObservationBatch
    ) -> tuple[np.ndarray, np.ndarray]:
        started = perf_counter()
        result = super().evaluate(batch)
        self.seconds += perf_counter() - started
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


@dataclass(frozen=True)
class Recording:
    position: PositionRecord
    values: FloatArray  # [depth, worlds, all native offers], in signed outcome units


@contextmanager
def open_session(checkpoint: Path) -> Iterator[tuple[PolicyDescriptor, TimedSession]]:
    spec = PolicySpec("manabot", str(checkpoint))
    factory = BaselineFactory(spec)
    setup = EngineMatch(selected_match()).to_rust()
    factory.admit(setup)
    descriptor = factory.describe()
    if not descriptor.supports_search:
        raise ValueError(
            descriptor.search_reason or "Checkpoint does not support search."
        )
    session = TimedSession(spec, seed=0)
    try:
        yield descriptor, session
    finally:
        session.close()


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
    first_forward, initial_forward_seconds = len(session.rows), session.seconds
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
            rows = session.rows[first_forward:]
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
                "evaluation_seconds": session.seconds - initial_forward_seconds,
                "evaluation_rows": sum(rows),
                "forwards": len(rows),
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


def ataraxos_budget(legal_offers: int) -> Budget:
    """Give every offer the same number of worlds, rounding up to the target."""
    return Budget(ceil(ATARAXOS_ROLLOUTS / legal_offers), 40, 0, alpha=0.002, beta=0.02)


def record_position(
    position: Position, session: TimedSession, *, worlds: int, depth: int, threads: int
) -> Recording:
    """Keep all offers and capture each depth in a single rollout."""
    SearchConfig(worlds=worlds, depth=depth)
    env, obs = position.env, position.obs
    initial_digest = env.state_digest()
    viewer = obs.agent.player_index
    viewer_hash = env.semantic_viewer_state_hash(viewer)
    frame = DecisionFrame.from_json(env.semantic_decision_frame_json())
    layout = session.observation_layout()
    root_batch = managym.encode_observation_batch([obs], layout)
    logits, _ = session.evaluate(root_batch)
    (prior,) = policy_probabilities(logits, root_batch.action_counts)
    if len(prior) != len(frame.offers):
        raise ValueError("Recording requires one prior per native offer.")
    actions = list(range(len(prior)))

    def check() -> None:
        pass

    started = perf_counter()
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
    first_forward, initial_forward_seconds = len(session.rows), session.seconds
    initial_model_seconds = session.forward_seconds
    timings = RolloutTimings()
    started = perf_counter()
    (result,) = rollout_values(
        [root],
        session.evaluate,
        layout,
        depth=depth,
        threads=threads,
        check=check,
        timings=timings,
    )
    rollout_seconds = perf_counter() - started
    if env.state_digest() != initial_digest:
        raise RuntimeError("Recording changed the live game position.")
    return Recording(
        PositionRecord(
            deal_seed=position.deal_seed,
            commands=position.commands,
            turn=obs.turn.turn_number,
            viewer_state_hash=viewer_hash,
            prior=prior.tolist(),
            world_seconds=world_seconds,
            rollout_seconds=rollout_seconds,
            evaluation_seconds=session.seconds - initial_forward_seconds,
            evaluation_rows=session.rows[first_forward:],
            simulated_commands=int(result.commands.sum()),
            stepping_seconds=timings.stepping_seconds,
            encoding_seconds=timings.encoding_seconds,
            forward_seconds=session.forward_seconds - initial_model_seconds,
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
    descriptor: PolicyDescriptor, session: TimedSession, *, repeats: int
) -> Iterator[dict[str, object]]:
    """Time a full decision with each native offer searched and no play deadline."""
    source = search_source_identity()
    revision = source_commit([__file__])
    for position in positions((42,), TURNS):
        offers = len(position.obs.action_space.actions)
        budget = ataraxos_budget(offers)
        for repeat in range(repeats + 1):
            started = perf_counter()
            record = record_position(
                position, session, worlds=budget.worlds, depth=budget.depth, threads=8
            )
            prefix = score_prefix(record, budget)
            action = sample_search_target(prefix.target, seed=position.seed)
            seconds = perf_counter() - started
            if repeat:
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


def seatings(
    checkpoint: CheckpointRef, finalists: Sequence[Budget], deals: int
) -> tuple[Seating[Deal], ...]:
    base = checkpoint_player(checkpoint).model_copy(update={"name": "base-policy"})
    panels = []
    for arm in finalists:
        config = LocalSearchConfig(
            worlds=arm.worlds,
            depth=arm.depth,
            prior_floor=arm.prior_floor,
            alpha=arm.alpha,
            beta=arm.beta,
            decision_seconds=120,
            sampling="physical_deal",
        )
        name = f"search-beta-{arm.beta:g}"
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
                tags=(f"beta-{arm.beta:g}",),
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
                seatings=seatings(GPU_CHECKPOINT, FINALISTS, GPU_DEALS),
            ),
            inputs=(corpus_input(),),
            setup=machine_setup(" --extra artifacts --extra evaluation"),
            extras=("artifacts", "evaluation"),
            max_hours=3,
            max_usd=Decimal("5"),
            max_attempts=1,
        )
    ]


def report() -> Report:
    return Report(
        evals=(Anchors(),),
        score=Score(
            table="plays", value="score", reference=0.5, unit="games", range=(0, 1)
        ),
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
            match
            for panel in seatings(ref, FINALISTS, GPU_DEALS)
            for match in panel.matches()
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
