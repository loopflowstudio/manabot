"""Exploratory execution comparison; run each arm on the same rented GPU.

The main arm runs this file from an archive of the reference revision, with
the branch's resolved Elemental settings supplied as JSON. No historical
regime or evidence is changed. The branch arm is a normal Etude recipe.
"""

from __future__ import annotations

import argparse
from functools import cache
import json
import os
from pathlib import Path
import time
from typing import TYPE_CHECKING, Literal

from etude.checkpoints import CheckpointRef
from etude.eval.records import Match
from etude.eval.result import Tables
from etude.jobs import TrainingJob
from etude.report import Report
from pydantic import BaseModel

if TYPE_CHECKING:
    import numpy as np

    from manabot.eval.agent_loader import EvalTarget, Logits
    from manabot.eval.agents import PolicyCache
    from manabot.policy.prepare import Prepared
    from manabot.sim.registration import EvalPrecision
    from manabot.training.loops.self_play import SelfPlay


class Config(BaseModel):
    workload: Literal["elemental", "baseline"] = "elemental"
    device: Literal["cpu", "cuda"] = "cuda"
    updates: int = 3
    stop_at: int | None = None


def settings(config: Config) -> "SelfPlay":
    from manabot.recipes.baseline import BaselineConfig, settings as baseline
    from manabot.recipes.builders import elemental_self_play

    if config.workload == "baseline":
        return baseline(BaselineConfig(updates=config.updates, device=config.device))
    return elemental_self_play().model_copy(update={"device": config.device})


def report() -> Report:
    from manabot.training.panels import self_play_report

    return self_play_report()


def train(config: Config) -> None:
    from etude.train.tracking import track

    from manabot.training.loops.self_play import CLOCKS, self_play

    with track(clocks=CLOCKS, config=config) as run:
        # Time the real save calls, including calls that decide no save is due.
        save = run.save
        durations: list[float] = []

        def timed_save() -> None:
            if config.stop_at == run.at("updates"):
                Path(os.environ["ETUDE_STOP_FILE"]).touch()
            started = time.perf_counter()
            save()
            durations.append(time.perf_counter() - started)

        run.save = timed_save
        try:
            self_play(settings(config), run, updates=config.updates)
        finally:
            with (run.out / "save-times.jsonl").open("a") as output:
                output.write(json.dumps(durations) + "\n")


def training_jobs() -> list[TrainingJob]:
    return [
        TrainingJob(
            name="comparison", train=train, config=Config(), seeds=(197,), max_hours=1
        )
    ]


def main_arm(path: Path, out: Path) -> None:
    """Use the reference revision's executor with exactly the resolved inputs."""
    from manabot.backends import resolve
    from manabot.training.execution import execute_regime
    from manabot.training.regime import Execution, TrainingRegime, TrainSelfPlay
    from manabot.verify.store import VerifyStore

    values = json.loads(path.read_text())
    stage_keys = (
        "streams",
        "transitions",
        "games_per_stream",
        "learning_seats",
        "batch_closure",
        "matchup_curriculum",
        "learning",
        "behavior",
        "game_errors",
    )
    stage = TrainSelfPlay(
        id="elemental",
        operation="train_self_play",
        updates=3,
        execution=Execution(
            device="cuda",
            precision=values["precision"],
            wall_seconds=1200,
            workers=values["workers"],
            threads=values["threads"],
            bucketed_shapes=values["bucketed_shapes"],
            live_tokens=values["live_tokens"],
        ),
        **{key: values[key] for key in stage_keys},
    )
    regime = TrainingRegime(
        id="etude-execution-elemental",
        world=values["world"],
        match=values["match"],
        observation=values["observation"],
        agent=values["model"],
        stages=[stage],
        wall_seconds=1200,
        schedule_clock="iteration_fraction",
    )
    with VerifyStore(out.with_suffix(".sqlite")) as store:
        result = execute_regime(regime, 197, out, store, backend=resolve("torch"))
    out.with_suffix(".json").write_text(result.model_dump_json(indent=2))
    if result.status != "completed":
        raise RuntimeError(f"main arm {result.status}: {result.error}")


@cache
def measured_policies(device: EvalTarget, destination: Path) -> PolicyCache:
    """Retain the forward sizes produced by each evaluation worker."""
    from manabot.eval.agent_loader import load_with_precision
    from manabot.eval.agents import PolicyCache

    def load(ref: CheckpointRef, precision: EvalPrecision) -> Logits:
        forward = load_with_precision(ref, precision, device=device)

        def measured(batch: Prepared[np.ndarray]) -> np.ndarray:
            result = forward(batch)
            with destination.open("a") as output:
                output.write(
                    json.dumps({"batch": batch.batch, "device": device}) + "\n"
                )
            return result

        return measured

    return PolicyCache(load)


def play(match: Match) -> Tables:
    from manabot.eval.agent_loader import select_device
    from manabot.eval.agents import scalar_players
    from manabot.eval.benchmark import play_match

    policies = measured_policies(select_device(), Path(os.environ["EXECUTION_BATCHES"]))
    return play_match(
        match, scalar_players(match, policies=policies), read=policies.read
    )


def evaluate(path: Path, out: Path) -> None:
    """Replay-checked paired deals through the production managed callback."""
    from etude.eval.records import (
        Benchmark,
        CheckpointSlot,
        Code,
        Composition,
        Environment,
        Seating,
    )
    from etude.eval.tournament import evaluating
    from etude.records import ArtifactRef

    from manabot.backends import resolve
    from manabot.eval.agents import etude_registration
    from manabot.eval.benchmark import Conditions
    from manabot.eval.local import checkpoint_request
    from manabot.infra.identity import canonical_sha256, file_sha256
    from manabot.infra.provenance import runtime_fingerprints
    from manabot.sim.registration import ETUDE_COMPUTE_CLASS

    request = checkpoint_request(
        path,
        backend=resolve("torch"),
        include_mirrors=True,
        deal_seeds=tuple(range(1_915_100_000, 1_915_100_016)),
        game_seconds=60,
    )
    ref = CheckpointRef(
        address="execution/policy",
        artifact=ArtifactRef(
            uri=path.resolve().as_uri(),
            sha256=file_sha256(path),
            size_bytes=path.stat().st_size,
        ),
    )
    candidate = etude_registration(request.candidate)
    tournament = Benchmark(
        name="execution-cuda-agents-v1",
        environment=Environment(
            name="execution-comparison",
            files=canonical_sha256(
                {
                    "harness": file_sha256(Path(__file__)),
                    "runtime": runtime_fingerprints(),
                }
            ),
        ),
        seatings=tuple(
            Seating(
                name=f"deal-{deal}",
                players=(
                    Composition(
                        type="etude:configured",
                        fields={
                            "over": CheckpointSlot().model_dump(mode="json"),
                            "config": {
                                "registration": candidate.model_dump(mode="json")
                            },
                        },
                    ),
                    Code(
                        name="heuristic",
                        config={
                            "registration": request.opponent.model_dump(mode="json")
                        },
                    ),
                ),
                config=Conditions(
                    deal=deal,
                    key=request.key.model_copy(
                        update={
                            "evaluation_compute_envelope_id": ETUDE_COMPUTE_CLASS,
                            "arena_version": "execution-cuda-agents-v1",
                        }
                    ),
                    game_seconds=60,
                    max_commands=10_000,
                ).model_dump(mode="json"),
                games=1,
            )
            for deal in request.deal_seeds
        ),
    )
    out.mkdir(parents=True)
    os.environ["ETUDE_OUTPUT_DIR"] = str(out.resolve())
    os.environ["EXECUTION_BATCHES"] = str((out / "batches.jsonl").resolve())
    started = time.perf_counter()
    with evaluating(
        tournament, experiment=out.name, checkpoint=ref, directory=out / "track"
    ) as active:
        result = active.play(play)
    (out / "result.json").write_text(
        json.dumps(
            {
                "elapsed": time.perf_counter() - started,
                "result": result.model_dump(mode="json"),
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("settings", "main", "eval"))
    parser.add_argument("--path", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "settings":
        args.out.write_text(settings(Config()).model_dump_json(indent=2))
    elif args.mode == "main":
        main_arm(args.path, args.out)
    else:
        evaluate(args.path, args.out)


if __name__ == "__main__":
    # Etude workers import the callback from this module.
    from experiments.etude_execution import main

    main()
