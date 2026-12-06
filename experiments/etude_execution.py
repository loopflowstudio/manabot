"""Exploratory execution comparison; run each arm on the same rented GPU.

The main arm runs this file from an archive of the reference revision, with
the branch's resolved Elemental settings supplied as JSON. No historical
regime or evidence is changed. The branch arm is a normal Etude recipe.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from functools import cache
import json
import os
from pathlib import Path
import time
from typing import TYPE_CHECKING, Literal

from etude.checkpoints import CheckpointRef
from etude.eval.records import Match
from etude.eval.result import Emit
from etude.jobs import TrainingJob
from etude.report import Report, Series, markdown_file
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
    from manabot.training.panels import ML, PERF

    return Report(
        title="What adopting Etude changed in self-play",
        summary=(
            "The Etude branch and main ran within about 1% on an A6000, "
            "and stopped and resumed training matched the uninterrupted endpoint's "
            "score on every replay-verified leg."
        ),
        tier="experiment",
        verdict="kept",
        tags=("throughput", "etude", "training", "resume", "evaluation"),
        revisit=(
            "Declaration fsync stalls recur under measured storage conditions.",
            "Queued execution or native worker failures need a matched comparison.",
        ),
        lead=Series(
            title="Active self-play phases",
            keys=("time/collection", "time/learning"),
            unit="seconds",
            caption="The active throughput comparison counts collection and learning together.",
        ),
        body=markdown_file("reports/etude-execution.md"),
        perf=PERF,
        ml=ML,
    )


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
            # The branch derives these shapes from the device.
            bucketed_shapes=True,
            live_tokens=values["device"] == "cuda",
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


def play_batch(matches: Sequence[Match], emit: Emit) -> None:
    """Head-to-head deals whose policies log each forward's batch size."""
    from manabot.eval.batch_play import play_deals
    from manabot.eval.head_to_head import deal_spec

    batches = Path(os.environ["EXECUTION_BATCHES"])
    play_deals(
        matches,
        emit,
        deal_spec,
        policies_for=lambda target: measured_policies(target, batches),
    )


def evaluate(path: Path, out: Path) -> None:
    """Replay-checked paired deals with mirrors against the heuristic."""
    from etude.eval.tournament import evaluating

    from manabot.eval.head_to_head import (
        DEFAULT_MATCHUP,
        deal_matches,
        environment,
        local_player,
        seat,
    )

    matches = deal_matches(
        [local_player(path)],
        seat("heuristic"),
        tuple(range(1_915_100_000, 1_915_100_016)),
        DEFAULT_MATCHUP,
        mirrors=True,
        game_seconds=60,
    )
    out.mkdir(parents=True)
    os.environ["ETUDE_OUTPUT_DIR"] = str(out.resolve())
    os.environ["EXECUTION_BATCHES"] = str((out / "batches.jsonl").resolve())
    started = time.perf_counter()
    with evaluating(
        environment("float32"),
        experiment=out.name,
        matches=matches,
        directory=out / "track",
    ) as active:
        result = active.play_batch(play_batch)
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
