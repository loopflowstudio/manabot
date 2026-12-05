"""Declare the TLA search ladder and read its Etude deliveries offline.

A stage file selects a deployment, panel, and measured or frozen comparison
budgets. Keep the same file when retrying a delivery and use a fresh pass ID
for a deliberate remeasurement.
"""

import argparse
from collections.abc import Sequence
from dataclasses import replace
from decimal import Decimal
import json
from math import isfinite
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from etude.checkpoints import CheckpointRef
from etude.eval.records import Match
from etude.eval.result import Result
from etude.jobs import EvalJob, ExperimentState
from etude.records import ArtifactRef
from pydantic import Field

from manabot.eval.agents import resident_policies
from manabot.eval.pairing import PairingSpec
from manabot.eval.search_benchmark import (
    BUILT_IN_CHOOSERS,
    CONFIRM,
    RAW,
    SCREEN,
    BudgetTiming,
    DealResult,
    DecisionContext,
    SearchArm,
    SearchChoice,
    SearchDeal,
    SearchDeployment,
    Timing,
    calibrate_budget,
    play_search_match,
    raw_choice,
    score_interval,
    search_environment,
    search_eval_jobs,
    search_results,
)
from manabot.infra.identity import StrictModel
from manabot.sim.matchup import DeckMatchup
import managym

EXPERIMENT = "search_ladder"
STAGE_FILE = "MANABOT_SEARCH_STAGE"
W64_DEPLOYMENT = SearchDeployment(
    "w64",
    CheckpointRef(
        experiment="tla_trophies_floor",
        job="tau-x2",
        seed=40902,
        name="out/policies/00001000-raw.safetensors",
        at={"updates": 1000},
        artifact=ArtifactRef(
            uri="r2://manabot/jobs/tla_trophies_floor/tau-x2@40902/out/policies/00001000-raw.safetensors",
            sha256="e99899b91d7a20a86ff69645dc094eb475894afb491b9eee5d08f84506a20bbd",
            size_bytes=5671666,
        ),
    ),
    "float32",
    "cuda",
)
W384_DEPLOYMENT = SearchDeployment(
    "w384l8",
    CheckpointRef(
        experiment="tla_fdn_champion",
        job="w384l8",
        seed=65501,
        name="out/policies/00000800-raw.safetensors",
        at={"updates": 800},
        artifact=ArtifactRef(
            uri="r2://manabot/jobs/tla_fdn_champion/w384l8@65501/out/policies/00000800-raw.safetensors",
            sha256="07581df36235ce7ce25735521ae7c09be7d709f84ec38f9413eb55bbaf1b929b",
            size_bytes=106746778,
        ),
    ),
    "bf16",
    "cuda",
)
DEPLOYMENTS = {
    deployment.name: deployment for deployment in (W64_DEPLOYMENT, W384_DEPLOYMENT)
}
FLAT = SearchArm(algorithm="flat_mirror", budget=32)
TREE = SearchArm(algorithm="mirror_tree", budget=128)


class Comparison(StrictModel):
    name: str = Field(pattern=r"^[a-z0-9-]+$")
    candidate: SearchArm
    opponent: SearchArm | None = RAW  # Null seats the versioned trophy heuristic.
    target_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class Stage(StrictModel):
    deployment: Literal["w64", "w384l8"] = "w64"
    panel: Literal["screen", "confirm"] = "screen"
    pass_id: str = Field(default="initial", pattern=r"^[a-z0-9-]+$")
    workers: int = Field(default=1, gt=0)
    deals: int | None = Field(default=None, gt=0)
    comparisons: tuple[Comparison, ...] = Field(min_length=1)
    max_hours_per_job: float = Field(default=1, gt=0, allow_inf_nan=False)
    max_usd_per_job: Decimal | None = Field(default=None, gt=0)


INITIAL = Stage(
    comparisons=(
        Comparison(name="raw", candidate=RAW),
        Comparison(name="flat", candidate=FLAT),
        Comparison(name="tree", candidate=TREE),
    )
)


def read_stage(path: Path | None) -> Stage:
    return INITIAL if path is None else Stage.model_validate_json(path.read_bytes())


def play(match: Match[SearchDeal]) -> Result:
    return play_search_match(match)


def jobs_for(stage: Stage) -> list[EvalJob]:
    from experiments.search_ladder import play as canonical_play

    deployment = replace(DEPLOYMENTS[stage.deployment], workers=stage.workers)
    panel = SCREEN if stage.panel == "screen" else CONFIRM
    if stage.deals is not None and stage.deals > len(panel):
        raise ValueError(f"{stage.panel} has {len(panel)} deals")
    if (
        stage.panel == "screen"
        and stage.deals is not None
        and stage.deals != len(panel)
    ):
        raise ValueError("calibration needs the complete screen panel")
    if len({comparison.name for comparison in stage.comparisons}) != len(
        stage.comparisons
    ):
        raise ValueError("comparison names must be distinct in a stage")
    if (
        stage.max_usd_per_job is not None
        and stage.max_usd_per_job * len(stage.comparisons) > 20
    ):
        raise ValueError("stage exceeds the USD 20 study cap")
    environment = search_environment(extra_sources=(Path(__file__),))
    return [
        job
        for comparison in stage.comparisons
        for job in search_eval_jobs(
            deployment=deployment,
            environment=environment,
            play=canonical_play,
            arms=(comparison.candidate,),
            panel=stage.panel,
            opponent=comparison.opponent,
            pass_id=f"{stage.pass_id}-{comparison.name}",
            positions=panel[: stage.deals],
            max_hours=stage.max_hours_per_job,
            max_usd=stage.max_usd_per_job,
        )
    ]


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    path = os.environ.get(STAGE_FILE)
    return jobs_for(read_stage(Path(path) if path else None))


def render_results(stage: Stage, results: Sequence[Sequence[DealResult]]) -> str:
    precision = DEPLOYMENTS[stage.deployment].precision
    panel = SCREEN if stage.panel == "screen" else CONFIRM
    preliminary = (
        " (preliminary)"
        if stage.panel == "confirm"
        and stage.deals is not None
        and stage.deals < len(panel)
        else ""
    )
    lines = [
        f"## {stage.deployment} ({precision}) · {stage.panel}{preliminary}",
        "",
        "| Comparison | Target (s) | Budget | Mean (s) | Median (s) | p95 (s) | Target met | Deals | Score (95% CI) | Incumbent mean / p95 (s) | Time ratio |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | --- | ---: |",
    ]
    missing = []
    for comparison, deals in zip(stage.comparisons, results, strict=True):
        complete = [deal for deal in deals if deal.score is not None]
        target = comparison.target_seconds
        rival = (
            comparison.opponent.algorithm if comparison.opponent else "trophy heuristic"
        )
        first = f"{comparison.candidate.algorithm} vs {rival} ({comparison.name})"
        cells = [
            first,
            "—" if target is None else f"{target:.2f}",
            str(comparison.candidate.budget or "—"),
        ]
        interval = score_interval(complete)
        if interval is None:
            cells.extend(["—"] * 4 + [f"0/{len(deals)}", "—", "—", "—"])
        else:
            timing = Timing.measure(
                [time for deal in complete for time in deal.times[0]]
            )
            other = Timing.measure(
                [time for deal in complete for time in deal.times[1]]
            )
            compliance = (
                "—" if target is None else "yes" if timing.meets(target) else "missed"
            )
            duel = (
                comparison.opponent is not None
                and comparison.opponent.algorithm != "raw"
            )
            opponent_timing = "—"
            ratio = "—"
            if duel:
                opponent_timing = f"{other.mean:.4f} / {other.p95:.4f}"
                if target is not None:
                    opponent_timing += " (met)" if other.meets(target) else " (missed)"
                ratio = f"{timing.mean / other.mean:.2f}×"
            cells.extend(
                [
                    f"{timing.mean:.4f}",
                    f"{timing.median:.4f}",
                    f"{timing.p95:.4f}",
                    compliance,
                    f"{len(complete)}/{len(deals)}",
                    f"{interval.mean:.1%} [{interval.lower:.1%}, {interval.upper:.1%}]",
                    opponent_timing,
                    ratio,
                ]
            )
        lines.append("| " + " | ".join(cells) + " |")
        for deal in deals:
            if deal.missing:
                missing.append(f"- {comparison.name}, deal {deal.seed}: {deal.missing}")
    runs = sorted({deal.run for deals in results for deal in deals if deal.run})
    if runs:
        lines.extend(["", "Deliveries: " + ", ".join(f"`{run}`" for run in runs)])
    if missing:
        lines.extend(["", "### Missing deals", "", *missing])
    return "\n".join(lines)


def summarize(stage: Stage, source: str | Path) -> str:
    from etude.eval.query import statsdb

    jobs = jobs_for(stage)
    with statsdb(EXPERIMENT, source) as db:
        return render_results(stage, [search_results(db, job) for job in jobs])


def calibrate(
    stages: Sequence[Stage], source: str | Path, comparison: str, target: float
) -> str:
    from etude.eval.query import statsdb

    if not isfinite(target) or target <= 0:
        raise ValueError("calibration target must be a positive number of seconds")
    start = stages[0]
    history = []
    raw_seconds = None
    original = None
    with statsdb(EXPERIMENT, source) as db:
        for stage in stages:
            if (
                stage.panel != "screen"
                or stage.deployment != start.deployment
                or stage.workers != start.workers
            ):
                raise ValueError(
                    "calibration requires one deployment and the same screen execution settings"
                )
            for arm, job in zip(stage.comparisons, jobs_for(stage), strict=True):
                if arm.name != comparison and (arm.candidate, arm.opponent) != (
                    RAW,
                    RAW,
                ):
                    continue
                rows = search_results(db, job)
                if any(row.score is None for row in rows):
                    raise ValueError(
                        f"{job.name} needs all {len(SCREEN)} replayed screen deals"
                    )
                timing = Timing.measure([time for row in rows for time in row.times[0]])
                if (arm.candidate, arm.opponent) == (RAW, RAW):
                    if raw_seconds is None:
                        raw_seconds = timing.mean
                    continue
                settings = (arm.candidate.algorithm, arm.candidate.params, arm.opponent)
                if original is None:
                    original = settings
                if settings != original or arm.candidate.budget is None:
                    raise ValueError(
                        "calibration history must vary only the candidate's integer budget"
                    )
                history.append(BudgetTiming(arm.candidate.budget, timing))
    if raw_seconds is None or not history:
        raise ValueError(
            "calibration needs a raw vs raw screen and a measured search budget"
        )
    measured = calibrate_budget(history, raw_seconds=raw_seconds, target=target)
    return json.dumps(
        {
            "target_seconds": target,
            "raw_seconds": raw_seconds,
            "closest_budget": measured.closest.budget,
            "closest_mean_seconds": measured.closest.timing.mean,
            "next_budget": measured.next_budget,
            "reason": measured.reason,
        },
        indent=2,
    )


def fixture_choice(ctx: DecisionContext, arm: SearchArm) -> SearchChoice:
    return replace(raw_choice(ctx, arm), reason="registered-smoke")


def smoke_pairing(deal: SearchDeal) -> PairingSpec:
    # Bounded games of land plays and deck exhaustion exercise native
    # offers, hidden hands, search, and terminal replay without the corpus.
    matchup = DeckMatchup(
        population_sha256="0" * 64,
        entries=("mountains", "forests"),
        lists=(managym.Deck({"Mountain": 40}), managym.Deck({"Forest": 40})),
        decklists="open",
    )
    return PairingSpec(matchup, deal.seed, "cross", 120, "search-smoke")


def smoke_checkpoint(path: Path) -> CheckpointRef:
    import torch

    from experiments.eval_throughput import checkpoint_ref
    from manabot.backends.torch.checkpoint import save_checkpoint
    from manabot.backends.torch.policy import ActorCritic
    from manabot.env.observation import ObservationSpace
    from manabot.infra.config import ModelConfig

    space = ObservationSpace()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(738)
        policy = ActorCritic(
            space,
            ModelConfig(
                hidden_dim=8,
                num_attention_heads=2,
                value_kind="categorical_wdl",
                world=managym.WORLD_SETUP,
            ),
        )
    save_checkpoint(policy, space, path, player_configs=None)
    return checkpoint_ref(path, EXPERIMENT)


def smoke(deals: int) -> str:
    import torch

    if not 1 <= deals <= len(SCREEN):
        raise ValueError(f"smoke needs 1–{len(SCREEN)} deals")
    choosers = {**BUILT_IN_CHOOSERS, "fixture": fixture_choice}
    arms = (
        RAW,
        SearchArm(algorithm="flat_mirror", budget=2, params={"depth": 1}),
        SearchArm(algorithm="mirror_tree", budget=2, params={"depth": 1, "worlds": 1}),
        SearchArm(algorithm="fixture", budget=1),
    )
    lines = [
        "arm           legs verified  mean_s  p95_s  skip%  depth  commands  next_budget(0.5s)"
    ]
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with TemporaryDirectory(prefix="search-smoke-") as directory:
            checkpoint = smoke_checkpoint(Path(directory) / "smoke.safetensors")
            deployment = SearchDeployment("smoke", checkpoint, "float32", "cpu")
            jobs = search_eval_jobs(
                deployment=deployment,
                environment=search_environment(extra_sources=(Path(__file__),)),
                play=play,
                arms=arms,
                panel="screen",
                positions=SCREEN[:deals],
                pass_id="smoke",
            )
            raw_seconds = 0.0
            for arm, job in zip(arms, jobs, strict=True):
                rows = []
                verified = 0
                for seating in job.tournament.seatings:
                    (match,) = seating.matches()
                    result = play_search_match(
                        match,
                        choosers=choosers,
                        policies=resident_policies("cpu"),
                        pairing=smoke_pairing,
                    )
                    verified += len(result.blobs)
                    rows.extend(
                        row
                        for row in result.tables["search_decisions"]
                        if row["seat"] == 0
                    )
                timing = Timing.measure([float(row["seconds"]) for row in rows])
                if arm.budget is None:
                    raw_seconds = timing.mean
                    proposal = "—"
                else:
                    calibration = calibrate_budget(
                        [BudgetTiming(arm.budget, timing)],
                        raw_seconds=raw_seconds,
                        target=0.5,
                    )
                    proposal = (
                        str(calibration.next_budget or calibration.closest.budget)
                        + f" ({calibration.reason})"
                    )
                skips = sum(str(row["reason"]).endswith("skip") for row in rows) / len(
                    rows
                )
                depth = sum(int(row["depth"]) for row in rows) / len(rows)
                commands = sum(int(row["commands"]) for row in rows) / len(rows)
                lines.append(
                    f"{arm.algorithm:<13} {verified:>4} {verified:>8} {timing.mean:>7.4f} {timing.p95:>7.4f} {skips:>6.1%} {depth:>6.1f} {commands:>9.1f}  {proposal}"
                )
    finally:
        torch.set_num_threads(threads)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    local = commands.add_parser("smoke")
    local.add_argument("--deals", type=int, default=1)
    report = commands.add_parser("summarize")
    report.add_argument(
        "--input", required=True, help="Etude runs directory or bucket URI"
    )
    report.add_argument("--stage", type=Path)
    calibration = commands.add_parser("calibrate")
    calibration.add_argument(
        "--input", required=True, help="Etude runs directory or bucket URI"
    )
    calibration.add_argument("--stage", action="append", metavar="FILE")
    calibration.add_argument("--comparison", required=True)
    calibration.add_argument("--target", type=float, required=True)
    args = parser.parse_args()
    if args.command == "smoke":
        print(smoke(args.deals))
    elif args.command == "calibrate":
        print(
            calibrate(
                [
                    read_stage(None if path == "initial" else Path(path))
                    for path in (args.stage or ["initial"])
                ],
                args.input,
                args.comparison,
                args.target,
            )
        )
    else:
        stage_path = os.environ.get(STAGE_FILE)
        print(
            summarize(
                read_stage(args.stage or (Path(stage_path) if stage_path else None)),
                args.input,
            )
        )


if __name__ == "__main__":
    main()
