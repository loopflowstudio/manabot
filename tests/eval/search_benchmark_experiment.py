"""Importable chooser and declarations exercised by a fresh Etude worker."""

from dataclasses import replace
import os
from pathlib import Path

from etude.eval.records import Match
from etude.eval.result import Result
from etude.jobs import EvalJob, ExperimentState

from experiments.eval_throughput import checkpoint_ref
from experiments.search_ladder import smoke_pairing
from manabot.eval.agents import resident_policies
from manabot.eval.search_benchmark import (
    BUILT_IN_CHOOSERS,
    DecisionContext,
    SearchArm,
    SearchChoice,
    SearchDeal,
    SearchDeployment,
    flat_mirror_choice,
    play_search_match,
    search_environment,
    search_eval_jobs,
)


def choose(ctx: DecisionContext, arm: SearchArm) -> SearchChoice:
    return replace(flat_mirror_choice(ctx, arm), reason="custom")


def play(match: Match[SearchDeal]) -> Result:
    return play_search_match(
        match,
        choosers={**BUILT_IN_CHOOSERS, "custom": choose},
        policies=resident_policies("cpu"),
        pairing=smoke_pairing,
    )


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    from tests.eval.search_benchmark_experiment import play as canonical_play

    checkpoint = checkpoint_ref(
        Path(os.environ["MANABOT_TEST_SEARCH_CHECKPOINT"]), "search-fixture"
    )
    return search_eval_jobs(
        deployment=SearchDeployment("fixture", checkpoint, "float32", "cpu"),
        environment=search_environment(extra_sources=(Path(__file__),)),
        play=canonical_play,
        arms=(SearchArm(algorithm="custom", budget=2, params={"depth": 1}),),
        panel="screen",
        positions=(192, 193),
    )
