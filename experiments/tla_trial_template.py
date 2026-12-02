"""Copy this trial to compare a candidate with the frozen controls.

The two-epoch candidate uses the standing recipe. Its retained controls
differ in architecture and stabilizers. Include a matched baseline job
to measure an isolated change.
"""

from typing import TYPE_CHECKING

from etude.jobs import EvalJob, ExperimentState, TrainingJob
from etude.report import Report
from pydantic import Field

from manabot.eval.tla_control import control_evaluations, control_report
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import MEDIUM, RECIPE_VERSION

if TYPE_CHECKING:
    from manabot.training.loops.self_play import SelfPlay

NAME = "epochs-2"
VERSION = RECIPE_VERSION  # Freeze this as a literal when copying.
PRESET = MEDIUM


class Config(tla_trophy.Config):
    epochs: int = Field(default=2, ge=1)


def settings(config: Config) -> "SelfPlay":
    base = tla_trophy.settings(config)
    return base.model_copy(
        update={"learning": base.learning.model_copy(update={"epochs": config.epochs})}
    )


def train(config: Config) -> None:
    tla_trophy.train_settings(settings(config), config)


def training_jobs(revision: str | None = None) -> list[TrainingJob[Config]]:
    return [
        tla_trophy.training_job(
            NAME,
            preset=PRESET,
            train=train,
            config=tla_trophy.preset_config(PRESET, Config),
            smoke=tla_trophy.smoke_config(Config),
            revision=revision,
        )
    ]


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    return control_evaluations(state, name=NAME, preset=PRESET, version=VERSION)


def report() -> Report:
    return control_report(NAME, PRESET, version=VERSION)
