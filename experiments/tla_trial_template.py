"""Canonical template to copy for new standing TLA trophy (`tla-v3`, `w384l8`) trials.

    uv run etude launch experiments/tla_trial_template.py --revision COMMIT --rent l40s
    uv run etude report experiments/tla_trial_template.py --source r2://manabot/jobs --open

Default GPU rental: packed RunPod L40S (4-6 slots, best games/$) or RunPod RTX
PRO 6000 Blackwell / G4 (6-8 slots, best games/hr); avoid L4 unless reproducing
an earlier Colab L4 control (`experiments/reports/gpu_packing_bench.md`).

Copy this file to `experiments/<name>.py`, subclass `tla_trophy.Config` for your
override, adjust `settings(config)`, and declare matched baseline/candidate jobs
in `training_jobs()`. Keep the comparison version literal in each copy so later
recipe changes leave its opponents fixed. Pass the candidate from
`training_jobs()` to scheduling and endpoint readout so both use the declared
seed roster, including verification seeds.
"""

from typing import TYPE_CHECKING

from etude.jobs import EvalJob, ExperimentState, TrainingJob
from etude.report import Report
from pydantic import Field

from manabot.eval.tla_control import control_evaluations, control_report
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import MEDIUM

if TYPE_CHECKING:
    from manabot.training.loops.self_play import SelfPlay

NAME = "epochs-2"
COMPARISON = "tla-v2"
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
    (training,) = training_jobs()
    return control_evaluations(
        state, training=training, preset=PRESET, version=COMPARISON
    )


def report() -> Report:
    return control_report(
        NAME,
        PRESET,
        version=COMPARISON,
        # Populate once results land (see docs/experiments.md#writing-a-report):
        # title="...",
        # summary="...",
        # tier="experiment",
        # verdict="promoted",
        # tags=("tla", "training"),
        # revisit=("...",),
        # lead=Curve(..., caption="..."),
        # body=markdown_file("reports/<name>.md"),
    )
