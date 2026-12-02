"""Two-seed MEDIUM trial of stabilized w384l8 against the frozen tla-v2 cohort."""

from etude.jobs import EvalJob, ExperimentState, TrainingJob
from etude.report import Report

from manabot.eval.tla_control import control_evaluations, control_report
from manabot.infra.config import validate_training_model
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy import Config
from manabot.recipes.tla_trophy_cohort import MEDIUM
from manabot.training.learning import recommended_training_precision
from manabot.training.loops.self_play import SelfPlay

NAME = "w384l8-qk"
CONTROL = "tla-v2"


def settings(config: Config) -> SelfPlay:
    base = tla_trophy.settings(config)
    model = validate_training_model(
        base.model.model_copy(
            update={
                "hidden_dim": 384,
                "attention_layers": 8,
                "num_attention_heads": 6,
                "attention_feedforward_dim": 1536,
                "attention_qk_norm": True,
                "attention_qk_norm_scale": 1.3,
            }
        )
    )
    learning = base.learning.model_copy(update={"epochs": 1, "logit_z_loss": 1e-4})
    return base.model_copy(
        update={
            "model": model,
            "learning": learning,
            "precision": recommended_training_precision(
                config.device, model, backend=config.backend
            ),
        }
    )


def train(config: Config) -> None:
    tla_trophy.train_settings(settings(config), config)


def training_jobs(revision: str | None = None) -> list[TrainingJob[Config]]:
    return [
        tla_trophy.training_job(
            NAME,
            preset=MEDIUM,
            train=train,
            config=tla_trophy.preset_config(MEDIUM),
            smoke=tla_trophy.smoke_config(),
            revision=revision,
        )
    ]


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    return control_evaluations(state, name=NAME, preset=MEDIUM, version=CONTROL)


def report() -> Report:
    return control_report(NAME, MEDIUM, version=CONTROL)
