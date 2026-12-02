"""Exploratory: update speed of the TLA trophy recipe with and without explicit joins.

Two ten-update arms on one rented L4 each, identical except
`ModelConfig.explicit_joins`. The PERF panel's per-update timings answer how
much the joined v11 architecture (MTG-609) costs a real CUDA training run.
"""

from typing import TYPE_CHECKING

from etude.jobs import TrainingJob
from etude.report import Report
from pydantic import Field

from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import SMALL
from manabot.training.panels import self_play_report

if TYPE_CHECKING:
    from manabot.training.loops.self_play import SelfPlay


class Config(tla_trophy.Config):
    explicit_joins: bool = Field(default=True)


def settings(config: Config) -> "SelfPlay":
    base = tla_trophy.settings(config)
    return base.model_copy(
        update={
            "model": base.model.model_copy(
                update={"explicit_joins": config.explicit_joins}
            )
        }
    )


def train(config: Config) -> None:
    tla_trophy.train_settings(settings(config), config)


def training_jobs(revision: str | None = None) -> list[TrainingJob[Config]]:
    return [
        tla_trophy.training_job(
            name,
            preset=SMALL,
            train=train,
            config=tla_trophy.preset_config(SMALL, Config, explicit_joins=joins),
            smoke=tla_trophy.smoke_config(Config, explicit_joins=joins),
            revision=revision,
        )
        for name, joins in (("joins", True), ("legacy", False))
    ]


def report() -> Report:
    return self_play_report()
