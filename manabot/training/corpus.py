"""Etude tables describing the games behind a learner.

A fact that holds for every game of a run (model input, behavior, parent
checkpoint) is one `RUN_TABLE` row at update zero. A condition that can differ
between two games of one run is counted per update in `GAME_SETTINGS_TABLE`,
beside that update's outcomes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

from etude.train.tracking import TrainingRun

from manabot.env.observation import ObservationSpace
from manabot.model.writer_catalog import writer_catalog
from manabot.policy.game_input import decision_input
from manabot.training.decks import deck_cards
from manabot.training.update_metrics import (
    DECK_TABLE,
    GAME_SETTINGS_TABLE,
    OUTCOME_TABLE,
    RUN_TABLE,
)

if TYPE_CHECKING:
    from manabot.training.rollout.collection import Collector


class ParentCheckpoint(TypedDict):
    run: str | None
    update: int | None
    sha256: str


def log_corpus_setup(
    run: TrainingRun,
    collector: Collector,
    *,
    behavior: str,
    curriculum: str,
    parent: ParentCheckpoint | None = None,
    teacher: ParentCheckpoint | None = None,
    **clocks: float,
) -> None:
    players = collector.uniform_roster or collector.match.to_rust()
    run.log_table(
        DECK_TABLE, deck_cards((p.deck for p in players), writer_catalog()), **clocks
    )
    space = collector.observation_space
    settings = decision_input(space).settings
    row: dict[str, object] = {
        "max_actions": settings.max_actions,
        "action_overflow": settings.action_overflow,
        "behavior": behavior,
        "opponent_mode": collector.opponent_mode,
        "learning_seats": collector.learning_seats,
        "matchup_curriculum": curriculum,
        "parent_run": parent["run"] if parent else None,
        "parent_update": parent["update"] if parent else None,
        "parent_sha256": parent["sha256"] if parent else None,
    }
    if isinstance(space, ObservationSpace):
        row["policy_input_version"] = space.config.policy_input_version
    else:
        row["policy_input"] = "scene"
    if teacher is not None:
        row.update(
            teacher_run=teacher["run"],
            teacher_update=teacher["update"],
            teacher_sha256=teacher["sha256"],
        )
    run.log_table(RUN_TABLE, [row], **clocks)


def log_corpus_outcomes(
    run: TrainingRun, collector: Collector, **clocks: float
) -> None:
    """Log outcomes and settings for the fresh games completed in this update."""
    if collector.opponent_mode in ("self", "learning"):
        games = collector.stats.self_play.drain()
        run.log_table(OUTCOME_TABLE, games.outcomes, **clocks)
        run.log_table(GAME_SETTINGS_TABLE, games.settings, **clocks)
