"""Old/new curriculum cohort losses beside the pooled update metrics."""

from collections.abc import Iterator
from pathlib import Path

from etude.train.read import read
import numpy as np
import pytest
import torch

from manabot.training.deck_schedule import classify_cohort_rows
from manabot.training.learning import Learning
from manabot.training.updates.cohort_telemetry import (
    CohortSums,
    add_cohort_rows,
    cohort_diagnostics,
)
from tests.fixtures.scheduled_self_play import SCHEDULE, self_play_settings
from tests.fixtures.self_play import train


@pytest.fixture(autouse=True)
def one_torch_thread() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_rows_follow_the_stage_that_first_used_their_group() -> None:
    groups = np.array([0, 1, -1])
    # Group 1 is elves, alone in stage 0; ogres (0) arrive at update 3.
    assert classify_cohort_rows(SCHEDULE, 2, groups).tolist() == [1, 1, -1]
    assert classify_cohort_rows(SCHEDULE, 3, groups).tolist() == [1, 0, -1]


def test_chunked_sums_are_weighted_means_without_empty_cells() -> None:
    cohorts = np.array([0, 0, 1, -1])
    normalized = np.array([[1.0, 1.0], [3.0, 1.0], [0.0, 2.0], [1.0, 1.0]])
    values = torch.tensor([1.0, 2.0, 4.0, 100.0])
    actors = torch.tensor([True, True, False, True])
    sums = CohortSums(cohorts, normalized)
    for rows in (np.array([0, 2]), np.array([3, 1])):
        add_cohort_rows(
            sums,
            rows,
            actor_mask=actors[rows],
            policy=values[rows],
            value=values[rows],
            entropy=values[rows],
            collection_kl=values[rows],
        )
    assert cohort_diagnostics(sums) == {
        "old": {
            "rows": 2,
            "actor_rows": 2,
            "entropy": 1.5,
            "collection_kl": 1.5,
            "value_loss": 1.5,
            "policy_loss": 1.75,
        },
        # No actor-selected row, so no policy loss.
        "new": {
            "rows": 1,
            "actor_rows": 0,
            "entropy": 4.0,
            "collection_kl": 4.0,
            "value_loss": 4.0,
        },
    }


@pytest.mark.parametrize("run", ["v11", "scene", "ppo"])
def test_cohorts_reconstruct_the_pooled_losses(tmp_path: Path, run: str) -> None:
    settings = self_play_settings("scene" if run == "scene" else "v11")
    if run == "ppo":
        learning = Learning(horizon=4, epochs=2, minibatches=1)
    else:
        # One minibatch, so the pooled metrics cover every trained row.
        learning = settings.learning.model_copy(update={"minibatch_rows": 4096})
    # Long enough for exact-quota games to end and redeal under the second stage.
    settings = settings.model_copy(update={"learning": learning, "transitions": 32})
    train(tmp_path, settings, updates=16)

    recorded = read(tmp_path / "track", "test", "portable")

    def series(name: str) -> dict[int, float]:
        points = recorded.points(name, "updates")
        return dict(zip(points.x, points.y, strict=True))

    # Elves alone are `new` before update 3 and `old` after it. Ogres join as
    # games end and redeal, so their first rows may come later.
    old, new = series("cohort/old/rows"), series("cohort/new/rows")
    assert min(old) == 3
    assert {1, 2} <= new.keys()
    assert old.keys() & new.keys()
    pooled = ["value_loss", "entropy"]
    # PPO's pooled policy loss and KL differ in reduction rows.
    if run != "ppo":
        pooled += ["policy_loss", "collection_kl"]
    for metric in pooled:
        weight = "actor_rows" if metric == "policy_loss" else "rows"
        for update, expected in series(metric).items():
            cells = [
                (series(f"cohort/{c}/{weight}")[update], c)
                for c in ("old", "new")
                if update in series(f"cohort/{c}/{metric}")
            ]
            total = sum(
                rows * series(f"cohort/{c}/{metric}")[update] for rows, c in cells
            )
            assert total / sum(rows for rows, _ in cells) == pytest.approx(
                expected, abs=1e-5
            ), (metric, update)
