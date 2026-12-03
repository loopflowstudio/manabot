"""Sweep prefixes preserve paired worlds and Etude's fixed-deal schedule."""

from dataclasses import replace

import numpy as np
import pytest

from experiments.search_sweep import (
    GPU_CHECKPOINT,
    Budget,
    PositionRecord,
    Recording,
    ataraxos_budget,
    score_prefix,
    seatings,
)
from managym.search import regularized_update


def test_prefix_uses_requested_depth_worlds_and_common_world_differences() -> None:
    record = Recording(
        PositionRecord(
            deal_seed=42,
            commands=5,
            turn=3,
            viewer_state_hash="hash",
            prior=[0.60, 0.39, 0.01],
            world_seconds=0,
            rollout_seconds=0,
            evaluation_seconds=0,
            evaluation_rows=[],
            simulated_commands=0,
        ),
        np.array(
            [
                [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
                [[0.2, 0.4, 1], [0.6, 0.4, 1], [-1, 1, 1]],
            ]
        ),
    )
    budget = Budget(2, 2, 0.02)
    prefix = score_prefix(record, budget)
    expected = regularized_update(
        np.array([0.60 / 0.99, 0.39 / 0.99, 0.0]),
        np.array([0.4, 0.4, np.nan]),
        np.full(3, 1 / 3),
        alpha=budget.alpha,
        beta=budget.beta,
    )
    np.testing.assert_array_equal(prefix.target, expected)
    assert prefix.paired_se == pytest.approx(0.2)
    assert prefix.searched_actions == 2
    assert score_prefix(record, replace(budget, depth=1)).paired_se == 0
    skip = score_prefix(record, replace(budget, prior_floor=0.5))
    np.testing.assert_array_equal(skip.target, [1, 0, 0])
    assert skip.searched_actions == 0 and skip.paired_se is None


@pytest.mark.parametrize(
    ("offers", "worlds", "rollouts"), [(2, 500, 1000), (3, 334, 1002), (4, 250, 1000)]
)
def test_ataraxos_budget_tries_every_offer_in_each_world(
    offers: int, worlds: int, rollouts: int
) -> None:
    budget = ataraxos_budget(offers)
    assert budget == Budget(worlds, 40, 0, alpha=0.002, beta=0.02)
    assert budget.worlds * offers == rollouts


def test_finalists_share_deals_and_checkpoint_with_distinct_match_keys() -> None:
    panels = seatings(GPU_CHECKPOINT, deals=3)
    first, second = panels[:3], panels[3:]
    assert [panel.config for panel in first] == [panel.config for panel in second]
    assert len({panel.matches()[0].key for panel in panels}) == 6
    for panels_for_arm, beta in ((first, 0.02), (second, 1.0)):
        for panel in panels_for_arm:
            assert panel.games == 1  # A vector arena match owns all four legs.
            assert panel.config.precision == "float32"
            search, base = panel.players
            assert search.checkpoint == base.checkpoint == GPU_CHECKPOINT
            config = search.config["local_update"]
            assert config["worlds"] == 16
            assert config["depth"] == 12
            assert config["prior_floor"] == 0.01
            assert config["alpha"] == 0.02
            assert config["beta"] == beta
            assert config["sampling"] == "physical_deal"
            assert set(search.config) == {"local_update"}
            assert not base.config
