import pytest

from manabot.infra.confidence import wilson_interval


@pytest.mark.parametrize(
    "wins,total,bounds",
    [
        (30, 100, (0.21894753866228117, 0.3958503843281196)),
        (2.5, 5, (0.1704201558225681, 0.8295798441774319)),
        (0, 0, (0.0, 1.0)),
    ],
)
def test_wilson_interval_matches_score_bounds(wins, total, bounds):
    assert wilson_interval(wins, total) == pytest.approx(bounds)
