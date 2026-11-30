"""The standing recipe reproduces the two Colab incumbents field for field."""

import pytest

from experiments import tla_learning_utilization, tla_trophies, tla_trophies_colab
from manabot.env.observation import ObservationSpace
from manabot.policy.catalog import fresh_policy_tables
from manabot.pools import Pool, PoolSplit
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import LARGE, MEDIUM
import managym


def fixture_pools(split: PoolSplit) -> tuple[Pool, ...]:
    return (
        Pool(
            id="plains",
            cards={"Avatar Enthusiasts": 2},
            human_build={"Plains": 39, "Avatar Enthusiasts": 1},
            split=split,
        ),
        Pool(
            id="islands",
            cards={"Watery Grasp": 1},
            human_build={"Island": 39, "Watery Grasp": 1},
            split=split,
        ),
    )


def test_standing_settings_match_both_incumbents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tla_trophy, "playable", fixture_pools)
    monkeypatch.setattr(tla_trophies, "playable", fixture_pools)

    medium_config = next(
        job.config
        for job in tla_learning_utilization.training_jobs()
        if job.name == "control"
    )
    default = tla_trophy.Config()
    assert default == tla_trophy.preset_config(MEDIUM)
    medium = tla_trophy.settings(default)
    assert medium == tla_learning_utilization.settings(medium_config)

    large_config = next(
        job.config for job in tla_trophies_colab.training_jobs() if job.name == "w160l8"
    )
    large = tla_trophy.settings(tla_trophy.preset_config(LARGE))
    assert large == tla_trophies_colab.settings(large_config)

    assert medium.model.world == managym.WORLD_SETUP
    assert medium.model.catalog_records()
    assert (
        fresh_policy_tables(ObservationSpace(medium.observation), medium.model).catalog
        is not None
    )


def test_continuation_budget_keeps_the_medium_training_identity() -> None:
    config = tla_trophy.preset_config(MEDIUM)
    smoke = tla_trophy.smoke_config()
    original = tla_trophy.training_job(
        "example", preset=MEDIUM, train=tla_trophy.train, config=config, smoke=smoke
    )
    extended = tla_trophy.training_job(
        "example",
        preset=MEDIUM,
        train=tla_trophy.train,
        config=config,
        smoke=smoke,
        budget=LARGE,
    )
    assert extended.seeds == MEDIUM.seeds
    assert extended.plain() == original.plain().model_copy(
        update={
            "max_hours": LARGE.max_hours,
            "max_usd": LARGE.max_usd,
            "max_attempts": LARGE.max_attempts,
        }
    )


@pytest.mark.parametrize("override", [{"updates": 401}, {"checkpoint_every": 100}])
def test_job_rejects_configs_off_the_preset(override: dict[str, int]) -> None:
    with pytest.raises(
        ValueError, match="medium requires updates=400, checkpoint_every=50"
    ):
        tla_trophy.training_job(
            "example",
            preset=MEDIUM,
            train=tla_trophy.train,
            config=tla_trophy.preset_config(MEDIUM, **override),
            smoke=tla_trophy.smoke_config(),
        )
