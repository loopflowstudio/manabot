"""Weighted training deals cross the native and recording boundaries."""

from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

import managym
from managym.recording import RecordedVectorEnv, read_records


def _decks() -> list[managym.PlayerConfig]:
    return [
        managym.PlayerConfig(name, {land: 40}, world=managym.WORLD_SETUP)
        for name, land in (("a0", "Plains"), ("a1", "Mountain"), ("b0", "Island"))
    ]


def _layout(env: managym.VectorEnv | RecordedVectorEnv, slots: int) -> None:
    env.set_observation_layout(
        {
            "rewards": np.zeros(slots, dtype=np.float64),
            "terminated": np.zeros(slots, dtype=np.uint8),
            "truncated": np.zeros(slots, dtype=np.uint8),
        },
        layout=managym.ObservationLayout(),
    )


def _names(env: managym.VectorEnv | RecordedVectorEnv) -> list[list[str]]:
    return [[p.name for p in seats] for seats in env.current_player_configs()]


def test_live_update_changes_only_the_next_native_root_and_its_receipt(
    tmp_path: Path,
) -> None:
    decks = _decks()
    path = tmp_path / "games.jsonl"
    with closing(RecordedVectorEnv(num_envs=2, seed=42, games_path=path)) as env:
        _layout(env, 2)
        env.set_training_decks(
            decks,
            "population",
            "uniform-independent-v1",
            (2, 1),
            group_weights=[4.0, 0.0],
            same_group_prob=1.0,
        )
        env.reset_all_into_buffers(managym.GameSetup(decks[:2], decklists="closed"))
        assert all(name.startswith("a") for pair in _names(env) for name in pair)
        generations = env.current_game_generations()
        next_seeds = env.next_fresh_seeds()
        digests = env.state_digests()
        env.set_group_weights([0.0, 3.0])
        assert env.state_digests() == digests
        assert env.current_game_generations() == generations
        assert env.next_fresh_seeds() == next_seeds

        [loaded] = env.load_slots_into_buffers([managym.SlotLoad.fresh(0)])
        assert loaded.seed == next_seeds[0]
        assert _names(env)[0] == ["b0", "b0"]
        assert env.state_digests()[1] == digests[1]
        assert env.current_game_generations()[1] == generations[1]
        assert env.next_fresh_seeds()[1] == next_seeds[1]
    records = list(read_records(path))
    assert len(records) == 3
    for record, weights in zip(
        records, ([1.0, 0.0], [0.0, 1.0], [1.0, 0.0]), strict=True
    ):
        assert record.identities["deck_source"] == {
            "digest": "population",
            "sampling_policy": "group-weighted-v1",
            "group_sizes": [2, 1],
            "deck_ids": ["a0", "a1", "b0"],
            "group_weights": weights,
            "same_group_prob": 1.0,
        }


def test_unweighted_identity_stays_stable_until_live_weights_are_set() -> None:
    with closing(RecordedVectorEnv(num_envs=1)) as env:
        env.set_training_decks(_decks(), "population", "uniform-independent-v1", (2, 1))
        original = {
            "digest": "population",
            "sampling_policy": "uniform-independent-v1",
            "group_sizes": [2, 1],
            "deck_ids": ["a0", "a1", "b0"],
        }
        assert env.identities["deck_source"] == original
        with pytest.raises(managym.AgentError):
            env.set_group_weights([float("nan"), 1.0])
        assert env.identities["deck_source"] == original
        env.set_group_weights([1e308, 1e308])
        assert env.identities["deck_source"] == {
            **original,
            "sampling_policy": "group-weighted-v1",
            "group_weights": [0.5, 0.5],
            "same_group_prob": 0.0,
        }


@pytest.mark.parametrize(
    "weights", [[], [1.0], [-1.0, 1.0], [float("inf"), 1.0], [0.0, 0.0]]
)
def test_invalid_live_weights_do_not_replace_previous_distribution(
    weights: list[float],
) -> None:
    decks = _decks()
    env = managym.VectorEnv(1, seed=42)
    _layout(env, 1)
    with pytest.raises(managym.AgentError):
        env.set_group_weights([1.0])
    env.set_training_decks(decks, False, group_sizes=[2, 1], group_weights=[0, 1])
    env.reset_all_into_buffers(managym.GameSetup(decks[:2]))
    with pytest.raises(managym.AgentError):
        env.set_group_weights(weights)
    env.load_slots_into_buffers([managym.SlotLoad.fresh(0)])
    assert _names(env) == [["b0", "b0"]]


@pytest.mark.parametrize(
    ("sizes", "weights", "prob"),
    [
        ([], [1.0], 0.0),
        ([], None, 1.0),
        ([2, 1], [1.0], 0.0),
        ([2, 1], [1.0, float("nan")], 0.0),
        ([2, 1], None, float("nan")),
        ([2, 1], None, -0.1),
        ([2, 1], None, 1.1),
    ],
)
def test_bad_weighted_roster_is_rejected_before_replacement(
    sizes: list[int], weights: list[float] | None, prob: float
) -> None:
    decks = _decks()
    env = managym.VectorEnv(1)
    _layout(env, 1)
    env.set_training_decks(decks, False, group_sizes=[2, 1], group_weights=[0, 1])
    with pytest.raises(managym.AgentError):
        env.set_training_decks(
            decks[::-1],
            False,
            group_sizes=sizes,
            group_weights=weights,
            same_group_prob=prob,
        )
    env.reset_all_into_buffers(managym.GameSetup(decks[:2]))
    assert _names(env) == [["b0", "b0"]]
