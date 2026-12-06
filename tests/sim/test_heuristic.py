"""Python integration for the native selector tested in heuristic/tests.rs."""

from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
from typing import cast

import pytest

from manabot import managym
from manabot.env.failures import RecordedVectorEnv
from manabot.env.match import Match
from manabot.env.observation import ObservationSpace, step_buffers
from manabot.eval.admission import register_anchor
from manabot.infra.config import MatchConfig
from manabot.infra.identity import file_sha256
from manabot.sim import anchors
from manabot.sim.heuristic import (
    HEURISTIC_VERSION,
    HeuristicPlayer,
    heuristic_source_paths,
)
from manabot.sim.players import build_code_player
from manabot.sim.registration import PlayerRegistration

ANCHORS = Path(__file__).parents[1] / "fixtures/int-6-skill-arena-v1.json"


def random_anchor() -> PlayerRegistration:
    """The frozen INT-6 arena's random anchor registration."""
    raw = json.loads(ANCHORS.read_text())
    return PlayerRegistration.model_validate(raw["anchors"][0])


def _players() -> list[managym.PlayerConfig]:
    return [
        managym.PlayerConfig(
            "red", {"Mountain": 20, "Gray Ogre": 12, "Lightning Bolt": 8}
        ),
        managym.PlayerConfig("green", {"Forest": 20, "Llanowar Elves": 20}),
    ]


@pytest.mark.parametrize("seed", [213, 2**64 - 1])
def test_native_batch_matches_scalar_choices_rewards_and_reset(seed: int) -> None:
    configs = _players()
    batch = managym.VectorEnv(
        num_envs=1, seed=seed, player_policies=("agent", "heuristic")
    )
    scalar = managym.Env(seed=seed)
    selector = managym.Heuristic()
    raw, _ = scalar.reset(configs)
    ((batched, _),) = batch.reset_all(configs)
    episodes = 0
    for _ in range(96):
        while raw.agent.player_index == 1:
            raw, _, done, _, _ = scalar.step(selector.select_action(raw))
            assert not done  # This fixed fixture reaches a learner choice at reset.
        assert batched.toJSON() == raw.toJSON()
        raw, expected_reward, done, truncated, _ = scalar.step(0)
        while not (done or truncated) and raw.agent.player_index == 1:
            raw, opponent_reward, done, truncated, _ = scalar.step(
                selector.select_action(raw)
            )
            if done or truncated:
                expected_reward = -opponent_reward
        ((batched, reward, batch_done, batch_truncated, _),) = batch.step([0])
        assert (reward, batch_done, batch_truncated) == (
            expected_reward,
            done,
            truncated,
        )
        if done or truncated:
            episodes += 1
            scalar = managym.Env(seed=min(seed + episodes, 2**64 - 1))
            raw, _ = scalar.reset(configs)
            selector.reset()
            # A finished slot stays parked until the caller deals the next game.
            ((batched, _),) = batch.reset_all(configs)
    assert episodes > 0


@pytest.mark.parametrize("capacity", [0, -1, True, 1.5])
def test_adapter_rejects_invalid_capacity(capacity: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        HeuristicPlayer(max_actions=cast(int, capacity))


def test_heuristic_registration_versions_native_sources() -> None:
    candidate = random_anchor()
    scripted = register_anchor(candidate, "scripted_greedy", player_id="scripted")
    native = register_anchor(candidate, "heuristic", player_id="native")
    assert scripted.source_sha256 == file_sha256(Path(anchors.__file__))
    assert native.player_spec == {"kind": "heuristic", "version": "native-v4"}
    assert native.compute_class_id == "heuristic-cpu-v4"
    assert native.source_sha256 != scripted.source_sha256
    sources = heuristic_source_paths()
    rules = Path(managym.__file__).resolve().parent / "src/agent/heuristic"
    assert {p for p in sources if p.parent == rules} == {
        p for p in rules.glob("*.rs") if p.name != "tests.rs"
    }
    assert all(path.exists() for path in sources)
    assert {"continuation.rs", "effect_execution.rs"}.isdisjoint(
        path.name for path in sources
    )
    assert isinstance(build_code_player(native.player_spec, seed=42), HeuristicPlayer)


@pytest.mark.parametrize("version", [{}, {"version": "native-v3"}])
def test_registered_heuristic_rejects_other_versions(version: dict[str, str]) -> None:
    native = register_anchor(
        random_anchor(), "heuristic", player_id="native"
    ).model_copy(update={"player_spec": {"kind": "heuristic", **version}})
    with pytest.raises(ValueError, match="Use a new tournament"):
        build_code_player(native.player_spec, seed=42)


@pytest.mark.parametrize("capacity", [None, True, 0, -1, "64"])
def test_registered_heuristic_rejects_invalid_capacity(capacity: object) -> None:
    registration = register_anchor(
        random_anchor(), "heuristic", player_id="bounded"
    ).model_copy(
        update={
            "player_spec": {
                "kind": "heuristic",
                "version": HEURISTIC_VERSION,
                "max_actions": capacity,
                "action_overflow": "first-legal",
            }
        }
    )
    with pytest.raises(ValueError, match="explicit first-legal support"):
        build_code_player(registration.player_spec, seed=213)


def test_recorded_vector_accepts_native_heuristic() -> None:
    deck = {"Forest": 20, "Llanowar Elves": 20}
    match = Match(MatchConfig(hero_deck=deck, villain_deck=deck))
    with closing(
        RecordedVectorEnv(num_envs=2, player_policies=("agent", "heuristic"))
    ) as env:
        env.set_observation_layout(step_buffers(2), layout=ObservationSpace().layout)
        env.reset_all_into_buffers(match.to_rust())
        env.step_into_buffers([0, 0])
        rows = env.observation_rows()
        assert len(rows) == 2 and all(batch.action_counts[i] for batch, i in rows)


def test_closed_decklists_stay_closed_for_native_selector() -> None:
    configs = _players()
    env = managym.Env(seed=42)
    raw, _ = env.reset(managym.GameSetup(configs, decklists="closed"))
    assert raw.decklists_closed is True
    assert raw.opponent.main_counts is None
    assert not any(card.zone == managym.ZoneEnum.HAND for card in raw.opponent_cards)
    before = env.state_digest()
    selector = managym.Heuristic()
    selected = selector.select_action(raw)
    assert env.state_digest() == before
    assert 0 <= selected < len(raw.action_space.actions)
    env.step(selected)
