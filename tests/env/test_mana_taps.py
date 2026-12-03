"""Priority mana offers survive setup, encoding and replay."""

from pathlib import Path

import numpy as np
import pytest

from manabot.env.match import Match
from manabot.env.observation import ObservationSpace
from manabot.infra.config import MatchConfig, ObservationConfig
from manabot.infra.identity import canonical_sha256
from manabot.verify.text_observation import keep_opening_hands, keep_opening_index
import managym
from managym.recording import GameRecord, ScalarCapture
from managym.replay import walk
from tests.fixtures.observation_rows import observation_arrays


def forests() -> list[managym.PlayerConfig]:
    return [managym.PlayerConfig(seat, {"Forest": 12}) for seat in ("a", "b")]


def test_priority_tap_encodes_and_replays(tmp_path: Path) -> None:
    setup = managym.GameSetup(
        forests(), mana_payment=("auto", "manual"), mana_floats=("all", "off")
    )
    assert managym.GameSetup(setup).mana_payment == ("auto", "manual")
    assert setup[::-1].mana_payment == ("manual", "auto")
    assert managym.GameSetup(setup).mana_floats == ("all", "off")
    assert setup[::-1].mana_floats == ("off", "all")
    vector = managym.VectorEnv(num_envs=1, seed=3)
    vector.reset_all(setup)
    assert vector.current_player_configs()[0].mana_floats == ("all", "off")

    assert vector.current_player_configs()[0].mana_payment == ("auto", "manual")

    env = managym.Env(seed=3)
    capture = ScalarCapture(3, games_path=tmp_path / "games.jsonl")
    obs, _ = capture.reset(env, setup)
    while obs.turn.turn_number == 0:
        obs, *_ = capture.step(env, keep_opening_index(obs))
    play_land = next(
        i
        for i, a in enumerate(obs.action_space.actions)
        if a.action_type == managym.ActionEnum.PRIORITY_PLAY_LAND
    )
    obs, *_ = capture.step(env, play_land)
    taps = [
        i
        for i, a in enumerate(obs.action_space.actions)
        if a.action_type == managym.ActionEnum.TAP_FOR_COST
    ]
    assert len(taps) == 1 and obs.action_space.actions[taps[0]].focus
    space = ObservationSpace(ObservationConfig())
    valid = observation_arrays(space, obs)["actions_valid"]
    assert valid[taps[0]]
    assert int(np.count_nonzero(valid)) == len(obs.action_space.actions)
    after, *_ = capture.step(env, taps[0])
    capture.close()
    (record,) = GameRecord.model_validate_json(
        (tmp_path / "games.jsonl").read_bytes()
    ).games
    replay = managym.Env(seed=record.seed)
    replay.reset(record.setup())
    for action in record.actions:
        assert isinstance(action, int)
        replayed, *_ = replay.step(action)
    assert replayed.toJSON() == after.toJSON()
    assert replay.state_digest() == env.state_digest()


def test_default_and_explicit_off_play_and_record_identically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("managym.recording.time.perf_counter", lambda: 3.0)
    seats = forests()
    games = []
    for setup in (
        managym.GameSetup(seats),
        managym.GameSetup(
            seats, mana_floats=("off", "off"), mana_payment=("manual", "manual")
        ),
    ):
        env = managym.Env(seed=3)
        path = tmp_path / f"game-{len(games)}.jsonl"
        capture = ScalarCapture(3, games_path=path)
        obs, _ = capture.reset(env, setup)
        frames = [obs.toJSON()]
        for _ in range(200):
            obs, _, done, truncated, _ = capture.step(env, 0)
            frames.append(obs.toJSON())
            if done or truncated:
                break
        else:
            pytest.fail("fixture game did not finish")
        capture.close()
        games.append((frames, path.read_bytes(), env.state_digest()))
    assert games[0] == games[1]
    assert b"mana_floats" not in games[0][1]
    assert b"mana_payment" not in games[0][1]


@pytest.mark.parametrize(
    "invalid",
    [
        ("off",),
        ("off", "off", "off"),
        (True, "off"),
        ("off", False),
        ("everywhere", "off"),
        "no",
    ],
)
def test_mana_floats_requires_two_modes(invalid: object) -> None:
    with pytest.raises(ValueError, match="two seat modes"):
        managym.GameSetup(forests(), mana_floats=invalid)  # type: ignore[arg-type]


def test_skip_count_includes_priority_passes_after_playing_a_land() -> None:
    off = managym.Env(seed=3)
    on = managym.Env(seed=3)
    seats = forests()
    for env, taps in ((off, "off"), (on, "all")):
        obs, _ = env.reset(managym.GameSetup(seats, mana_floats=(taps, "off")))
        obs = keep_opening_hands(env, obs)
        before = env.skip_trivial_count()
        land = next(
            i
            for i, action in enumerate(obs.action_space.actions)
            if action.action_type == managym.ActionEnum.PRIORITY_PLAY_LAND
        )
        env.step(land)
        if taps == "all":
            assert env.skip_trivial_count() == before
        else:
            # With only lands, the next surfaced decision is the opponent's land.
            # At least both seats' passes at the current main phase were skipped.
            assert env.skip_trivial_count() >= before + 2


def test_priority_taps_preserve_default_config_identity_and_follow_seats() -> None:
    observation = ObservationConfig(mana_floats="off")
    assert observation.model_dump(mode="json")["mana_floats"] == "off"
    config = MatchConfig(mana_floats=("off", "off"))
    stored = config.model_dump(mode="json")
    assert "mana_floats" not in stored
    assert MatchConfig.model_validate(stored) == config
    assert canonical_sha256(stored) == canonical_sha256(MatchConfig().model_dump())
    match = Match(MatchConfig(mana_floats=("all", "off")))
    assert match.to_rust().mana_floats == ("all", "off")
    assert match.swapped().to_rust().mana_floats == ("off", "all")


def test_capture_counts_a_priority_float_expiring_through_skipped_steps(
    tmp_path: Path,
) -> None:
    env = managym.Env(seed=3)
    path = tmp_path / "game.jsonl"
    capture = ScalarCapture(3, games_path=path)
    obs, _ = capture.reset(
        env, managym.GameSetup(forests(), mana_floats=("all", "off"))
    )
    floated = False
    while not env.is_game_over():
        actions = [a.action_type for a in obs.action_space.actions]
        choice = 0
        if not floated and managym.ActionEnum.TAP_FOR_COST in actions:
            choice = actions.index(managym.ActionEnum.TAP_FOR_COST)
            floated = True
        elif managym.ActionEnum.PRIORITY_PLAY_LAND in actions:
            choice = actions.index(managym.ActionEnum.PRIORITY_PLAY_LAND)
        obs, *_ = capture.step(env, choice)
    capture.close()
    assert floated and env.skip_trivial_count() > 0
    replay = walk(GameRecord.model_validate_json(path.read_bytes()), capture_cards=True)
    for _ in replay:
        pass
    exposure = replay.cards().capture.exposure
    assert exposure is not None and exposure.mana is not None
    on, off = exposure.mana
    # The floated Forest's {G} is never spent; it empties with the pool.
    assert (
        on.priority_produced
        == on.regular_expired
        == on.priority_expired_min
        == on.priority_expired_max
        == 1
    )
    assert off.priority_produced == off.regular_expired == 0


@pytest.mark.parametrize(
    ("land", "has_spend"), [("Prismatic Vista", False), ("Sunbaked Canyon", True)]
)
def test_usable_floats_follow_paid_activations(land: str, has_spend: bool) -> None:
    # Vista pays life and sacrifices itself. Canyon can also spend {1} to draw.
    seat = managym.PlayerConfig("a", {"Forest": 16, land: 4})
    env = managym.Env(seed=385)
    raw, _ = env.reset(
        managym.GameSetup([seat, forests()[1]], mana_floats=("usable", "off"))
    )
    keep_opening_hands(env, raw)
    env.scenario_clear_hand(0)
    env.scenario_force_battlefield(0, land)
    env.scenario_force_battlefield(0, "Forest")
    actions = env.scenario_refresh().action_space.actions
    assert any(
        a.action_type == managym.ActionEnum.PRIORITY_ACTIVATE_ABILITY for a in actions
    )
    assert sum(
        a.action_type == managym.ActionEnum.TAP_FOR_COST for a in actions
    ) == int(has_spend)
