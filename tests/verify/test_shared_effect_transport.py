"""Shared-effect capacity and parity across native observation surfaces."""

from collections import Counter
from collections.abc import Iterator
import json
from pathlib import Path

import numpy as np
import pytest

from manabot.env.observation import (
    ObservationSpace,
    column,
    step_buffers,
)
from manabot.infra.config import ObservationConfig
from manabot.policy.prepare import record_word
from manabot.semantic.text_observation import capture_text_decision
from manabot.verify.text_observation import reset_to_first_main
import managym
from managym.experience_projection import serialize_observation
from managym.recording import GameInputs
from tests.current_capacity import capacity_position
from tests.fixtures.observation_rows import observation_arrays, vector_arrays
from tests.fixtures.representation import (
    _resolve_stack,
    _submit_offer,
    advance_to_next_turn,
    aged_grant_root,
    source_effect_root,
)


def _permanent_rows(
    obs: managym.Observation,
) -> Iterator[tuple[int, int, managym.Permanent]]:
    for side, permanents in enumerate((obs.agent_permanents, obs.opponent_permanents)):
        for slot, permanent in enumerate(permanents):
            yield side, slot, permanent


def _permanent_index(config: ObservationConfig, side: int, slot: int) -> int:
    """Zero-based object index of a v11 permanent row: players, cards, then permanents."""
    return (
        2
        + 2 * config.max_cards_per_player
        + side * config.max_permanents_per_player
        + slot
    )


@pytest.mark.parametrize("fragments", (140, 270))
@pytest.mark.parametrize("closed", (False, True))
def test_controlled_drill_prefix_admits_shared_effects(
    fragments: int, closed: bool
) -> None:
    game = capacity_position("drill140" if fragments == 140 else "drill270")
    payloads = 7 if fragments == 140 else 9
    memberships = fragments // 2
    players = game.setup(closed=closed)
    scalar = managym.Env(seed=game.seed, skip_trivial=True)
    scalar_obs, _ = scalar.reset(players)
    assert scalar_obs.decklists_closed is closed
    space = ObservationSpace()
    vector = managym.VectorEnv(
        num_envs=1,
        seed=game.seed,
        skip_trivial=True,
    )
    vector.set_observation_layout(step_buffers(1), layout=space.layout)
    ((vector_obs, _),) = vector.reset_all(players)
    assert vector_obs.decklists_closed is closed
    vector.reset_seeds_into_buffers([game.seed])
    assert scalar.observation_for_player(0).decklists_closed is closed
    assert vector.current_player_configs()[0].decklists == (
        "closed" if closed else "open"
    )
    for action in game.actions[:-1]:
        scalar.step(action)
        vector.step_into_buffers([action])
    assert (
        vector.semantic_decision_frames_json()[0]
        == scalar.semantic_decision_frame_json()
    )
    acting_observation, *_ = scalar.step(game.actions[-1])
    vector.step_into_buffers([game.actions[-1]])
    published = vector_arrays(space, vector.observation_rows())
    actor = scalar.current_agent_index()
    assert actor is not None
    for viewer in (0, 1):
        obs = (
            acting_observation
            if viewer == actor
            else scalar.observation_for_player(viewer)
        )
        assert obs.decklists_closed is closed
        assert obs.shared_effects is not None
        assert len(obs.shared_effects) == payloads
        assert sum(len(record.members) for record in obs.shared_effects) == memberships
        assert all(len(record.effect.keywords) == 2 for record in obs.shared_effects)
        encoded = observation_arrays(space, obs)
        if closed:
            assert not obs.opponent.main_counts
            assert not encoded["decklists"][1].any()
        if viewer == actor:
            for key in encoded:
                np.testing.assert_array_equal(
                    encoded[key], published[key][0], err_msg=key
                )
        assert np.count_nonzero(encoded["effects"][:, -1]) == payloads
        assert np.count_nonzero(encoded["effect_members"][:, 0]) == memberships
        # Shared effects are effect rows, never per-object effect facts.
        assert not (encoded["facts"][:, 1] == 6).any()


def test_source_dependent_shared_transport_has_exact_public_join() -> None:
    env = source_effect_root()
    config = ObservationConfig()
    space = ObservationSpace(config)
    for viewer in (0, 1):
        obs = env.observation_for_player(viewer)
        assert obs.shared_effects is not None
        record = next(
            record
            for record in obs.shared_effects
            if record.effect.duration == "WhileYouControlSource"
        )
        assert record.source is not None and record.source.incarnation is not None
        encoded = observation_arrays(space, obs)
        row = encoded["effects"][
            encoded["effects"][:, column("effects", "valid")] == 1
        ][0]
        assert row[column("effects", "duration")] == 3
        # The source join is the one-based index of the source's permanent row.
        side, slot = next(
            (side, slot)
            for side, slot, permanent in _permanent_rows(obs)
            if permanent.id == record.source.object_id
        )
        assert (
            row[column("effects", "source")] == _permanent_index(config, side, slot) + 1
        )


@pytest.mark.parametrize("run", ["joint-4set@40901", "joint-4set@40902"])
def test_exile_cast_replays_keep_the_mana_grant_during_payment(run: str) -> None:
    fixture = Path(__file__).parents[1] / "fixtures" / "emrakul-exile-cast-replays.json"
    game = GameInputs.model_validate(json.loads(fixture.read_text())[run])
    config = ObservationConfig(
        max_cards_per_player=128,
        max_permanents_per_player=96,
        max_actions=64,
        action_overflow="first-legal",
    )
    space = ObservationSpace(config)
    vector = managym.VectorEnv(
        num_envs=1,
        seed=game.seed,
        skip_trivial=True,
        decision_memory=game.decision_memory,
        threads=1,
    )
    vector.set_observation_layout(
        step_buffers(1), layout=space.layout, action_overflow=config.action_overflow
    )
    vector.reset_each_into_buffers([game.setup()], seeds=[game.seed])
    assert game.committed == len(game.actions) - 1
    for action in game.actions:
        vector.step_isolated_into_buffers([action], [True], True)

    (obs,) = vector.decision_observations([True])
    assert obs is not None
    (grant,) = [
        effect
        for effect in obs.shared_effects
        if effect.effect.duration == "UntilSourceCastFromExile"
    ]
    (spell,) = obs.stack_objects
    assert spell.characteristics.name == "Emrakul, the Exigent Doom"
    assert grant.source is not None and grant.source.object_id == spell.object_id
    (member,) = grant.members
    (tap_land,) = [
        index
        for index, action in enumerate(obs.action_space.actions)
        if action.focus == [member.target.object_id]
        and action.description is not None
        and "{C}{C}" in action.description
    ]

    rows = vector_arrays(space, vector.observation_rows())
    effects = rows["effects"][0]
    (row,) = effects[effects[:, column("effects", "duration")] == 5]
    stack_start = 2 + 2 * (
        config.max_cards_per_player + config.max_permanents_per_player
    )
    assert row[column("effects", "source")] == stack_start + 1
    vector.step_isolated_into_buffers([tap_land], [True], True)
    assert "game_error" not in vector.get_last_info()[0]


def _history(env: managym.Env, viewer: int) -> np.ndarray:
    """The viewer's valid public history v1 rows."""
    encoded = observation_arrays(
        ObservationSpace(ObservationConfig(policy_history_version=1)),
        env.observation_for_player(viewer),
    )
    return encoded["events"][encoded["events_valid"] == 1]


def _effect_durations(env: managym.Env, viewer: int) -> set[float]:
    headers = observation_arrays(
        ObservationSpace(), env.observation_for_player(viewer)
    )["effects"]
    valid = headers[:, column("effects", "valid")] == 1
    return set(headers[valid, column("effects", "duration")].tolist())


def test_effect_older_than_history_window_survives_only_in_current_state() -> None:
    """History cannot say which grant cleanup will end; effect headers can.

    The roots differ in payload and target as well as duration, so this shows
    only that the window cannot separate them. Equal effective state with
    differing futures is the rules anchor
    `cr_514_2_an_end_of_turn_record_ends_at_cleanup`.
    """
    end_of_turn = aged_grant_root("EndOfTurn", fill=False)
    indefinite = aged_grant_root("Indefinite", fill=False)
    assert not np.array_equal(_history(end_of_turn, 0), _history(indefinite, 0))

    end_of_turn = aged_grant_root("EndOfTurn")
    indefinite = aged_grant_root("Indefinite")
    for viewer in (0, 1):
        window = _history(end_of_turn, viewer)
        assert window.shape[0] == 32
        np.testing.assert_array_equal(window, _history(indefinite, viewer))
        assert _effect_durations(end_of_turn, viewer) == {1.0}
        assert _effect_durations(indefinite, viewer) == {2.0}

    advance_to_next_turn(end_of_turn)
    advance_to_next_turn(indefinite)
    for viewer in (0, 1):
        assert _effect_durations(end_of_turn, viewer) == set()
        assert _effect_durations(indefinite, viewer) == {2.0}


def _keyword_order_root() -> managym.Env:
    """Equip Hammer, grant flying with Rune, then resolve Charm's flying loss."""
    hand = ("Rune of Flight", "Emerald Charm", "Forest")
    battlefield = ("Wind Drake", "Colossus Hammer", "Forest", "Island", "Island") + (
        "Plains",
    ) * 8
    deck = dict(Counter(hand + battlefield + ("Gray Ogre",)), Forest=40)
    env = managym.Env(seed=23, skip_trivial=True)
    actor = reset_to_first_main(
        env,
        managym.GameSetup(
            [managym.PlayerConfig(name, deck) for name in ("a", "b")],
            mana_floats=("off", "off"),
        ),
    )
    # A land drop keeps a live choice after the spells and on the next turn.
    for seat, cards in ((actor, hand), (1 - actor, ("Forest",))):
        env.scenario_clear_hand(seat)
        for name in cards:
            env.scenario_force_card_in_hand(seat, name)
    for name in battlefield:
        env.scenario_force_battlefield(actor, name, ready=True)
    env.scenario_force_battlefield(1 - actor, "Gray Ogre", ready=True)
    env.scenario_refresh()

    def drake_flies() -> bool:
        return next(
            p.characteristics.keywords.flying
            for p in env.observation_for_player(actor).agent_permanents
            if p.characteristics.name == "Wind Drake"
        )

    assert drake_flies()
    _submit_offer(
        env, lambda verb, text: verb == "activate_ability" and "Colossus Hammer" in text
    )
    _resolve_stack(env, lambda text: "Wind Drake" in text)
    assert not drake_flies()
    _submit_offer(env, lambda verb, text: verb == "cast" and "Rune of Flight" in text)
    _resolve_stack(env, lambda text: "Colossus Hammer" in text)
    assert drake_flies()
    _submit_offer(env, lambda verb, text: verb == "cast" and "Emerald Charm" in text)
    _submit_offer(env, lambda verb, text: verb == "choose_mode" and "mode 3" in text)
    _resolve_stack(env, lambda text: "Wind Drake" in text)
    return env


def _assert_drake_projection(
    obs: managym.Observation, space: ObservationSpace, flying: bool
) -> None:
    ((side, slot, drake),) = [
        (side, slot, permanent)
        for side, slot, permanent in _permanent_rows(obs)
        if permanent.characteristics.name == "Wind Drake"
    ]
    assert drake.characteristics.keywords.flying is flying
    side_name = ("agent", "opponent")[side]
    projected = next(
        p
        for p in serialize_observation(obs)[side_name]["battlefield"]
        if p["id"] == drake.id
    )
    assert ("flying" in projected.get("keywords", [])) is flying

    encoded = observation_arrays(space, obs)
    table = f"{side_name}_permanents"
    assert encoded[table][slot, column(table, "flying")] == int(flying)
    headers = encoded["effects"]
    live = headers[headers[:, column("effects", "valid")] == 1]
    assert obs.shared_effects is not None
    assert len(obs.shared_effects) == len(live) == int(not flying)
    if flying:
        assert "effects" not in projected
        assert not encoded["effect_details"].any()
        assert not encoded["effect_members"].any()
        return

    (record,) = obs.shared_effects
    (member,) = record.members
    assert member.target.object_id == drake.id
    (effect,) = projected["effects"]
    assert record.effect.modification == effect["modification"] == "LoseKeywords"
    assert record.effect.keywords == effect["keywords"] == ["flying"]
    assert record.effect.duration == effect["duration"] == "EndOfTurn"
    assert effect["timestamp"] == record.effect.timestamp

    (header,) = live
    assert record_word(header, column("effects", "modification_high")) == (
        managym.catalog_token_value("Modification::LoseKeywords") & 0xFFFFFFFF
    )
    assert header[column("effects", "duration")] == 1
    assert (
        header[column("effects", "detail_count")]
        == header[column("effects", "member_count")]
        == 1
    )
    detail = encoded["effect_details"][int(header[column("effects", "detail_offset")])]
    assert detail[column("effect_details", "kind")] == 1  # Keyword
    assert record_word(detail, column("effect_details", "value_high")) == (
        managym.catalog_token_value("flying") & 0xFFFFFFFF
    )
    target = encoded["effect_members"][int(header[column("effects", "member_offset")])]
    assert target[column("effect_members", "object")] == (
        _permanent_index(space.config, side, slot) + 1
    )


def _assert_drake_text(env: managym.Env, flying: bool) -> None:
    decision = capture_text_decision(env)
    lines = decision.text.splitlines()
    assert len(decision.actions) > 1  # The native skipper kept a live choice.
    (drake_line,) = [
        line
        for line in lines
        if line.partition(": owner ")[0].partition(" [")[0].endswith("(Wind Drake)")
        and "; unlisted effective keywords false" in line
    ]
    assert ("; effective keywords flying" in drake_line) is flying
    effect_lines = [line for line in lines if line.startswith("Effect ")]
    if not flying:
        (effect_line,) = effect_lines
        assert "until end of turn: loses flying" in effect_line
        drake_label = drake_line.partition(" [")[0]
        assert effect_line.endswith(f"; affects {drake_label} (record 1).")
    else:
        assert not effect_lines


def test_flying_loss_and_cleanup_agree_across_projections() -> None:
    env = _keyword_order_root()
    space = ObservationSpace()

    def check(*, flying: bool) -> None:
        for viewer in (0, 1):
            _assert_drake_projection(env.observation_for_player(viewer), space, flying)
        _assert_drake_text(env, flying)

    check(flying=False)
    advance_to_next_turn(env)
    check(flying=True)


def test_historical_projection_cannot_invent_shared_provenance() -> None:
    env = source_effect_root()
    payload = json.loads(env.observation_for_player(0).toJSON())
    payload.pop("shared_effects")
    old = managym.Observation.from_json(json.dumps(payload))
    with pytest.raises(ValueError, match="provenance"):
        observation_arrays(ObservationSpace(), old)
    assert "shared_effects" not in json.loads(old.toJSON())


@pytest.mark.parametrize("field", ("effects", "effect_details", "effect_members"))
def test_shared_transport_rejects_each_capacity_without_truncation(field: str) -> None:
    limit = 4
    space = ObservationSpace(ObservationConfig(**{f"max_{field}": limit}))
    assert space.shapes[field][0] == limit
    env = source_effect_root()
    payload = json.loads(env.observation_for_player(0).toJSON())
    record = payload["shared_effects"][0]
    if field == "effects":
        payload["shared_effects"] = [record] * (limit + 1)
    elif field == "effect_details":
        record["effect"]["subtypes"] = ["Ally"] * (limit + 1)
    else:
        record["members"] = [record["members"][0]] * (limit + 1)
    obs = managym.Observation.from_json(json.dumps(payload))
    with pytest.raises(
        managym.ObservationCapacity,
        match=f"observation capacity exceeded: {field} {limit + 1} > {limit}",
    ):
        observation_arrays(space, obs)


def test_shared_payload_preserves_absence_zero_duration_and_every_detail() -> None:
    env = source_effect_root()
    payload = json.loads(env.observation_for_player(0).toJSON())
    record = payload["shared_effects"][0]
    effect = record["effect"]
    effect.pop("power", None)
    effect.update(
        toughness=0,
        amount=3,
        keywords=["Flying", "Hexproof"],
        subtypes=["Ally", "Bird"],
        color="Red",
    )
    obs = managym.Observation.from_json(json.dumps(payload))
    native = observation_arrays(ObservationSpace(), obs)
    np.testing.assert_array_equal(native["effects"][0, 5:9], [0, 1, 1, 3])
    assert native["effects"][0, 14] == 5
    np.testing.assert_array_equal(native["effect_details"][:5, 0], [1, 1, 2, 2, 3])


def test_shared_capture_and_text_ignore_hidden_hand_permutations() -> None:
    env = source_effect_root()
    viewer = env.current_agent_index()
    assert viewer is not None
    space = ObservationSpace()
    original = capture_text_decision(env)
    assert "exact source" in original.text and "timestamp rank" in original.text
    assert original.text.count("Effect 1:") == 1
    changed = 0
    for seed in range(4):
        branch = env.clone_env()
        before = branch.state_digest()
        branch.determinize(seed, viewer)
        changed += branch.state_digest() != before
        decision = capture_text_decision(branch)
        assert decision.text == original.text
        assert decision.capture_json == original.capture_json
        determinized = observation_arrays(space, branch.observation_for_player(viewer))
        for key, expected in observation_arrays(
            space, env.observation_for_player(viewer)
        ).items():
            np.testing.assert_array_equal(expected, determinized[key], err_msg=key)
    assert changed > 0
