"""Cross-language conformance for the canonical experience protocol-v1 schema."""

from copy import deepcopy
import json
from pathlib import Path

from jsonschema import Draft202012Validator
from pydantic import ValidationError
import pytest

from manabot.verify.scene_modes import choices, choose, pay
from manabot.verify.text_observation import priority_root
from managym.academy.presentation import PresentationProjector
from managym.decision_group import DecisionCard
from managym.experience import (
    LegacyCardView,
    LegacyPermanentView,
    PresentationEvent,
    ProtocolV1ConformanceBundle,
)
from managym.experience_projection import decision_surface_view, serialize_observation
from tests.fixtures.representation import advance_to_next_turn, sylvan_library_draw_root

PROTOCOL_DIR = Path(__file__).parents[2] / "protocol"
FIXTURE = json.loads(
    (PROTOCOL_DIR / "fixtures" / "bolt-target.json").read_text(encoding="utf-8")
)
RUST_SCHEMA = json.loads(
    (PROTOCOL_DIR / "experience-v1.schema.json").read_text(encoding="utf-8")
)
RUST_VALIDATOR = Draft202012Validator(RUST_SCHEMA)
PYTHON_SCHEMA = ProtocolV1ConformanceBundle.model_json_schema()

STRUCT_MODELS = (
    "AssetPackReference",
    "Candidate",
    "CandidateSource",
    "Command",
    "CommandReceipt",
    "DeckNames",
    "ExperienceFrame",
    "ScheduleView",
    "CombatView",
    "DecisionContextView",
    "RetargetView",
    "KeepTargetView",
    "InteractionOffer",
    "LegacyCardTypesView",
    "LegacyCardView",
    "LegacyHeroObservation",
    "PlayerControlView",
    "AbilityGrantView",
    "KeywordAbilityView",
    "RestrictionView",
    "ContinuousEffectView",
    "LegacyPermanentView",
    "LegacyPlayerView",
    "PooledManaView",
    "LegacyTurnView",
    "ObjectRenderId",
    "PresentationEvent",
    "PresentationLabels",
    "PromptView",
    "RecoveryEnvelope",
    "StackEntryView",
    "StopsConfig",
)

ENUM_MODELS = (
    "AuthorityStatus",
    "OfferVerb",
    "PermanentRestriction",
    "PresentationImportance",
    "RecoveryReason",
)

UNION_VARIANTS = {
    "RetargetSubjectView": ("RetargetStackView", "RetargetCopyView"),
    "SubjectRef": ("ObjectSubject", "StackSubject", "PlayerSubject"),
    "CandidateValue": (
        "SubjectCandidateValue",
        "ModeCandidateValue",
        "PaymentPlanCandidateValue",
        "BooleanCandidateValue",
    ),
    "ChoiceStep": (
        "SelectChoiceStep",
        "NumberChoiceStep",
        "AssignChoiceStep",
        "OrderChoiceStep",
        "PaymentChoiceStep",
    ),
    "ChoiceAnswer": (
        "CandidatesChoiceAnswer",
        "NumberChoiceAnswer",
        "AssignmentsChoiceAnswer",
        "OrderChoiceAnswer",
        "PaymentChoiceAnswer",
    ),
    "PresentationKind": (
        "CastPresentation",
        "TargetedPresentation",
        "ResolvedPresentation",
        "DamagePresentation",
        "DestroyedPresentation",
        "DiedPresentation",
        "AttackGroupPresentation",
        "BlockedPresentation",
        "TurnStartedPresentation",
        "LandPlayedPresentation",
        "DrewPresentation",
        "MillSkippedPresentation",
        "MilledPresentation",
        "DiscardedPresentation",
        "RevealedPresentation",
        "ActivatedPresentation",
        "TriggeredPresentation",
        "AbilityResolvedPresentation",
        "CounteredPresentation",
        "PassedPresentation",
        "CountersPresentation",
        "SearchedPresentation",
        "LookedPresentation",
        "SacrificedPresentation",
        "LostPresentation",
        "LifePresentation",
        "ExiledPresentation",
        "DayNightPresentation",
        "TokenCreatedPresentation",
        "PtChangedPresentation",
        "ControlChangedPresentation",
    ),
}


def _shape(schema: dict) -> tuple[set[str], set[str]]:
    return set(schema.get("properties", {})), set(schema.get("required", []))


def _tagged_variants(schema: dict) -> dict[str, dict]:
    variants = {}
    for variant in schema["oneOf"]:
        tag = variant["properties"]["kind"]["const"]
        variants[tag] = variant
    return variants


def _python_variants(names: tuple[str, ...]) -> dict[str, dict]:
    variants = {}
    for name in names:
        variant = PYTHON_SCHEMA["$defs"][name]
        tag = variant["properties"]["kind"]["const"]
        variants[tag] = variant
    return variants


def _assert_both_reject(value: dict) -> None:
    assert list(RUST_VALIDATOR.iter_errors(value))
    with pytest.raises(ValidationError):
        ProtocolV1ConformanceBundle.model_validate(value)


def test_python_representation_round_trips_shared_non_empty_fixture():
    Draft202012Validator.check_schema(RUST_SCHEMA)
    RUST_VALIDATOR.validate(FIXTURE)

    bundle = ProtocolV1ConformanceBundle.model_validate(FIXTURE)
    assert bundle.model_dump(mode="json", exclude_unset=True) == FIXTURE
    assert bundle.recovery.presentation_cursor == 900
    assert [event.seq for event in bundle.recovery.presentation_tail] == list(
        range(900, 906)
    )
    assert [event.kind.kind for event in bundle.recovery.presentation_tail] == [
        "cast",
        "targeted",
        "resolved",
        "damage",
        "destroyed",
        "died",
    ]
    assert {event.importance.value for event in bundle.recovery.presentation_tail} == {
        "ambient",
        "normal",
        "emphasized",
        "critical",
    }


def fact(fact_id, kind, cause=None, labels=None):
    return {
        "id": fact_id,
        "cause": cause,
        "rule": None,
        "position": 0,
        "lines": [{"kind": kind, "labels": labels or {}}],
    }


def test_projected_skipped_mill_keeps_its_resolution_cause():
    facts = [
        fact(12, {"kind": "resolved", "stack": 3}),
        fact(13, {"kind": "mill_skipped", "player": 0, "count": 2}, cause=12),
    ]
    resolution, skipped = PresentationProjector().project(
        json.dumps(facts), from_revision=1, to_revision=2, caused_by=None
    )
    assert skipped["kind"] == {"kind": "mill_skipped", "player": 0, "count": 2}
    assert skipped["cause"] == resolution["seq"]
    assert skipped["group"] == resolution["group"]
    assert "rule" not in skipped


def test_projected_mill_coalesces_by_player_and_preserves_trigger_cause():
    facts = [fact(12, {"kind": "resolved", "stack": 3})]
    for entity, player, name, key in [
        (13, 1, "Grizzly Bears", "lea.grizzly_bears"),
        (14, 1, "Forest", "lea.forest"),
        (15, 0, "Swamp", "lea.swamp"),
    ]:
        ref = f"{entity}:2"
        facts.append(
            fact(
                entity,
                {
                    "kind": "milled",
                    "player": player,
                    "objects": [{"entity": entity, "incarnation": 2}],
                },
                cause=12,
                labels={"objects": {ref: name}, "object_keys": {ref: key}},
            )
        )
    facts.append(
        fact(
            16,
            {
                "kind": "triggered",
                "source": {"entity": 1, "incarnation": 0},
                "controller": 1,
                "stack": 7,
            },
            cause=14,
        )
    )

    resolve, active_mill, other_mill, trigger = PresentationProjector().project(
        json.dumps(facts), from_revision=1, to_revision=2, caused_by=None
    )
    for event in (active_mill, other_mill):
        PresentationEvent.model_validate(event)
        assert event["cause"] == resolve["seq"]
        assert event["group"] == resolve["group"]
    assert [event["kind"]["player"] for event in (active_mill, other_mill)] == [1, 0]
    assert active_mill["kind"]["objects"] == [
        {"entity": 13, "incarnation": 2},
        {"entity": 14, "incarnation": 2},
    ]
    assert active_mill["labels"]["object_keys"] == {
        "13:2": "lea.grizzly_bears",
        "14:2": "lea.forest",
    }
    assert trigger["cause"] == active_mill["seq"]


@pytest.mark.parametrize("second_key", ["token.monk_1_1_w_prowess", "token.monk"])
def test_coalesced_token_events_retain_each_definition_key(second_key):
    keys = {"10:0": "token.monk_1_1_w_prowess", "11:0": second_key}
    facts = [
        fact(
            entity,
            {
                "kind": "token_created",
                "player": 0,
                "objects": [{"entity": entity, "incarnation": 0}],
            },
            labels={
                "objects": {f"{entity}:0": "Monk Token"},
                "object_keys": {f"{entity}:0": keys[f"{entity}:0"]},
            },
        )
        for entity in (10, 11)
    ]
    (event,) = PresentationProjector().project(
        json.dumps(facts), from_revision=1, to_revision=2, caused_by=None
    )
    labels = PresentationEvent.model_validate(event).labels
    assert labels is not None
    assert labels.object_keys == keys
    assert labels.objects == dict.fromkeys(keys, "Monk Token")


def test_arranged_card_key_round_trips_when_present():
    offer = {"item": {"entity": 31, "incarnation": 0}, "label": "Ajani's Pridemate"}
    assert DecisionCard.model_validate(offer).model_dump(mode="json") == offer
    keyed_offer = {**offer, "definition_key": "m11.ajanis_pridemate"}
    assert (
        DecisionCard.model_validate(keyed_offer).model_dump(mode="json") == keyed_offer
    )


def test_python_fields_and_requiredness_match_rust_generated_schema():
    rust_defs = RUST_SCHEMA["$defs"]
    python_defs = PYTHON_SCHEMA["$defs"]

    assert _shape(RUST_SCHEMA) == _shape(PYTHON_SCHEMA)
    for name in STRUCT_MODELS:
        assert _shape(rust_defs[name]) == _shape(python_defs[name]), name

    for rust_name, python_names in UNION_VARIANTS.items():
        rust_variants = _tagged_variants(rust_defs[rust_name])
        python_variants = _python_variants(python_names)
        assert rust_variants.keys() == python_variants.keys(), rust_name
        for tag in rust_variants:
            assert _shape(rust_variants[tag]) == _shape(python_variants[tag]), (
                rust_name,
                tag,
            )


def test_python_enums_match_rust_generated_schema():
    from typing import get_args

    from managym.experience import PresentationRule

    for name in ENUM_MODELS:
        assert (
            RUST_SCHEMA["$defs"][name]["enum"] == PYTHON_SCHEMA["$defs"][name]["enum"]
        ), name
    assert (
        list(get_args(PresentationRule))
        == RUST_SCHEMA["$defs"]["PresentationRule"]["enum"]
    )


@pytest.mark.parametrize(
    ("container", "field"),
    (
        (("recovery",), "checkpoint"),
        (("recovery", "frame"), "prompt"),
        (("recovery", "frame"), "winner"),
        (("recovery", "frame", "offers", 0), "source"),
        (("recovery", "frame", "offers", 0), "help"),
        (("recovery", "presentation_tail", 0), "caused_by"),
        (("recovery", "presentation_tail", 0), "sound"),
        (("recovery", "presentation_tail", 3, "kind"), "source"),
    ),
)
def test_required_nullable_fields_cannot_be_omitted(container, field):
    invalid = deepcopy(FIXTURE)
    target = invalid
    for part in container:
        target = target[part]
    del target[field]
    _assert_both_reject(invalid)


def test_recovery_presentation_cursor_is_required():
    invalid = deepcopy(FIXTURE)
    del invalid["recovery"]["presentation_cursor"]
    _assert_both_reject(invalid)


def test_optional_fields_may_be_absent_or_round_trip_when_present():
    enriched = deepcopy(FIXTURE)
    frame = enriched["recovery"]["frame"]
    frame.update(
        {
            "deck_names": {"hero": "UR Lessons", "villain": "GW Allies"},
            "asset_pack": {
                "id": "tla-ur-lessons-vs-gw-allies",
                "version": "1",
                "manifest_sha256": "fixture-manifest",
            },
            "log": ["Hero casts Lightning Bolt"],
            "auto_passed": 2,
        }
    )
    frame["offers"][0]["aliases"] = [
        {"kind": "object", "id": {"entity": 99, "incarnation": 0}}
    ]

    agent = frame["projection"]["agent"]
    agent["effects"] = [
        {"modification": "PreventDamageTo", "duration": "EndOfTurn", "timestamp": 1},
        {
            "modification": "ModifyDamage",
            "description": "Prevent all damage to creatures they control",
            "duration": "EndOfTurn",
            "timestamp": 2,
        },
    ]
    agent["turn_history"] = {"exhaust_abilities_activated": 1}
    agent["spells_cast_last_turn"] = 2
    frame["projection"]["turn"]["last_turn_player_id"] = 0

    enriched["recovery"]["presentation_tail"][0]["labels"] = {
        "objects": {"31:0": "Lightning Bolt"},
        "object_keys": {"31:0": "lea.lightning_bolt"},
        "stacks": {"4001": "Lightning Bolt"},
        "stack_keys": {"4001": "lea.lightning_bolt"},
    }
    RUST_VALIDATOR.validate(enriched)
    bundle = ProtocolV1ConformanceBundle.model_validate(enriched)
    assert bundle.model_dump(mode="json", exclude_unset=True) == enriched


def test_version_unknown_field_and_presentation_discriminant_drift_are_rejected():
    invalid_version = deepcopy(FIXTURE)
    invalid_version["recovery"]["protocol"] = 2
    _assert_both_reject(invalid_version)

    unknown_field = deepcopy(FIXTURE)
    unknown_field["command"]["action_index"] = 1
    _assert_both_reject(unknown_field)

    unknown_presentation = deepcopy(FIXTURE)
    unknown_presentation["recovery"]["presentation_tail"][0]["kind"]["kind"] = "opaque"
    _assert_both_reject(unknown_presentation)


def test_day_night_is_day_night_or_absent_on_both_sides():
    turn = deepcopy(FIXTURE)
    turn["recovery"]["frame"]["projection"]["turn"]["day_night"] = "night"
    RUST_VALIDATOR.validate(turn)
    ProtocolV1ConformanceBundle.model_validate(turn)
    turn["recovery"]["frame"]["projection"]["turn"]["day_night"] = "dusk"
    _assert_both_reject(turn)

    told = deepcopy(FIXTURE)
    told["recovery"]["presentation_tail"][0]["kind"] = {"kind": "day_night", "to": "day"}
    RUST_VALIDATOR.validate(told)
    ProtocolV1ConformanceBundle.model_validate(told)
    told["recovery"]["presentation_tail"][0]["kind"]["to"] = "dusk"
    _assert_both_reject(told)


def test_drawn_this_turn_is_optional_and_private_on_the_academy_board() -> None:
    env = sylvan_library_draw_root()
    owner = env.current_agent_index()
    hand = decision_surface_view(env, owner)["agent"]["hand"]
    assert len(hand) == 4
    assert sum(card.get("drawn_this_turn", False) for card in hand) == 3
    inspected = [
        card
        for card in decision_surface_view(env, 1 - owner)["agent"]["inspected"]
        if card["zone"] == "HAND"
    ]
    assert {card["id"] for card in inspected} == {card["id"] for card in hand}
    assert all("drawn_this_turn" not in card for card in inspected)

    validator = RUST_VALIDATOR.evolve(schema={"$ref": "#/$defs/LegacyCardView"})
    for card in hand + inspected:
        validator.validate(card)
        projection = LegacyCardView.model_validate(card)
        assert projection.drawn_this_turn == card.get("drawn_this_turn", False)
        assert (
            "drawn_this_turn" in projection.model_dump()
        ) == projection.drawn_this_turn


def test_graveyard_arrival_flags_are_public_and_expire_at_turn_change() -> None:
    islanders = "Spider-Islanders"
    thrill = "Thrill of Possibility"
    env = priority_root(
        ("Lightning Bolt", thrill, islanders, "Night Nurse, Healer of Heroes"),
        ("Mountain",) * 5 + (islanders,),
    )
    owner = env.current_agent_index()
    choose(env, "(Lightning Bolt)")
    choose(env, f"({islanders})")
    pay(env)
    for _ in range(2):
        choose(env, "Pass priority")
    choose(env, f"({thrill})")
    choose(env, islanders)
    pay(env)
    for _ in range(2):
        choose(env, "Pass priority")

    assert sum("with mayhem" in label for label in choices(env)) == 1
    validator = RUST_VALIDATOR.evolve(schema={"$ref": "#/$defs/LegacyCardView"})
    arrival = "put_into_graveyard_this_turn"
    death = "from_battlefield_this_turn"
    discard = "discarded_this_turn"
    flags = {arrival, death, discard}

    def graveyard(viewer: int) -> dict[int, tuple[str, frozenset[str]]]:
        side = "agent" if viewer == owner else "opponent"
        projected = {}
        for card in decision_surface_view(env, viewer)[side]["graveyard"]:
            validator.validate(card)
            model = LegacyCardView.model_validate(card)
            present = flags.intersection(card)
            assert present == flags.intersection(model.model_dump())
            assert all(card[flag] is True for flag in present)
            projected[card["id"]] = (card["name"], frozenset(present))
        return projected

    current = graveyard(owner)
    assert current == graveyard(1 - owner)
    assert set(current.values()) == {
        (islanders, frozenset({arrival, discard})),
        (islanders, frozenset({arrival, death})),
        (thrill, frozenset({arrival})),
        ("Lightning Bolt", frozenset({arrival})),
    }

    advance_to_next_turn(env)
    expired = {card_id: (name, frozenset()) for card_id, (name, _) in current.items()}
    assert graveyard(owner) == graveyard(1 - owner) == expired


@pytest.mark.parametrize("colors", [None, [], ["Blue", "Red"]])
def test_permanent_color_projection_preserves_empty_overrides(colors):
    env = priority_root((), ("Forest",))
    viewer = env.current_agent_index()
    observation = env._decision_board(viewer)
    (forest,) = observation.agent_permanents
    forest.colors = colors
    observation.agent_permanents = [forest]

    (projected,) = serialize_observation(observation)["agent"]["battlefield"]
    RUST_VALIDATOR.evolve(schema={"$ref": "#/$defs/LegacyPermanentView"}).validate(
        projected
    )
    row = LegacyPermanentView.model_validate(projected).model_dump(mode="json")
    if colors is None:
        assert "colors" not in projected
        assert "colors" not in row
    else:
        assert projected["colors"] == row["colors"] == colors
