"""Use real captured positions to check that choices cross the native/wire seam."""

import json
from pathlib import Path

import pytest

from manabot.eval.forge.decks import smoke_fdn_deck
from manabot.eval.forge.protocol import Decision, Option, Ref, Reply, Result
from manabot.eval.forge.run import Leg, summarize
from manabot.eval.forge.seats import heuristic_seat
from manabot.eval.forge.translate import DecisionMetrics, translate
from managym import ActionEnum, ActionSpaceEnum, GameSetup, PlayerConfig
from managym._managym import _build_external_position


@pytest.fixture
def positions() -> dict[str, Decision]:
    path = (
        Path(__file__).resolve().parents[2]
        / "managym/tests/fixtures/forge_positions.json"
    )
    return {
        key: Decision.model_validate(value)
        for key, value in json.loads(path.read_text()).items()
    }


@pytest.fixture
def setup() -> GameSetup:
    deck = {card.name: card.count for card in smoke_fdn_deck()}
    return GameSetup(
        [PlayerConfig("A", deck), PlayerConfig("B", deck)],
        decklists="closed",
        mana_payment=("auto", "auto"),
    )


@pytest.mark.parametrize("manual", [False, True])
def test_translates_exact_cast_and_target(positions, setup, manual):
    prompt = positions["stack"]
    if manual:
        setup = GameSetup(
            setup.players, decklists="closed", mana_payment=("manual", "manual")
        )
    seen = []

    def choose(_env, observation, _loss):
        for kind in (
            ActionEnum.PRIORITY_CAST_SPELL,
            ActionEnum.CHOOSE_TARGET,
            ActionEnum.PAY_COST,
            ActionEnum.TAP_FOR_COST,
        ):
            for i, action in enumerate(observation.action_space.actions):
                if action.action_type == kind:
                    seen.append(kind)
                    return i
        pytest.fail("Casting did not publish the expected continuation")

    metrics = DecisionMetrics()
    reply = translate(prompt, setup, choose, metrics, seed=42)
    assert reply.action == "play" and reply.choices == [0]
    assert reply.announced is not None
    (targets,) = reply.announced.target_groups
    assert (
        len(targets) == 1
        and targets[0] in prompt.options[0].target_groups[0].candidates
    )
    assert metrics.agreement.forge_matched == 1
    assert metrics.delegated_payments == int(manual)
    assert ActionEnum.CHOOSE_TARGET in seen


@pytest.mark.parametrize("copies", [0, 2])
def test_cast_requires_one_match_in_the_first_target_menu(positions, setup, copies):
    prompt = positions["stack"]
    group = prompt.options[0].target_groups[0]
    group.candidates[:] = group.candidates * copies

    def choose(_env, observation, _loss):
        return next(
            i
            for i, action in enumerate(observation.action_space.actions)
            if action.action_type
            in (ActionEnum.PRIORITY_CAST_SPELL, ActionEnum.CHOOSE_TARGET)
        )

    assert translate(prompt, setup, choose, DecisionMetrics(), seed=42) == Reply(
        action="fallback", reason="unmatched_target"
    )


def test_surveil_orders_kept_cards_after_selecting_graveyard_cards(positions, setup):
    options = [
        Option(
            kind="card",
            source=Ref(kind="card", id=200 + i),
            target=None,
            name=name,
            target_groups=[],
        )
        for i, name in enumerate(
            ["Forest", "Giant Growth", "Llanowar Elves", "Elfsworn Giant"]
        )
    ]
    prompt = positions["stack"].model_copy(
        update={
            "method": "arrangeForSurveil",
            "min": 0,
            "max": len(options),
            "options": options,
        }
    )
    _, ids, _ = _build_external_position(prompt.model_dump_json(), setup, seed=42)
    # Send cards 3 and 1 to the graveyard, then put card 2 on top of card 0.
    picks = iter([203, 201, None, 202])

    def choose(_env, observation, _loss):
        card = next(picks)
        for i, action in enumerate(observation.action_space.actions):
            if card is None and action.action_type == ActionEnum.DECLINE_CHOICE:
                return i
            if (
                card is not None
                and action.action_type == ActionEnum.SELECT_CARD
                and list(action.focus) == [ids["card"][card]]
            ):
                return i
        pytest.fail(f"Surveil did not offer {card}")

    metrics = DecisionMetrics()
    reply = translate(prompt, setup, choose, metrics, seed=42)
    assert reply == Reply(action="select", choices=[2, 0])
    assert metrics.agreement.forge_matched == 4
    assert list(picks) == []


@pytest.mark.parametrize("exile_equipment", [False, True])
def test_fiery_annihilation_reply_preserves_optional_target_clause(
    positions, exile_equipment
):
    raw = positions["stack"].model_dump()
    position = raw["position"]
    position["seats"][1]["mana_pool"] = [8, 8, 8]
    for card in position["cards"]:
        if card["id"] == 59:
            card.update(name="Fiery Annihilation", color_mask=8)
        if card["id"] == 38:
            card.update(name="Goldvein Pick", attached_to={"kind": "card", "id": 2})
    creature = Ref(kind="card", id=2)
    equipment = Ref(kind="card", id=38)
    raw["options"][0].update(
        name="Fiery Annihilation",
        target_groups=[
            {"min": 1, "max": 1, "candidates": [creature.model_dump()]},
            {"min": 0, "max": 1, "candidates": []},
        ],
    )
    decks = [{card.name: card.count for card in smoke_fdn_deck()} for _ in range(2)]
    for deck, old, new in zip(
        decks,
        ["Forest", "Giant Growth"],
        ["Goldvein Pick", "Fiery Annihilation"],
        strict=True,
    ):
        deck[old] -= 1
        deck[new] = 1
    setup = GameSetup(
        [PlayerConfig("A", decks[0]), PlayerConfig("B", decks[1])],
        decklists="closed",
        mana_payment=("auto", "auto"),
    )
    prompt = Decision.model_validate(raw)
    _, ids, _ = _build_external_position(prompt.model_dump_json(), setup, seed=42)
    chosen = {ids["permanent"][creature.id]}
    if exile_equipment:
        chosen.add(ids["permanent"][equipment.id])

    def choose(_env, observation, _loss):
        for i, action in enumerate(observation.action_space.actions):
            if action.action_type == ActionEnum.PRIORITY_CAST_SPELL:
                return i
            if (
                action.action_type == ActionEnum.CHOOSE_TARGET
                and set(action.focus) <= chosen
            ):
                return i
        return next(
            i
            for i, action in enumerate(observation.action_space.actions)
            if action.action_type == ActionEnum.DECLINE_CHOICE
        )

    reply = translate(prompt, setup, choose, DecisionMetrics(), seed=42)
    assert reply.action == "play" and reply.announced is not None
    assert reply.announced.target_groups == [
        [creature],
        [equipment] if exile_equipment else [],
    ]


def test_translates_targeted_mode_for_waiting_trigger(positions):
    raw = positions["stack"].model_dump()
    raw.update(method="orderAndPlaySimultaneousSa", options=[])
    for card in raw["position"]["cards"]:
        if card["id"] == 68:
            card.update(
                name="Apothecary Stomper", types="Creature", power=4, toughness=4
            )
    stomper = {"kind": "card", "id": 68}
    raw["position"]["pending_triggers"] = [
        {
            "source": stomper,
            "ability": {
                "kind": "trigger",
                "printed": True,
                "trigger_mode": "enters",
                "cost": None,
                "target_group_count": 0,
            },
            "target_groups": [],
            "mode_count": 2,
        }
    ]
    deck = {card.name: card.count for card in smoke_fdn_deck()}
    viewer_deck = {**deck, "Forest": deck["Forest"] - 1, "Apothecary Stomper": 1}
    setup = GameSetup(
        [PlayerConfig("A", deck), PlayerConfig("B", viewer_deck)],
        decklists="closed",
        mana_payment=("auto", "auto"),
    )

    def choose(_env, observation, _loss):
        return next(
            i
            for i, action in enumerate(observation.action_space.actions)
            if action.action_type == ActionEnum.CHOOSE_TARGET
            or (action.action_type == ActionEnum.CHOOSE_MODE and action.mode_index == 0)
        )

    reply = translate(
        Decision.model_validate(raw), setup, choose, DecisionMetrics(), seed=42
    )
    assert reply.action == "place_triggers", reply
    (trigger,) = reply.triggers
    assert trigger.index == 0
    assert trigger.announced.modes == [0]
    assert trigger.announced.target_groups == [[Ref.model_validate(stomper)]]


@pytest.mark.parametrize(
    ("mana", "take", "expected"),
    [
        ("{R}", ActionEnum.PAY_COST, Reply(action="select", choices=[1])),
        ("{R}", ActionEnum.DECLINE_CHOICE, Reply(action="select", choices=[0])),
        (
            "{G}",
            None,
            Reply(action="fallback", reason="unmatched_trigger_confirmation"),
        ),
    ],
)
def test_translates_only_the_matched_optional_trigger_payment(
    positions, mana, take, expected
):
    raw = positions["stack"].model_dump()
    raw.update(
        method="confirmTrigger",
        options=[],
        min=0,
        max=1,
        trigger_confirmation={"mana": mana},
    )
    position = raw["position"]
    viewer = position["viewer"]
    source = next(card for card in position["cards"] if card["id"] == 68)
    source.update(name="Frenzied Goblin", types="Creature", power=1, toughness=1)
    position["seats"][viewer]["mana_pool"] = [8]
    position["resolving"] = {
        "id": 999,
        "kind": "trigger",
        "controller": viewer,
        "source": {"kind": "card", "id": 68},
        "announced": {"target_groups": [[{"kind": "card", "id": 2}]]},
        "ability": {
            "kind": "trigger",
            "printed": True,
            "trigger_mode": "Attacks",
            "cost": None,
            "target_group_count": 1,
        },
    }
    deck = {card.name: card.count for card in smoke_fdn_deck()}
    viewer_deck = {**deck, "Forest": deck["Forest"] - 1, "Frenzied Goblin": 1}
    setup = GameSetup(
        [PlayerConfig("A", deck), PlayerConfig("B", viewer_deck)],
        decklists="closed",
        mana_payment=("auto", "auto"),
    )

    def choose(_env, observation, _loss):
        assert take is not None
        space = observation.action_space
        assert space.action_space_type == ActionSpaceEnum.PAY_OR_NOT
        return next(
            i for i, action in enumerate(space.actions) if action.action_type == take
        )

    metrics = DecisionMetrics()
    assert (
        translate(Decision.model_validate(raw), setup, choose, metrics, seed=42)
        == expected
    )
    assert metrics.native_translation_errors == 0


def test_ambiguous_cast_is_not_resolved_by_option_order(positions, setup):
    prompt = positions["stack"]
    duplicate = prompt.model_copy(update={"options": prompt.options * 2})

    def cast(_env, obs, _loss):
        return next(
            i
            for i, a in enumerate(obs.action_space.actions)
            if a.action_type == ActionEnum.PRIORITY_CAST_SPELL
        )

    metrics = DecisionMetrics()
    assert translate(duplicate, setup, cast, metrics, seed=42) == Reply(
        action="fallback", reason="unmatched_priority_offer"
    )
    assert metrics.agreement.forge_matched == 0
    assert metrics.agreement.forge_offers == 2


@pytest.mark.parametrize(
    ("name", "color", "choice_kind", "choice_index", "kicked", "x", "modes"),
    [
        ("Burst Lightning", 8, ActionEnum.PAY_COST, None, True, None, []),
        ("Burst Lightning", 8, ActionEnum.DECLINE_CHOICE, None, False, None, []),
        ("Abrade", 8, ActionEnum.CHOOSE_MODE, 0, False, None, [0]),
        ("Genesis Wave", 16, ActionEnum.CHOOSE_MODE, 2, False, 2, []),
        ("Arbiter of Woe", 4, ActionEnum.SELECT_CARD, None, False, None, []),
    ],
)
def test_priority_replies_with_committed_cast_announcements(
    positions, name, color, choice_kind, choice_index, kicked, x, modes
):
    raw = positions["stack"].model_dump()
    position = raw["position"]
    position.update(active_player=1, stack=[])
    position["seats"][1]["mana_pool"] = [color] * 6
    for card in position["cards"]:
        if card["zone"] == "Stack":
            card["zone"] = "Graveyard"
        if card["id"] == 59:
            card.update(name=name, color_mask=color)
        if name == "Arbiter of Woe" and card["id"] in (47, 61):
            card.update(zone="Battlefield")

    creature = Ref(kind="card", id=2)
    groups = [{"min": 1, "max": 1, "candidates": [creature.model_dump()]}]
    raw["options"][0].update(
        name=name, target_groups=groups if name == "Burst Lightning" else []
    )
    decks = [{card.name: card.count for card in smoke_fdn_deck()} for _ in range(2)]
    decks[1]["Giant Growth"] -= 1
    decks[1][name] = 1
    prompt = Decision.model_validate(raw)
    setup = GameSetup(
        [PlayerConfig("A", decks[0]), PlayerConfig("B", decks[1])],
        decklists="closed",
        mana_payment=("auto", "auto"),
    )
    _, ids, _ = _build_external_position(prompt.model_dump_json(), setup, seed=42)

    def choose(_env, observation, _loss):
        for i, action in enumerate(observation.action_space.actions):
            if (
                (
                    action.action_type == ActionEnum.PRIORITY_CAST_SPELL
                    and action.focus == [ids["card"][59]]
                )
                or (
                    action.action_type == choice_kind
                    and action.mode_index == choice_index
                )
                or (
                    action.action_type == ActionEnum.CHOOSE_TARGET
                    and action.focus == [ids["permanent"][creature.id]]
                )
            ):
                return i
        pytest.fail("Casting did not publish the expected choice")

    metrics = DecisionMetrics()
    reply = translate(prompt, setup, choose, metrics, seed=42)
    assert reply.action == "play" and reply.announced is not None
    assert reply.announced.kicked is kicked
    assert reply.announced.x == x
    assert reply.announced.modes == modes
    assert reply.announced.target_groups == (
        [[creature]] if name in ("Abrade", "Burst Lightning") else []
    )
    assert metrics.delegated_payments == int(name == "Arbiter of Woe")


def test_priority_joins_two_activations_on_one_permanent(positions):
    raw = positions["stack"].model_dump()
    name = "Kellan, Planar Trailblazer"
    for card in raw["position"]["cards"]:
        if card["id"] == 68:
            card.update(name=name, color_mask=8, types="Creature", power=2, toughness=1)
    raw["position"]["seats"][1]["mana_pool"] = [8, 8, 8]
    raw["options"] = [
        {
            "kind": "ability",
            "source": {"kind": "card", "id": 68},
            "target": None,
            "name": name,
            "target_groups": [],
            "ability": {
                "kind": "ability",
                "printed": True,
                "trigger_mode": None,
                "cost": {"mana": mana, "tap": False},
                "target_group_count": 0,
            },
        }
        for mana in ("{2}{R}", "{1}{R}")
    ]
    decks = [{card.name: card.count for card in smoke_fdn_deck()} for _ in range(2)]
    decks[1]["Forest"] -= 1
    decks[1][name] = 1
    setup = GameSetup([PlayerConfig("A", decks[0]), PlayerConfig("B", decks[1])])

    def choose(_env, observation, _loss):
        return next(
            i
            for i, action in enumerate(observation.action_space.actions)
            if action.action_type == ActionEnum.PRIORITY_ACTIVATE_ABILITY
            and action.ability_index == 1
        )

    metrics = DecisionMetrics()
    reply = translate(Decision.model_validate(raw), setup, choose, metrics, seed=42)
    assert reply.action == "play" and reply.choices == [0], (reply, metrics)
    assert metrics.agreement.forge_matched == 2


def test_priority_joins_flashback_from_graveyard(positions):
    raw = positions["stack"].model_dump()
    raw["position"]["seats"][1]["hand_size"] -= 1
    raw["position"]["seats"][1]["mana_pool"] = [2, 2, 2]
    for card in raw["position"]["cards"]:
        if card["id"] == 59:
            card.update(name="Think Twice", zone="Graveyard", color_mask=2)
    raw["options"][0].update(
        name="Think Twice", target_groups=[], cast_route="flashback"
    )
    decks = [{card.name: card.count for card in smoke_fdn_deck()} for _ in range(2)]
    decks[1]["Giant Growth"] -= 1
    decks[1]["Think Twice"] = 1
    setup = GameSetup([PlayerConfig("A", decks[0]), PlayerConfig("B", decks[1])])

    def choose(_env, observation, _loss):
        return next(
            i
            for i, action in enumerate(observation.action_space.actions)
            if action.action_type == ActionEnum.PRIORITY_CAST_SPELL
            and action.play_route == 4
        )

    reply = translate(
        Decision.model_validate(raw), setup, choose, DecisionMetrics(), seed=42
    )
    assert reply.action == "play" and reply.choices == [0]


def test_folded_land_copies_covered_by_same_native_offer(positions, setup):
    raw = positions["stack"].model_dump()
    position = raw["position"]
    position.update(active_player=position["viewer"], stack=[])
    for card in position["cards"]:
        if card["zone"] == "Stack":
            card["zone"] = "Graveyard"
    raw["options"] = [
        Option(
            kind="land",
            source=Ref(kind="card", id=card["id"]),
            target=None,
            name=card["name"],
            target_groups=[],
        ).model_dump()
        for card in position["cards"]
        if card["zone"] == "Hand" and card["name"] == "Forest"
    ]

    def land(_env, obs, _loss):
        return next(
            i
            for i, a in enumerate(obs.action_space.actions)
            if a.action_type == ActionEnum.PRIORITY_PLAY_LAND
        )

    metrics = DecisionMetrics()
    reply = translate(Decision.model_validate(raw), setup, land, metrics, seed=42)
    assert reply.action == "play" and len(reply.choices) == 1
    assert metrics.agreement.forge_matched == metrics.agreement.forge_offers == 3
    assert metrics.agreement.native_matched == 1


@pytest.mark.parametrize("method", ["declareAttackers", "declareBlockers"])
def test_bridge_batches_combat_using_original_option_ids(positions, setup, method):
    prompt = positions[method]

    def declare(_env, obs, _loss):
        return next(
            (i for i, a in enumerate(obs.action_space.actions) if a.declared), 0
        )

    metrics = DecisionMetrics()
    assert translate(prompt, setup, declare, metrics, seed=42) == Reply(
        action="select", choices=[0]
    )
    assert metrics.agreement.forge_matched == 1


def test_heuristic_handles_opening_prompt(positions, setup):
    choose = heuristic_seat()
    assert translate(
        positions["opening"],
        setup,
        lambda env, obs, _: choose(env, obs),
        DecisionMetrics(),
        seed=42,
    ).action in ("keep", "mulligan")


def test_london_bottom_orders_choices_for_forge(positions, setup):
    prompt = positions["opening"]
    options = [
        Option(
            kind="card",
            source=Ref(kind="card", id=card.id),
            target=None,
            name=card.name,
            target_groups=[],
        )
        for card in prompt.position.cards
        if card.zone == "Hand"
    ]
    prompt = prompt.model_copy(
        update={
            "method": "tuckCardsViaMulligan",
            "options": options,
            "min": 2,
            "max": 2,
        }
    )
    _, ids, _ = _build_external_position(prompt.model_dump_json(), setup, seed=42)
    menu = {
        ids["card"][option.source.id]: index for index, option in enumerate(options)
    }
    chosen = []

    def select(_env, obs, _loss):
        chosen.append(menu[obs.action_space.actions[0].focus[0]])
        return 0

    reply = translate(prompt, setup, select, DecisionMetrics(), seed=42)
    assert len(chosen) == 2 and chosen[0] != chosen[1]
    assert reply == Reply(action="select", choices=chosen[::-1])


def test_summary_excludes_timeout_scores_and_does_not_claim_unverified_pairing():
    def result(outcome, mirrored):
        return Result(
            type="result",
            outcome=outcome,
            turns=8,
            bridged_decisions=8,
            auto_pass_no_options=3,
            fallbacks=[],
            translation_errors=0,
            delegated_payments=2,
            opening_deal_mirrored=mirrored,
        )

    report = summarize(
        [
            Leg(
                "first",
                42,
                0,
                result("win", None),
                DecisionMetrics(delegated_payments=1),
            ),
            Leg("first", 42, 1, result("timeout_draw", None), DecisionMetrics()),
            Leg("second", 43, 0, result("draw", None), DecisionMetrics()),
            Leg("second", 43, 1, result("loss", False), DecisionMetrics()),
        ],
        elapsed=60,
    )
    assert report["win_rate"] == report["zero_fallback_win_rate"] == 0.5
    assert report["games"]["timeout_draws"] == 1
    assert report["games_per_minute"] == 3
    assert report["delegated_payments"] == 9
    assert report["legs"][0]["delegated_payments"] == 3
    assert not report["pairs_verified_mirrored"] and report["paired_deal_95_ci"] is None
