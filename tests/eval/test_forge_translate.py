"""Use real captured positions to check that choices cross the native/wire seam."""

import json
from pathlib import Path

import pytest

from manabot.eval.forge.decks import smoke_fdn_deck
from manabot.eval.forge.protocol import Decision, Option, Ref, Reply, Result
from manabot.eval.forge.run import Leg, summarize
from manabot.eval.forge.seats import heuristic_seat
from manabot.eval.forge.translate import DecisionMetrics, translate
from managym import ActionEnum, GameSetup, PlayerConfig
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

    def choose(_env, observation):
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

    def choose(_env, observation):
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


def test_ambiguous_cast_is_not_resolved_by_option_order(positions, setup):
    prompt = positions["stack"]
    duplicate = prompt.model_copy(update={"options": prompt.options * 2})

    def cast(_env, obs):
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

    def land(_env, obs):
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

    def declare(_env, obs):
        return next(
            (i for i, a in enumerate(obs.action_space.actions) if a.declared), 0
        )

    metrics = DecisionMetrics()
    assert translate(prompt, setup, declare, metrics, seed=42) == Reply(
        action="select", choices=[0]
    )
    assert metrics.agreement.forge_matched == 1


def test_heuristic_handles_opening_prompt(positions, setup):
    assert translate(
        positions["opening"], setup, heuristic_seat(), DecisionMetrics(), seed=42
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

    def select(_env, obs):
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
            opening_deal_mirrored=mirrored,
        )

    report = summarize(
        [
            Leg("first", 42, 0, result("win", None), DecisionMetrics()),
            Leg("first", 42, 1, result("timeout_draw", None), DecisionMetrics()),
            Leg("second", 43, 0, result("draw", None), DecisionMetrics()),
            Leg("second", 43, 1, result("loss", False), DecisionMetrics()),
        ],
        elapsed=60,
    )
    assert report["win_rate"] == report["zero_fallback_win_rate"] == 0.5
    assert report["games"]["timeout_draws"] == 1
    assert report["games_per_minute"] == 3
    assert not report["pairs_verified_mirrored"] and report["paired_deal_95_ci"] is None
