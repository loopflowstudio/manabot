"""Score live activation offers and follow native ability payment."""

import pytest
import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choices, choose
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _Scene, _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_nodes import about, columns, printing, resolve, word


@pytest.fixture(scope="module")
def activation_policy() -> ScenePolicy:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        return ScenePolicy(32, 4).eval()


@torch.no_grad()
def tap_offers(
    policy: ScenePolicy,
    scene: _Scene,
    names: dict[int, str],
    remaining: int,
) -> dict[str, int]:
    assert scene.prompt_kind == word("PromptKind", "TapCost")
    (terms,) = scene.nodes[-1].programs
    assert [value for kind, value in terms if kind == TOKEN_KINDS["integer"]] == [
        remaining
    ]
    prepared = policy.prepare(scene)
    logits, value = policy(prepared)
    assert logits.shape == (len(scene.offers),)
    assert logits.isfinite().all() and value.isfinite()
    assert logits.unique().numel() == len(scene.offers)
    offers = {}
    for offer in scene.offers:
        (permanent,) = offer.focus
        (tap,) = offer.operands
        assert tap.role == word("OfferRole", "Tap")
        offers[printing(names, scene, permanent)] = prepared.actions[offer.action]
    return offers


def cost_taps(names: dict[int, str], scene: _Scene) -> set[str]:
    subject = about(scene)
    return {
        printing(names, scene, edge.target)
        for edge in scene.edges
        if edge.source == subject and edge.role == word("EdgeRole", "TappedForCost")
    }


@torch.no_grad()
def test_katara_announces_each_payable_x_and_resolves_at_that_size(
    activation_policy: ScenePolicy,
) -> None:
    katara = "Katara, Water Tribe's Hope"
    payers = ("Gray Ogre", "Hill Giant", katara)
    env = priority_root((), payers, opponent=("Craw Wurm",))
    caster = env.decision_observation().agent.player_index
    names = definition_names(env)
    priority = observe(env)
    activated = choose(env, f"({katara})")
    scene = observe(env)
    assert scene.prompt_kind == word("PromptKind", "AnnounceX")
    subject = about(scene)
    assert scene.nodes[subject].kind == word("NodeKind", "Ability")
    assert columns(scene, subject)["stack_depth"] == 0
    (source,) = [
        edge.target
        for edge in scene.edges
        if edge.source == subject and edge.role == word("EdgeRole", "Source")
    ]
    assert scene.nodes[source].kind == word("NodeKind", "Permanent")
    assert printing(names, scene, source) == katara
    (terms,) = scene.nodes[subject].programs
    assert terms == priority.offers[activated].operands[0].program

    native = env.decision_observation().action_space.actions
    assert [action.mode_index for action in native] == [1, 2, 3]
    prepared = activation_policy.prepare(scene)
    logits, value = activation_policy(prepared)
    assert logits.shape == (3,)
    assert logits.isfinite().all() and logits.unique().numel() == 3
    assert value.isfinite()
    for offer, x in zip(scene.offers, [1, 2, 3], strict=True):
        (amount,) = offer.operands
        assert amount.role == word("OfferRole", "X")
        assert amount.program == [(TOKEN_KINDS["integer"], x)]
        branch = env.clone_env()
        branch.step(prepared.actions[offer.action])
        payment = observe(branch)
        assert columns(payment, about(payment))["x"] == x
        for payer in payers[:x]:
            choose(branch, f"({payer})")
        stacked = observe(branch)
        assert columns(stacked, about(stacked))["x"] == x
        resolve(branch)
        board = branch.observation_for_player(caster)
        assert {
            (
                p.characteristics.name,
                p.characteristics.power,
                p.characteristics.toughness,
            )
            for p in board.agent_permanents
        } == {(name, x, x) for name in payers}
        assert {
            p.characteristics.name for p in board.agent_permanents if p.tapped
        } == set(payers[:x])
        (opponent,) = board.opponent_permanents
        assert (opponent.characteristics.power, opponent.characteristics.toughness) == (
            6,
            4,
        )


def test_rioter_taps_an_ally_and_exiles_the_announced_target(
    activation_policy: ScenePolicy,
) -> None:
    rioter, ally, ogre = "Boiling Rock Rioter", "Suki, Courageous Rescuer", "Gray Ogre"
    env = priority_root((), (rioter, ally, ogre))
    before = env.decision_observation()
    actor = before.agent.player_index
    (target,) = [
        p.id for p in before.agent_permanents if p.characteristics.name == ogre
    ]
    env.edit_game_state([managym.GameStateEdit.move_permanent(target)])
    choose(env, f"({rioter})")
    choose(env, ogre)

    scene = observe(env)
    names = definition_names(env)
    subject = about(scene)
    assert printing(names, scene, subject) == rioter
    (bound,) = [
        edge.target
        for edge in scene.edges
        if edge.source == subject and edge.role == word("EdgeRole", "Target")
    ]
    assert printing(names, scene, bound) == ogre
    assert columns(scene, bound)["zone"] == int(managym.ZoneEnum.GRAVEYARD) + 1
    offers = tap_offers(activation_policy, scene, names, 1)
    assert offers.keys() == {rioter, ally}

    for payer, action in offers.items():
        branch = env.clone_env()
        branch.step(action)
        stacked = observe(branch)
        assert columns(stacked, about(stacked))["stack_depth"] == 1
        assert cost_taps(names, stacked) == {payer}
        resolve(branch)
        after = branch.observation_for_player(actor)
        assert {p.characteristics.name for p in after.agent_permanents if p.tapped} == {
            payer
        }
        assert any(
            card.characteristics.name == ogre and card.zone == managym.ZoneEnum.EXILE
            for card in after.agent_cards
        )
        resolved = observe(branch)
        assert any(
            e.role == word("EdgeRole", "Holds")
            and printing(names, resolved, e.source) == rioter
            and printing(names, resolved, e.target) == ogre
            for e in resolved.edges
        )


def test_harmonized_trio_keeps_paid_taps_and_prepares_brainstorm(
    activation_policy: ScenePolicy,
) -> None:
    trio = "Harmonized Trio"
    creatures = {"Gray Ogre", "Hill Giant", "Llanowar Elves"}
    env = priority_root(
        (), (trio, *sorted(creatures), "Island"), opponent=("Strix Lookout",)
    )
    choose(env, f"({trio})")
    scene = observe(env)
    names = definition_names(env)
    assert printing(names, scene, about(scene)) == trio
    assert not cost_taps(names, scene)
    first = tap_offers(activation_policy, scene, names, 2)
    assert first.keys() == creatures

    for payer, action in first.items():
        branch = env.clone_env()
        branch.step(action)
        scene = observe(branch)
        assert cost_taps(names, scene) == {payer}
        second = tap_offers(activation_policy, scene, names, 1)
        assert second.keys() == creatures - {payer}
        for other, action in second.items():
            paid = branch.clone_env()
            paid.step(action)
            stacked = observe(paid)
            assert columns(stacked, about(stacked))["stack_depth"] == 1
            assert cost_taps(names, stacked) == {payer, other, trio}
            resolve(paid)
            assert any("Brainstorm" in label for label in choices(paid))
            prepared = observe(paid)
            (cast,) = [
                offer
                for offer in prepared.offers
                if offer.operands[0].role == word("OfferRole", "CastPrepared")
            ]
            assert any(
                e.source == cast.focus[0]
                and e.role == word("EdgeRole", "PreparedBy")
                and printing(names, prepared, e.target) == trio
                for e in prepared.edges
            )


def check_discard_receipt(
    scene: _Scene, names: dict[int, str], subject_name: str, card_name: str
) -> None:
    subject = about(scene)
    assert printing(names, scene, subject) == subject_name
    (paid,) = [
        edge.target
        for edge in scene.edges
        if edge.source == subject and edge.role == word("EdgeRole", "DiscardedForCost")
    ]
    assert printing(names, scene, paid) == card_name
    assert columns(scene, paid)["zone"] == int(managym.ZoneEnum.GRAVEYARD) + 1


@pytest.mark.parametrize(
    ("name", "legendary_only"),
    [("Professor Zei, Anthropologist", False), ("Solitary Cell", True)],
)
@torch.no_grad()
def test_discard_activation_pays_before_drawing(
    activation_policy: ScenePolicy, name: str, legendary_only: bool
) -> None:
    legends = {"Mabel, Valley Hero", "Aang, Swift Savior"}
    hand = (*sorted(legends), "Gray Ogre")
    lands = ("Mountain", "Island") if legendary_only else ()
    env = priority_root(hand, (name, *lands), mana_floats="all")
    actor = env.decision_observation().agent.player_index
    if legendary_only:
        choose(env, "(Mountain)")
    choose(env, f"({name})")

    scene = observe(env)
    names = definition_names(env)
    subject = about(scene)
    assert printing(names, scene, subject) == name
    assert columns(scene, subject)["stack_depth"] == 0
    assert scene.prompt_kind == word("PromptKind", "DiscardCost")
    (terms,) = scene.nodes[-1].programs
    assert (TOKEN_KINDS["integer"], 1) in terms
    assert (
        TOKEN_KINDS["variant"],
        managym.catalog_token_value("ZoneType::Hand"),
    ) in terms
    legend_filter = (TOKEN_KINDS["text"], managym.catalog_token_value("legendary"))
    assert (legend_filter in terms) == legendary_only

    prepared = activation_policy.prepare(scene)
    logits, value = activation_policy(prepared)
    assert logits.shape == (env.action_count(),)
    assert logits.isfinite().all() and value.isfinite()
    assert logits.unique().numel() == env.action_count()
    picked = set()
    for offer in scene.offers:
        (row,) = offer.focus
        (operand,) = offer.operands
        assert operand.role == word("OfferRole", "SelectCard")
        assert columns(scene, row)["zone"] == int(managym.ZoneEnum.HAND) + 1
        card = printing(names, scene, row)
        picked.add(card)
        branch = env.clone_env()
        branch.step(prepared.actions[offer.action])
        assert (
            branch.observation_for_player(actor).agent.zone_counts[
                managym.ZoneEnum.HAND
            ]
            == 2
        )
        if legendary_only:
            paying = observe(branch)
            assert paying.prompt_kind == word("PromptKind", "PayMana")
            assert paying.nodes[about(paying)].programs == scene.nodes[subject].programs
            check_discard_receipt(paying, names, name, card)
            choose(branch, "(Island)")
            spending = observe(branch)
            assert spending.prompt_kind == word("PromptKind", "Spend")
            check_discard_receipt(spending, names, name, card)
            position = activation_policy.prepare(spending)
            spend_logits, _ = activation_policy(position)
            assert spend_logits.shape == (2,) and spend_logits.isfinite().all()
            branch.step(position.actions[int(spend_logits.argmax())])

        stacked = observe(branch)
        assert columns(stacked, about(stacked))["stack_depth"] == 1
        check_discard_receipt(stacked, names, name, card)
        before_draw = branch.observation_for_player(actor)
        assert before_draw.agent.zone_counts[managym.ZoneEnum.HAND] == 2
        assert next(
            p for p in before_draw.agent_permanents if p.characteristics.name == name
        ).tapped
        resolve(branch)
        after = branch.observation_for_player(actor)
        assert after.agent.zone_counts[managym.ZoneEnum.HAND] == 3
        assert not after.stack_objects
    assert picked == (legends if legendary_only else set(hand))


@torch.no_grad()
def test_discarded_card_stays_linked_to_thrill_of_possibility(
    activation_policy: ScenePolicy,
) -> None:
    spell, card = "Thrill of Possibility", "Gray Ogre"
    env = priority_root((spell, card, "Island"), ("Mountain", "Plains"))
    actor = env.decision_observation().agent.player_index
    names = definition_names(env)
    choose(env, spell)
    discard = observe(env)
    assert discard.prompt_kind == word("PromptKind", "DiscardCost")
    assert printing(names, discard, about(discard)) == spell
    position = activation_policy.prepare(discard)
    logits, value = activation_policy(position)
    assert logits.shape == (2,) and logits.isfinite().all() and value.isfinite()
    pick = next(
        o for o in discard.offers if printing(names, discard, o.focus[0]) == card
    )
    env.step(position.actions[pick.action])
    stacked = observe(env)
    assert columns(stacked, about(stacked))["stack_depth"] == 1
    check_discard_receipt(stacked, names, spell, card)
    assert (
        env.observation_for_player(actor).agent.zone_counts[managym.ZoneEnum.HAND] == 1
    )
    choose(env, "Pass priority")
    assert env.current_agent_index() == 1 - actor
    check_discard_receipt(observe(env), names, spell, card)
    choose(env, "Pass priority")
    assert (
        env.observation_for_player(actor).agent.zone_counts[managym.ZoneEnum.HAND] == 3
    )


@torch.no_grad()
def test_clue_uses_its_printed_program_and_pays_before_drawing() -> None:
    env = priority_root(("Forecasting Fortune Teller",), ("Island",) * 4)
    choose(env, "Forecasting Fortune Teller")
    resolve(env)
    resolve(env)
    scene = observe(env)
    activate, passed = scene.offers
    assert activate.operands[0].role == word("OfferRole", "Activate")
    assert passed.operands[0].role == word("OfferRole", "Pass")
    (source,) = activate.focus
    clue = scene.nodes[source].definition
    assert clue is not None and definition_names(env)[clue] == "Clue Token"
    policy = ScenePolicy(32, 4).eval()
    _, printed = policy.vocabulary.printed[clue]
    assert tuple(activate.operands[0].program) == printed
    position = policy.prepare(scene)
    assert (
        position.offer_text[activate.action]
        in position.node_text[position.text_node == source]
    )
    logits, value = policy(position)
    assert logits.shape == (2,) and logits.isfinite().all() and value.isfinite()

    before = env.decision_observation()
    seat = before.agent.player_index
    hand = before.agent.zone_counts[managym.ZoneEnum.HAND]
    env.step(position.actions[activate.action])
    paid = env.observation_for_player(seat)
    assert paid.agent.zone_counts[managym.ZoneEnum.HAND] == hand
    assert all(p.registry_key != clue for p in paid.agent_permanents)
    assert sum(p.tapped for p in paid.agent_permanents) == 2 + sum(
        p.tapped for p in before.agent_permanents
    )
    stacked = observe(env)

    ability = stacked.nodes[about(stacked)]
    assert ability.kind == word("NodeKind", "Ability") and ability.definition == clue
    (body,) = ability.programs
    assert any(printed[i : i + len(body)] == tuple(body) for i in range(len(printed)))
    resolve(env)
    after = env.observation_for_player(seat)
    assert after.agent.zone_counts[managym.ZoneEnum.HAND] == hand + 1
    assert after.agent.zone_counts[managym.ZoneEnum.GRAVEYARD] == 0


def test_granted_activation_focuses_both_permanents_it_taps() -> None:
    env = priority_root((), ("Gray Ogre", "Fishing Pole") + ("Forest",) * 3)
    choose(env, "(Fishing Pole)")
    choose(env, "(Gray Ogre)")
    resolve(env)
    actor = env.decision_observation().agent.player_index
    scene = observe(env)
    names = definition_names(env)
    (offer,) = (
        o for o in scene.offers if o.operands[0].role == word("OfferRole", "Activate")
    )
    assert [printing(names, scene, row) for row in offer.focus] == [
        "Gray Ogre",
        "Fishing Pole",
    ]
    env.step(offer.action)
    resolve(env)
    permanents = env.observation_for_player(actor).agent_permanents
    assert all(p.tapped for p in permanents)
    (pole,) = (p for p in permanents if p.characteristics.name == "Fishing Pole")
    assert pole.counters["bait"] == 1


@torch.no_grad()
def test_canyon_crawler_swampcycling_pays_and_offers_its_search() -> None:
    crawler = "Canyon Crawler"
    env = priority_root((crawler,), ("Mountain", "Mountain"), opponent=("Swamp",))
    before = env.decision_observation()
    seat = before.agent.player_index
    scene = observe(env)
    names = definition_names(env)
    (activate,) = [
        offer
        for offer in scene.offers
        if offer.operands[0].role == word("OfferRole", "Activate")
    ]
    (source,) = activate.focus
    assert printing(names, scene, source) == crawler
    assert columns(scene, source)["zone"] == int(managym.ZoneEnum.HAND) + 1
    definition = scene.nodes[source].definition
    assert definition is not None
    policy = ScenePolicy(32, 4).eval()
    assert tuple(activate.operands[0].program) in policy.vocabulary.printed[definition]
    position = policy.prepare(scene)
    assert (
        position.offer_text[activate.action]
        in position.node_text[position.text_node == source]
    )
    logits, value = policy(position)
    assert (
        logits.shape == (env.action_count(),)
        and logits.isfinite().all()
        and value.isfinite()
    )

    env.step(position.actions[activate.action])
    resolve(env)
    search = observe(env)
    assert search.prompt_kind == word("PromptKind", "SearchLibrary")
    assert printing(names, search, about(search)) == crawler
    raw = env.decision_observation()
    assert raw.agent.zone_counts[managym.ZoneEnum.HAND] == 0
    assert all(p.tapped for p in raw.agent_permanents)
    assert [
        c.characteristics.name
        for c in raw.agent_cards
        if c.zone == managym.ZoneEnum.GRAVEYARD
    ] == [crawler]
    assert {printing(names, search, o.focus[0]) for o in search.offers if o.focus} == {
        "Swamp"
    }
    pick = next(o for o in search.offers if o.focus)
    (decline,) = [o for o in search.offers if not o.focus]
    swamp = search.nodes[pick.focus[0]].definition
    assert swamp is not None
    position = policy.prepare(search)
    logits, value = policy(position)
    assert (
        logits.shape == (env.action_count(),)
        and logits.isfinite().all()
        and value.isfinite()
    )
    for offer, found in ((pick, 1), (decline, 0)):
        branch = env.clone_env()
        branch.step(position.actions[offer.action])
        own = branch.observation_for_player(seat)
        other = branch.observation_for_player(1 - seat)
        assert own.agent.zone_counts[managym.ZoneEnum.HAND] == found
        assert other.opponent.known_hand.get(swamp, 0) == found
        assert not own.stack_objects


@torch.no_grad()
def test_kaito_binds_the_optional_target_then_draws_and_discards() -> None:
    kaito = "Kaito, Cunning Infiltrator"
    creatures = ("Strix Lookout", "Elementalist Adept")
    env = priority_root(("Mountain", "Forest"), (kaito, *creatures))
    choose(env, "[+1]")
    scene = observe(env)
    names = definition_names(env)
    assert scene.prompt_kind == word("PromptKind", "Target")
    assert printing(names, scene, about(scene)) == kaito
    (source,) = [
        edge.target
        for edge in scene.edges
        if edge.source == about(scene) and edge.role == word("EdgeRole", "Source")
    ]
    assert scene.nodes[source].kind == word("NodeKind", "Permanent")
    assert printing(names, scene, source) == kaito
    body = scene.nodes[about(scene)].programs[0]
    assert scene.nodes[-1].programs == [body]
    policy = ScenePolicy(32, 4).eval()
    position = policy.prepare(scene)
    logits, value = policy(position)
    assert logits.shape == (3,) and logits.isfinite().all() and value.isfinite()
    targets = []
    for offer in scene.offers:
        if offer.focus:
            assert offer.operands[0].role == word("OfferRole", "Target")
            target = printing(names, scene, offer.focus[0])
        else:
            assert offer.operands[0].role == word("OfferRole", "Finish")
            target = None
        targets.append(target)
        branch = env.clone_env()
        branch.step(position.actions[offer.action])
        stacked = observe(branch)

        bound = [
            edge
            for edge in stacked.edges
            if edge.source == about(stacked) and edge.role == word("EdgeRole", "Target")
        ]
        assert [printing(names, stacked, e.target) for e in bound] == (
            [target] if target else []
        )
        for edge in bound:
            assert edge.span == (0, len(body)) and edge.operand == 0
        resolve(branch)
        discard = observe(branch)
        assert discard.prompt_kind == word("PromptKind", "Discard")
        raw = branch.decision_observation()
        assert raw.agent.zone_counts[managym.ZoneEnum.HAND] == 3
        assert [
            p.characteristics.name
            for p in raw.agent_permanents
            if p.cant_be_blocked_this_turn
        ] == ([target] if target else [])
        affected = [
            edge for edge in discard.edges if edge.role == word("EdgeRole", "Affects")
        ]
        assert [printing(names, discard, edge.target) for edge in affected] == (
            [target] if target else []
        )
        for edge in affected:
            assert discard.nodes[edge.source].kind == word("NodeKind", "Effect")
            assert printing(names, discard, edge.source) == kaito
            (effect,) = discard.nodes[edge.source].programs
            for token in ("Modification::CantBeBlocked", "EffectDuration::EndOfTurn"):
                assert (
                    TOKEN_KINDS["variant"],
                    managym.catalog_token_value(token),
                ) in effect
        selected = next(
            o
            for o in discard.offers
            if printing(names, discard, o.focus[0]) == "Mountain"
        )
        assert selected.operands[0].role == word("OfferRole", "SelectCard")
        branch.step(policy.prepare(discard).actions[selected.action])
        after = branch.observation_for_player(raw.agent.player_index)
        assert after.agent.zone_counts[managym.ZoneEnum.HAND] == 2
        assert [
            c.characteristics.name
            for c in after.agent_cards
            if c.zone == managym.ZoneEnum.GRAVEYARD
        ] == ["Mountain"]
    assert set(targets) == {*creatures, None}
