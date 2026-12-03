"""Play private and revealed hand choices through Scene."""

import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choose, pay
from manabot.verify.text_observation import priority_root, reset_to_first_main
import managym
from managym._managym import _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_nodes import (
    about,
    answer,
    ask_terms,
    ask_text,
    columns,
    literal_parts,
    object_in,
    offer_edges,
    offer_focus,
    printing,
    resolve,
    word,
)


@torch.no_grad()
def test_yuyan_archers_selects_a_card_to_discard_or_declines() -> None:
    archers = "Yuyan Archers"
    hand = ("Gray Ogre", "Hill Giant")
    env = priority_root((archers, *hand), ("Mountain", "Mountain"))
    choose(env, f"({archers})")
    resolve(env)
    resolve(env)
    scene = observe(env)
    names = definition_names(env)
    raw = env.decision_observation()
    seat = raw.agent.player_index
    assert ask_text(scene)[0] == word("variant", "Effect::SelectCards")
    assert printing(names, scene, about(scene)) == archers
    (prompt,) = [ask_terms(scene)]
    assert (
        TOKEN_KINDS["variant"],
        managym.catalog_token_value("ZoneType::Hand"),
    ) in prompt
    (owner,) = [edge for edge in scene.edges if answer(edge, "from")]
    assert (
        owner.source == scene.ask.holder and columns(scene, owner.target)["is_viewer"]
    )
    assert not env.observation_for_player(1 - seat).opponent.known_hand

    policy = ScenePolicy(32, 4).eval()
    position = policy.prepare(scene)
    logits, value = policy(position)
    assert logits.shape == (3,) and logits.isfinite().all() and value.isfinite()

    targets = []
    for offer in offer_edges(scene):
        (operand,) = literal_parts(offer)
        if offer_focus(offer):
            target = printing(names, scene, offer_focus(offer)[0])
            assert operand.word is None
            for token in ("ZoneType::Graveyard", "Effect::DrawCards"):
                assert (
                    TOKEN_KINDS["variant"],
                    managym.catalog_token_value(token),
                ) in operand.text
        else:
            target = None
            assert operand.word == word("variant", "Action::Decline")
            assert (
                TOKEN_KINDS["variant"],
                managym.catalog_token_value("Effect::DrawCards"),
            ) not in operand.text
        targets.append(target)

        branch = env.clone_env()
        branch.step(position.actions[offer.offered])
        own = branch.observation_for_player(seat)
        assert own.agent.zone_counts[managym.ZoneEnum.HAND] == len(hand)
        assert own.agent.zone_counts[managym.ZoneEnum.LIBRARY] == (
            raw.agent.zone_counts[managym.ZoneEnum.LIBRARY] - int(target is not None)
        )
        assert [
            c.characteristics.name
            for c in own.agent_cards
            if c.zone == managym.ZoneEnum.GRAVEYARD
        ] == ([target] if target is not None else [])
    assert set(targets) == {*hand, None}


@torch.no_grad()
def test_dai_li_indoctrination_discards_from_the_revealed_hand() -> None:
    spell = "Dai Li Indoctrination"
    eligible = {"Gray Ogre", "Craw Wurm"}
    hand = ("Gray Ogre", "Craw Wurm", "Swamp", spell)
    env = managym.Env(seed=23, skip_trivial=False)
    deck = dict.fromkeys(hand, 20)
    caster = reset_to_first_main(
        env,
        managym.GameSetup(
            [managym.PlayerConfig(name, deck) for name in ("a", "b")],
            decklists="closed",
        ),
    )
    owner = 1 - caster
    env.scenario_clear_hand(caster)
    env.scenario_force_card_in_hand(caster, spell)
    for _ in range(2):
        env.scenario_force_battlefield(caster, "Swamp", ready=True)
    env.scenario_clear_hand(owner)
    for card in hand:
        env.scenario_force_card_in_hand(owner, card)
    env.scenario_refresh()
    names = definition_names(env)

    choose(env, f"({spell})")
    choose(env, "mode 1.")
    choose(env, "Target Opponent")
    pay(env)
    before = observe(env)
    assert ask_text(before)[0] == word("variant", "Rule::Priority")
    hand_zone = int(managym.ZoneEnum.HAND) + 1
    hidden = [
        node.definition
        for i, node in enumerate(before.nodes)
        if object_in(node, "card")
        and columns(before, i)["zone"] == hand_zone
        and not columns(before, i)["viewer_owns"]
    ]
    known_hand = word("PlayerFact", "KnownHand")
    assert hidden == [None] * len(hand)
    assert not any(
        badge[0] == known_hand for node in before.nodes for badge in node.programs
    )

    for _ in range(2):
        choose(env, "Pass priority")
    assert env.current_agent_index() == caster
    scene = observe(env)
    assert ask_text(scene)[0] == word("variant", "Effect::Discard")
    assert printing(names, scene, about(scene)) == spell
    (owner_edge,) = [edge for edge in scene.edges if answer(edge, "from")]
    assert owner_edge.source == scene.ask.holder
    assert not columns(scene, owner_edge.target)["is_viewer"]
    (prompt,) = [ask_terms(scene)]
    for token in ("ZoneType::Hand", "CardType::Land", "CardType::Sorcery"):
        assert (TOKEN_KINDS["variant"], managym.catalog_token_value(token)) in prompt
    revealed = [
        badge
        for badge in scene.nodes[owner_edge.target].programs
        if badge[0] == known_hand
    ]
    revealed_counts = {
        names[definition]: count for _, (_, count), (_, definition) in revealed
    }
    assert revealed_counts == dict.fromkeys(hand, 1)

    policy = ScenePolicy(32, 4).eval()
    position = policy.prepare(scene)
    logits, value = policy(position)
    assert logits.shape == (2,) and logits.isfinite().all() and value.isfinite()
    discarded = set()
    for offer in offer_edges(scene):
        (card,) = offer_focus(offer)
        (operand,) = literal_parts(offer)
        assert operand.word is None
        assert columns(scene, card)["zone"] == hand_zone
        assert not columns(scene, card)["viewer_owns"]
        name = printing(names, scene, card)
        discarded.add(name)

        branch = env.clone_env()
        branch.step(position.actions[offer.offered])
        after = branch.observation_for_player(owner)
        assert {
            c.characteristics.name
            for c in after.agent_cards
            if c.zone == managym.ZoneEnum.HAND
        } == set(hand) - {name}
        assert [
            c.characteristics.name
            for c in after.agent_cards
            if c.zone == managym.ZoneEnum.GRAVEYARD
        ] == [name]
    assert discarded == eligible


def test_revealing_eye_can_decline_a_revealed_hand_discard() -> None:
    env = priority_root(
        ("Gray Ogre",), ("Concealing Curtains", "Swamp", "Swamp", "Swamp")
    )
    owner = 1 - env.current_agent_index()
    env.scenario_clear_hand(owner)
    for card in ("Gray Ogre", "Swamp"):
        env.scenario_force_card_in_hand(owner, card)
    env.scenario_refresh()

    choose(env, "Activate ability of")
    resolve(env)
    choose(env, "Target Opponent")
    resolve(env)

    scene = observe(env)
    assert ask_text(scene)[0] == word("variant", "Effect::Discard")
    names = definition_names(env)
    library = env.observation_for_player(owner).agent.zone_counts[
        managym.ZoneEnum.LIBRARY
    ]
    roles = set()
    for offer in offer_edges(scene):
        (operand,) = literal_parts(offer)
        roles.add(operand.word)
        discarded = operand.word is None
        if discarded:
            (card,) = offer_focus(offer)
            assert printing(names, scene, card) == "Gray Ogre"
        else:
            assert not offer_focus(offer)
        branch = env.clone_env()
        branch.step(offer.offered)
        after = branch.observation_for_player(owner)
        assert after.agent.zone_counts[managym.ZoneEnum.LIBRARY] == library - discarded
        assert after.agent.zone_counts[managym.ZoneEnum.GRAVEYARD] == discarded
    assert roles == {None, word("variant", "Action::Decline")}
