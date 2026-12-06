"""Score private manifest choices and the special action that turns one up."""

from collections import Counter

import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choices, choose
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_nodes import (
    about,
    answer,
    ask_terms,
    ask_text,
    columns,
    focused_target,
    literal_parts,
    mana_remaining,
    offer_edges,
    printing,
    relation,
    resolve,
    word,
)


@torch.no_grad()
def test_manifest_dread_scores_both_inspected_cards() -> None:
    spell = "Manifest Dread"
    env = priority_root((spell,), ("Forest", "Forest", "Runeclaw Bear"))
    choose(env, f"({spell})")
    resolve(env)
    raw = env.decision_observation()
    chooser = raw.agent.player_index
    opponent = env.observation_for_player(1 - chooser)
    assert not opponent.opponent.known_library
    assert not opponent.action_space.actions

    scene = observe(env)
    names = definition_names(env)
    assert ask_text(scene)[0] == word("variant", "Effect::ManifestDread")
    source = about(scene)
    assert printing(names, scene, source) == spell
    inspected = {
        edge.slot: edge.target
        for edge in scene.edges
        if edge.source == source and answer(edge, "looked")
    }
    assert {rank: scene.nodes[node].definition for rank, node in inspected.items()} == {
        rank: raw.agent.known_library[rank] for rank in range(2)
    }
    assert {printing(names, scene, node) for node in inspected.values()} == {
        spell,
        "Runeclaw Bear",
    }

    policy = ScenePolicy(32, 4).eval()
    prepared = policy.prepare(scene)
    logits, value = policy(prepared)
    assert logits.shape == (2,)
    assert logits.isfinite().all() and value.isfinite()
    assert prepared.actions == (0, 1)
    for action, offer in zip(prepared.actions, offer_edges(scene), strict=True):
        card = focused_target(offer)
        (operand,) = literal_parts(offer)
        assert card == inspected[action]
        assert columns(scene, card)["zone"] == int(managym.ZoneEnum.LIBRARY) + 1
        assert raw.action_space.actions[action].description == (
            f"Manifest {printing(names, scene, card)}"
        )
        assert operand.word is None
        assert operand.text == [
            word("EventWord", "EntersFaceDown"),
            (
                TOKEN_KINDS["variant"],
                managym.catalog_token_value("ZoneType::Graveyard"),
            ),
        ]

        branch = env.clone_env()
        branch.step(action)
        own = observe(branch)
        (own_manifest,) = [
            node for i, node in enumerate(own.nodes) if columns(own, i).get("face_down")
        ]
        assert own_manifest.definition == scene.nodes[card].definition
        choose(branch, "Pass priority")
        assert branch.current_agent_index() == 1 - chooser

        other = observe(branch)
        (manifest,) = [
            i for i in range(len(other.nodes)) if columns(other, i).get("face_down")
        ]
        assert other.nodes[manifest].definition is None
        face = columns(other, manifest)
        assert face["power"] == face["toughness"] == 2
        assert face["viewer_controls"] == 0
        assert not any(answer(edge, "looked") for edge in other.edges)
        graveyard = Counter(
            printing(names, other, i)
            for i in range(len(other.nodes))
            if columns(other, i).get("zone") == int(managym.ZoneEnum.GRAVEYARD) + 1
            for _ in range(int(other.nodes[i].count))
        )
        assert graveyard == Counter(
            [spell, printing(names, scene, inspected[1 - action])]
        )


@torch.no_grad()
def test_turn_face_up_reveals_before_spending_and_keeps_the_permanent() -> None:
    bear = "Runeclaw Bear"
    env = priority_root(
        ("Manifest Dread",),
        ("Forest",) * 3 + ("Plains", "Island", bear),
        mana_floats="all",
    )
    chooser = env.decision_observation().agent.player_index
    for label in ("(Forest)", "(Forest)", "(Manifest Dread)"):
        choose(env, label)
    # Manifest Dread and Runeclaw Bear both cost {1}{G}.
    cast_price = ask_terms(observe(env))
    resolve(env)
    choose(env, f"Manifest {bear}")
    for label in ("(Forest)", "(Plains)", "(Island)"):
        choose(env, label)

    opponent = 1 - chooser
    (hidden,) = [
        row
        for row in env.observation_for_player(opponent).opponent_permanents
        if not row.characteristics.name
    ]
    assert hidden.registry_key == -1
    env.edit_game_state(
        [managym.GameStateEdit.set_counters(hidden.id, "plus_one_plus_one", 1)]
    )

    policy = ScenePolicy(32, 4).eval()
    scene = observe(env)
    names = definition_names(env)
    (turn,) = [
        offer
        for offer in offer_edges(scene)
        if literal_parts(offer)[0].word == word("variant", "Action::TurnFaceUp")
    ]
    assert choices(env)[turn.offered].endswith(f"Turn {bear} face up for {{1}}{{G}}")
    focus = focused_target(turn)
    (price,) = literal_parts(turn)
    assert price.text == cast_price
    assert printing(names, scene, focus) == bear
    assert columns(scene, focus)["face_down"] == 1
    prepared = policy.prepare(scene)
    logits, value = policy(prepared)
    assert logits.shape == (2,) and logits.isfinite().all() and value.isfinite()
    env.step(prepared.actions[turn.offered])

    for prompt in ("ResolutionPayment", "Spend"):
        paying = observe(env)
        assert ask_text(paying)[0] == word(
            "variant",
            "Effect::MayPay"
            if prompt == "ResolutionPayment"
            else "CostComponent::Mana",
        )
        assert mana_remaining(paying) == 0
        occurrence = about(paying)
        assert [word("EventWord", "TurnsFaceUp")] in paying.nodes[occurrence].programs
        (source,) = [
            edge.target
            for edge in paying.edges
            if edge.source == occurrence and relation(edge, "Source")
        ]
        assert printing(names, paying, source) == bear
        assert columns(paying, source)["face_down"] == 1
        shown = next(
            row
            for row in env.observation_for_player(opponent).opponent_permanents
            if row.id == hidden.id
        )
        assert shown.registry_key == paying.nodes[source].definition
        assert not shown.characteristics.name
        assert shown.object_id == hidden.object_id
        assert shown.plus1_counters == 1
        if prompt == "ResolutionPayment":
            choose(env, "Pay the offered cost")

    prepared = policy.prepare(paying)
    logits, value = policy(prepared)
    assert logits.shape == (2,) and logits.isfinite().all() and value.isfinite()
    labels = choices(env)
    assert (
        literal_parts(offer_edges(paying)[0])[0].text
        != literal_parts(offer_edges(paying)[1])[0].text
    )
    for color, remaining in (("W", [0, 1]), ("U", [1, 0])):
        action = next(
            action
            for action in prepared.actions
            if f"Spend {{{color}}}" in labels[action]
        )
        branch = env.clone_env()
        branch.step(action)
        own = branch.observation_for_player(chooser)
        assert list(own.agent.mana) == remaining + [0] * 4
        revealed = next(
            row
            for row in branch.observation_for_player(opponent).opponent_permanents
            if row.id == hidden.id
        )
        assert revealed.characteristics.name == bear
        assert revealed.object_id == hidden.object_id
        assert revealed.plus1_counters == 1
