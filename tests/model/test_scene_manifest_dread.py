"""Score both private Manifest Dread offers and inspect the committed board."""

from collections import Counter

import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choose
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_nodes import about, columns, printing, resolve, word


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
    assert scene.prompt_kind == word("PromptKind", "ManifestDread")
    source = about(scene)
    assert printing(names, scene, source) == spell
    inspected = {
        edge.operand: edge.target
        for edge in scene.edges
        if edge.source == source and edge.role == word("EdgeRole", "Inspected")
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
    for action, offer in zip(prepared.actions, scene.offers, strict=True):
        (card,) = offer.focus
        (operand,) = offer.operands
        assert card == inspected[action]
        assert columns(scene, card)["zone"] == int(managym.ZoneEnum.LIBRARY) + 1
        assert raw.action_space.actions[action].description == (
            f"Manifest {printing(names, scene, card)}"
        )
        assert operand.role == word("OfferRole", "SelectCard")
        assert operand.program == [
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
        assert not any(
            edge.role == word("EdgeRole", "Inspected") for edge in other.edges
        )
        graveyard = Counter(
            printing(names, other, i)
            for i in range(len(other.nodes))
            if columns(other, i).get("zone") == int(managym.ZoneEnum.GRAVEYARD) + 1
        )
        assert graveyard == Counter(
            [spell, printing(names, scene, inspected[1 - action])]
        )
