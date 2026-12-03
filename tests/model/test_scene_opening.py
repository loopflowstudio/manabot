"""Play both sides of a London mulligan through the first priority decision."""

from collections import Counter
from dataclasses import fields

import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.scene.input import SceneInput
from manabot.semantic.learning import TOKEN_KINDS
import managym
from managym._managym import _Scene, _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_nodes import (
    ask_terms,
    ask_text,
    columns,
    literal_parts,
    object_in,
    offer_edges,
    offer_focus,
    word,
)


def opening_game() -> managym.Env:
    env = managym.Env(seed=103, skip_trivial=False)
    deck = {"Leyline Axe": 12, "Quicksilver, Brash Blur": 12}
    env.reset([managym.PlayerConfig(seat, deck) for seat in ("p0", "p1")])
    return env


def known_library(scene: _Scene, seat_row: int) -> dict[int, int]:
    facts = {}
    for row, node in enumerate(scene.nodes):
        if not object_in(node, "card"):
            continue
        data = columns(scene, row)
        if (
            data["zone"] == int(managym.ZoneEnum.LIBRARY) + 1
            and data["viewer_owns"] == (seat_row == 0)
            and data["rank"]
        ):
            assert node.definition is not None and node.count == node.certainty == 1
            assert data["rank"] - 1 not in facts
            facts[data["rank"] - 1] = node.definition
    return facts


@torch.no_grad()
def test_private_bottom_order_and_pregame_entries_reach_first_priority() -> None:
    root = opening_game()
    policy = ScenePolicy(32, 4).eval()
    names = definition_names(root)
    axe, quicksilver = "Leyline Axe", "Quicksilver, Brash Blur"

    def play(
        env: managym.Env,
        seat: int,
        prompt: str,
        role: str,
        card: str | None = None,
        *,
        remaining: int = 0,
    ) -> None:
        assert env.current_agent_index() == seat
        scene = observe(env)
        assert (
            ask_text(scene)[0]
            == {
                "OpeningHand": word("variant", "Rule::Mulligan"),
                "OpeningBottom": word("variant", "LibraryEnd::Bottom"),
                "OpeningEntry": word("variant", "ZoneType::Battlefield"),
            }[prompt]
        )
        assert (
            columns(scene, scene.turn)["turn"]
            == columns(scene, scene.turn)["phase"]
            == columns(scene, scene.turn)["step"]
            == 0
        )
        assert ask_terms(scene) == (
            [(TOKEN_KINDS["integer"], remaining)] if remaining else []
        )
        view = env.observation_for_player(seat)
        assert known_library(scene, 0) == view.agent.known_library
        assert known_library(scene, 1) == view.opponent.known_library == {}
        # Everything in the dealt deck is either on a visible row, known at
        # a rank, or represented once in the remaining pool.
        own_printings: Counter[str] = Counter()
        for row, node in enumerate(scene.nodes):
            if node.definition is not None and columns(scene, row).get("viewer_owns"):
                own_printings[names[node.definition]] += int(node.count)
        assert own_printings == {axe: 12, quicksilver: 12}
        prepared = policy.prepare(scene)
        logits, value = policy(prepared)
        assert logits.shape == (env.action_count(),)
        assert logits.isfinite().all() and value.isfinite()
        matching = []
        for index, offer in enumerate(offer_edges(scene)):
            name = None
            if offer_focus(offer):
                (target,) = offer_focus(offer)
                assert columns(scene, target)["viewer_owns"]
                assert columns(scene, target)["zone"] == int(managym.ZoneEnum.HAND) + 1
                name = names[scene.nodes[target].definition]
            if (
                literal_parts(offer)[0].word
                == {
                    "Mulligan": word("variant", "Rule::Mulligan"),
                    "KeepHand": word("field", "kept"),
                    "BottomCard": word("variant", "LibraryEnd::Bottom"),
                    "BeginOnBattlefield": word("variant", "ZoneType::Battlefield"),
                    "Finish": word("variant", "Action::Decline"),
                }[role]
                and name == card
            ):
                matching.append(index)
        (selected,) = matching
        env.step(prepared.actions[selected])

    for seat in (0, 1):
        play(root, seat, "OpeningHand", "Mulligan")
    for seat in (0, 1):
        play(root, seat, "OpeningBottom", "BottomCard", axe, remaining=1)
    for seat in (0, 1):
        play(root, seat, "OpeningHand", "Mulligan")
    private_inputs = []
    opponent_inputs = []
    for bottom in ((axe, quicksilver), (quicksilver, axe)):
        env = root.clone_env()
        for rank, card in enumerate(bottom):
            play(env, 0, "OpeningBottom", "BottomCard", card, remaining=2 - rank)
        opponent_inputs.append(policy.prepare(observe(env)))
        for rank, card in enumerate((axe, quicksilver)):
            play(env, 1, "OpeningBottom", "BottomCard", card, remaining=2 - rank)
        scene = observe(env)
        for player in (0, 1):
            assert columns(scene, player)["mulligans"] == 2
            assert columns(scene, player)["kept_opening_hand"] == 0
        assert [
            names[card]
            for _, card in sorted(known_library(scene, 0).items(), reverse=True)
        ] == list(bottom)
        private_inputs.append(scene)
        play(env, 0, "OpeningHand", "KeepHand")
        assert columns(observe(env), 1)["kept_opening_hand"] == 1
        play(env, 1, "OpeningHand", "KeepHand")
        for seat, card in enumerate((axe, quicksilver)):
            play(env, seat, "OpeningEntry", "BeginOnBattlefield", card)
            play(env, seat, "OpeningEntry", "Finish")
        scene = observe(env)
        assert ask_text(scene)[0] == word("variant", "Rule::Priority")
        assert columns(scene, scene.turn)["turn"] == 1
        assert {
            names[row.definition] for row in scene.nodes if object_in(row, "permanent")
        } == {axe, quicksilver}
        assert len(known_library(scene, 0)) == 2 and not known_library(scene, 1)

    for field in fields(SceneInput):
        torch.testing.assert_close(*(getattr(p, field.name) for p in opponent_inputs))
    left, right = policy.prepare_many(private_inputs)
    programs = policy.encode_programs(left.programs)
    assert not torch.equal(
        policy.encode_nodes(left, programs), policy.encode_nodes(right, programs)
    )
