"""Score Crashing Wave's native counter placements and play them to resolution."""

import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choose
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_nodes import (
    about,
    ask_terms,
    ask_text,
    columns,
    focused_target,
    literal_parts,
    offer_edges,
    printing,
    word,
)


@torch.no_grad()
def test_crashing_wave_scores_and_places_all_three_stun_counters() -> None:
    env = priority_root(
        ("Crashing Wave",),
        ("Island", "Island", "Gray Ogre", "Raging Goblin"),
        opponent=("Hill Giant", "Wind Drake", "Llanowar Elves", "Craw Wurm", "Island"),
        mana_floats="all",
    )
    actor = env.decision_observation().agent.player_index
    choose(env, "Crashing Wave")
    choose(env, "X = 2")
    choose(env, "(Hill Giant)")
    choose(env, "(Wind Drake)")
    choose(env, "(Gray Ogre)")
    choose(env, "(Raging Goblin)")
    choose(env, "Pay the offered cost")
    choose(env, "Pass priority")
    # The opponent supplies a creature already tapped and a tapped noncreature.
    choose(env, "(Llanowar Elves)")
    choose(env, "(Island)")
    choose(env, "Pass priority")
    choose(env, "Pass priority")

    names = definition_names(env)
    stun = (TOKEN_KINDS["variant"], managym.catalog_token_value("CounterKind::stun"))
    put_this_turn = word("field", "counter_put_this_turn")
    integer = TOKEN_KINDS["integer"]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        policy = ScenePolicy(32, 4, depth=1).eval()

    picks = ("Hill Giant", "Hill Giant", "Llanowar Elves")
    for placed, recipient in enumerate(picks):
        scene = observe(env)
        assert ask_text(scene)[0] == word("variant", "Effect::AddCounters")
        assert printing(names, scene, about(scene)) == "Crashing Wave"
        prompt = ask_terms(scene)
        assert stun in prompt
        assert [w for w in prompt if w[0] == integer] == [(integer, 3 - placed)]

        raw = env.decision_observation()
        assert raw.agent.player_index == actor
        assert any(
            p.tapped
            for p in raw.agent_permanents
            if p.characteristics.name == "Gray Ogre"
        )
        opposing = {p.characteristics.name: p for p in raw.opponent_permanents}
        assert opposing["Island"].tapped and not opposing["Craw Wurm"].tapped

        prepared = policy.prepare(scene)
        logits, value = policy(prepared)
        assert logits.shape == (3,) and logits.isfinite().all() and value.isfinite()
        assert logits.unique().numel() == 3
        assert prepared.actions == tuple(range(len(raw.action_space.actions)))
        actions = {}
        for offer, action in zip(offer_edges(scene), prepared.actions, strict=True):
            focus = focused_target(offer)
            name = printing(names, scene, focus)
            assert columns(scene, focus)["tapped"] == 1
            assert columns(scene, focus)["viewer_controls"] == 0
            counter_words = [
                words
                for words in scene.nodes[focus].programs
                if stun in words and words[0] != put_this_turn
            ]
            placed_fact = [put_this_turn, stun, (TOKEN_KINDS["boolean"], 0)]
            if count := picks[:placed].count(name):
                (counter,) = counter_words
                assert (integer, count) in counter
                assert placed_fact in scene.nodes[focus].programs
            else:
                assert not counter_words
                assert placed_fact not in scene.nodes[focus].programs
            native = raw.action_space.actions[action]
            assert native.action_type == managym.ActionEnum.SELECT_CARD
            assert native.focus == [opposing[name].object_id]
            (operand,) = literal_parts(offer)
            assert operand.word is None
            assert stun in operand.text
            assert [w for w in operand.text if w[0] == integer] == [(integer, 1)]
            actions[name] = action
        assert set(actions) == {"Hill Giant", "Wind Drake", "Llanowar Elves"}

        env.step(actions[recipient])
        after = env.observation_for_player(actor)
        assert {
            p.characteristics.name: p.counters.get("stun", 0)
            for p in after.opponent_permanents
        } == {name: picks[: placed + 1].count(name) for name in opposing}

    assert not after.stack_objects
    assert any(
        c.zone == managym.ZoneEnum.GRAVEYARD
        and c.characteristics.name == "Crashing Wave"
        for c in after.agent_cards
    )
