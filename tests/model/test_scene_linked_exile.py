"""Follow Azula's two exiles from the opponent's choice to the caster's board."""

import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.verify.scene_modes import choose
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
    offer_edges,
    printing,
    relation,
    resolve,
    word,
)


@torch.no_grad()
def test_azula_links_both_exiles_and_casts_the_opponents_creature() -> None:
    azula = "Azula, Cunning Usurper"
    env = priority_root(
        (azula,),
        ("Swamp",) * 2 + ("Island",) + ("Forest",) * 5,
        opponent=("Callous Inspector", "Fire Sages", "Gray Ogre"),
    )
    before = env.decision_observation()
    caster = before.agent.player_index
    ogre = next(
        p for p in before.opponent_permanents if p.characteristics.name == "Gray Ogre"
    )
    edit = managym.GameStateEdit.move_permanent(ogre.id)
    env = env.snapshot().restore(managym.RestoreOptions.exact(game_state_edits=[edit]))
    choose(env, azula)
    resolve(env)
    choose(env, "Target Opponent")
    resolve(env)

    policy = ScenePolicy(32, 4).eval()
    names = definition_names(env)
    for candidates, take, kind in [
        ({"Callous Inspector", "Fire Sages"}, "Fire Sages", "Permanent"),
        ({"Gray Ogre"}, "Gray Ogre", "Card"),
    ]:
        scene = observe(env)
        assert env.current_agent_index() != caster
        assert ask_text(scene)[0] == word("variant", "Effect::ExileLinked")
        assert printing(names, scene, about(scene)) == azula
        assert {
            word("variant", "PlayDuration::WhileControllingSource"),
            word("field", "own_turn_only"),
            word("field", "flash"),
            word("variant", "ManaSpending::AnyType"),
        } <= set(ask_terms(scene))
        assert scene.nodes[about(scene)].kind == word("NodeKind", "Effect")
        for role, viewer in [("MayCast", 0), ("ExileFrom", 1)]:
            (seat,) = [
                a.target
                for a in scene.edges
                if a.source == scene.ask.holder
                and answer(a, "owner" if role == "ExileFrom" else "grantee")
            ]
            assert columns(scene, seat)["is_viewer"] == viewer
        choices = {}
        for offer in offer_edges(scene):
            card = focused_target(offer)
            assert scene.nodes[card].kind == word("NodeKind", "Object")
            if kind == "Card":
                assert (
                    columns(scene, card)["zone"] == int(managym.ZoneEnum.GRAVEYARD) + 1
                )
            assert literal_parts(offer)[0].word is None
            choices[printing(names, scene, card)] = offer.offered
        assert choices.keys() == candidates
        prepared = policy.prepare(scene)
        logits, value = policy(prepared)
        assert (
            logits.shape == (len(candidates),)
            and logits.isfinite().all()
            and value.isfinite()
        )
        env.step(prepared.actions[choices[take]])

    scene = observe(env)
    assert env.current_agent_index() == caster
    sources = [a for a in scene.edges if relation(a, "Source")]
    assert {printing(names, scene, a.source) for a in sources} == {
        "Fire Sages",
        "Gray Ogre",
    }
    for edge in sources:
        assert printing(names, scene, edge.target) == azula
        (grantee,) = [
            a for a in scene.edges if answer(a, "grantee") and a.source == edge.source
        ]
        assert columns(scene, grantee.target)["is_viewer"] == 1
        assert (edge.span.text, edge.span.start, edge.span.end) == (
            grantee.span.text,
            grantee.span.start,
            grantee.span.end,
        )
    (cast,) = [
        o
        for o in offer_edges(scene)
        if literal_parts(o)[0].word == word("variant", "Action::CastSpell")
        and printing(names, scene, o.target) == "Gray Ogre"
    ]
    card = cast.target
    (source,) = [
        edge.target
        for edge in scene.edges
        if edge.source == card and relation(edge, "Source")
    ]
    assert printing(names, scene, source) == azula
    assert columns(scene, card)["zone"] == int(managym.ZoneEnum.EXILE) + 1
    assert literal_parts(cast)[1].word == word("field", "permission")
    assert scene.nodes[card].programs == [literal_parts(cast)[1].text]

    # Removing the exact source ends the permission with both cards still in exile.
    raw = env.decision_observation()
    azula_id = next(
        p.id for p in raw.agent_permanents if p.characteristics.name == azula
    )
    departed = env.snapshot().restore(
        managym.RestoreOptions.exact(
            game_state_edits=[managym.GameStateEdit.move_permanent(azula_id)]
        )
    )
    gone = observe(departed)
    assert not any(relation(a, "Source") for a in gone.edges)
    assert not any(
        literal_parts(o)[0].word == word("variant", "Action::CastSpell")
        for o in offer_edges(gone)
    )
    assert (
        departed.decision_observation().opponent.zone_counts[managym.ZoneEnum.EXILE]
        == 2
    )

    env.step(policy.prepare(scene).actions[cast.offered])
    resolve(env)
    after = env.observation_for_player(caster)
    (stolen,) = [
        p for p in after.agent_permanents if p.characteristics.name == "Gray Ogre"
    ]
    assert (
        stolen.owner_id == after.opponent.id and stolen.controller_id == after.agent.id
    )
    assert after.opponent.zone_counts[managym.ZoneEnum.EXILE] == 1


def test_hama_can_decline_the_graveyard_exile_after_milling() -> None:
    hama = "Hama, the Bloodbender"
    env = priority_root((hama,), ("Island",) * 5, opponent=("Fishing Pole",))
    (pole,) = env.decision_observation().opponent_permanents
    edit = managym.GameStateEdit.move_permanent(pole.id)
    env = env.snapshot().restore(managym.RestoreOptions.exact(game_state_edits=[edit]))
    choose(env, hama)
    resolve(env)
    choose(env, "Target Opponent")
    resolve(env)
    scene = observe(env)
    assert ask_text(scene)[0] == word("variant", "Effect::ExileLinked")
    assert {
        word("variant", "PlayDuration::WhileControllingSource"),
        word("field", "own_turn_only"),
        word("variant", "PlayCost::WaterbendManaValue"),
    } <= set(ask_terms(scene))
    (grantee,) = [a.target for a in scene.edges if answer(a, "grantee")]
    assert columns(scene, grantee)["is_viewer"]
    take = next(o for o in offer_edges(scene) if o.target != o.source)
    decline = next(o for o in offer_edges(scene) if o.target == o.source)
    assert literal_parts(decline)[0].word == word("variant", "Action::Decline")
    for offer, count in [(take, 1), (decline, 0)]:
        branch = env.clone_env()
        branch.step(offer.offered)
        assert (
            branch.decision_observation().opponent.zone_counts[managym.ZoneEnum.EXILE]
            == count
        )
        assert sum(relation(a, "Source") for a in observe(branch).edges) == count
