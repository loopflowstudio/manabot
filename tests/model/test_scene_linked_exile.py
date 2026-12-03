"""Follow Azula's two exiles from the opponent's choice to the caster's board."""

import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choose
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_rows import columns, printing, resolve, word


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
        assert scene.prompt_kind == word("PromptKind", "ExileLinked")
        assert scene.about is not None and printing(names, scene, scene.about) == azula
        assert (
            TOKEN_KINDS["variant"],
            managym.catalog_token_value("LinkedGrant::FlashAnyMana"),
        ) in scene.rows[-1].programs[0]
        assert scene.rows[scene.about].kind == word("RowKind", "Resolving")
        for role, viewer in [("MayCast", 0), ("ExileFrom", 1)]:
            (seat,) = [
                a.target
                for a in scene.arrows
                if a.source == len(scene.rows) - 1 and a.role == word("ArrowRole", role)
            ]
            assert columns(scene, seat)["is_viewer"] == viewer
        choices = {}
        for offer in scene.offers:
            (card,) = offer.focus
            assert scene.rows[card].kind == word("RowKind", kind)
            if kind == "Card":
                assert (
                    columns(scene, card)["zone"] == int(managym.ZoneEnum.GRAVEYARD) + 1
                )
            assert offer.operands[0].role == word("OfferRole", "SelectCard")
            choices[printing(names, scene, card)] = offer.action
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
    sources = [a for a in scene.arrows if a.role == word("ArrowRole", "GrantedBy")]
    assert {printing(names, scene, a.source) for a in sources} == {
        "Fire Sages",
        "Gray Ogre",
    }
    for edge in sources:
        assert printing(names, scene, edge.target) == azula
        (grantee,) = [
            a
            for a in scene.arrows
            if a.role == word("ArrowRole", "MayCast") and a.source == edge.source
        ]
        assert columns(scene, grantee.target)["is_viewer"] == 1
        assert edge.span == grantee.span
    (cast,) = [
        o
        for o in scene.offers
        if o.focus and printing(names, scene, o.focus[0]) == "Gray Ogre"
    ]
    card, source = cast.focus
    assert printing(names, scene, source) == azula
    assert columns(scene, card)["zone"] == int(managym.ZoneEnum.EXILE) + 1
    assert cast.operands[1].role == word("OfferRole", "Permission")
    assert scene.rows[card].programs == [cast.operands[1].program]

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
    assert not any(a.role == word("ArrowRole", "GrantedBy") for a in gone.arrows)
    assert not any(o.operands[0].role == word("OfferRole", "Cast") for o in gone.offers)
    assert (
        departed.decision_observation().opponent.zone_counts[managym.ZoneEnum.EXILE]
        == 2
    )

    env.step(policy.prepare(scene).actions[cast.action])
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
    assert scene.prompt_kind == word("PromptKind", "ExileLinked")
    assert (
        TOKEN_KINDS["variant"],
        managym.catalog_token_value("LinkedGrant::WaterbendManaValue"),
    ) in scene.rows[-1].programs[0]
    (grantee,) = [
        a.target for a in scene.arrows if a.role == word("ArrowRole", "MayCast")
    ]
    assert columns(scene, grantee)["is_viewer"]
    take = next(o for o in scene.offers if o.focus)
    decline = next(o for o in scene.offers if not o.focus)
    assert decline.operands[0].role == word("OfferRole", "Decline")
    for offer, count in [(take, 1), (decline, 0)]:
        branch = env.clone_env()
        branch.step(offer.action)
        assert (
            branch.decision_observation().opponent.zone_counts[managym.ZoneEnum.EXILE]
            == count
        )
        assert (
            sum(
                a.role == word("ArrowRole", "GrantedBy") for a in observe(branch).arrows
            )
            == count
        )
