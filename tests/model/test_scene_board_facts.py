"""Read public board facts at priority, before they shape later offers."""

from manabot.verify.scene_modes import choices, choose
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _Scene, _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_nodes import columns, object_in, printing, resolve, word


def battlefield(env: managym.Env, scene: _Scene, name: str) -> list[int]:
    names = definition_names(env)
    return [
        i
        for i, node in enumerate(scene.nodes)
        if object_in(node, "permanent") and printing(names, scene, i) == name
    ]


def land_plays(scene: _Scene) -> tuple[int, int]:
    players = sorted(
        (columns(scene, i) for i in range(2)), key=lambda row: row["active"]
    )
    return players[1]["lands_played_this_turn"], players[0]["lands_played_this_turn"]


def test_only_playing_a_land_uses_the_turn_allowance() -> None:
    env = priority_root(("Forest", "Shared Roots"), ("Forest",) * 2)
    before = observe(env)
    assert land_plays(before) == (0, 0)
    assert before.nodes[before.turn].programs == [[word("variant", "Rule::Priority")]]

    played = env.clone_env()
    choose(played, "(Forest)")
    assert land_plays(observe(played)) == (1, 0)
    # Compare off-turn priority as well: the allowance belongs to the active player.
    choose(played, "Pass priority")
    after_play = observe(played)
    assert not columns(after_play, 0)["active"]
    assert land_plays(after_play) == (1, 0)

    choose(env, "(Shared Roots)")
    resolve(env)
    choose(env, "(Forest)")
    via_effect = observe(env)
    assert land_plays(via_effect) == (0, 0)
    assert any(
        columns(via_effect, node)["tapped"]
        for node in battlefield(env, via_effect, "Forest")
    )
    assert any(
        label.startswith("Play ") and "Forest" in label for label in choices(env)
    )


def test_summoning_sickness_is_visible_before_combat_offers() -> None:
    env = priority_root(("Gray Ogre",), ("Forest",))
    actor = env.current_agent_index()
    assert actor is not None
    for ready in (False, True):
        branch = env.clone_env()
        branch.scenario_force_battlefield(actor, "Gray Ogre", ready=ready)
        branch.scenario_refresh()
        scene = observe(branch)
        (ogre,) = battlefield(branch, scene, "Gray Ogre")
        assert columns(scene, ogre)["summoning_sick"] == int(not ready)
        assert not any(label.startswith("Attack ") for label in choices(branch))


def test_exhaust_and_earthbending_follow_the_effective_board() -> None:
    land = "Island"
    work = "Bitter Work"
    env = priority_root((land,), (work,) + ("Forest",) * 8)
    choose(env, "(Island)")
    unspent_branch = env.clone_env()

    def effective_words(scene: _Scene, node: int) -> list[tuple[int, int]]:
        (text,) = [
            words
            for words in scene.nodes[node].programs
            if words[0] == word("field", "effective_characteristics")
        ]
        return text

    before = observe(env)
    (untouched,) = battlefield(env, before, land)
    (unspent,) = battlefield(env, before, work)
    assert columns(before, unspent)["exhausted_abilities"] == 0
    creature = word("variant", "CardType::Creature")
    land_type = word("variant", "CardType::Land")
    haste = word("variant", "Keyword::haste")
    original = effective_words(before, untouched)
    assert land_type in original and creature not in original and haste not in original

    choose(env, f"({work})")
    choose(env, f"({land})")
    resolve(env)
    after = observe(env)
    (earthbent,) = battlefield(env, after, land)
    (spent,) = battlefield(env, after, work)
    assert columns(after, spent)["exhausted_abilities"] == 1
    assert columns(after, earthbent)["summoning_sick"] == 0
    assert {land_type, creature, haste}.issubset(effective_words(after, earthbent))
    assert not any(f"({work})" in label for label in choices(env))
    assert not any(label.startswith("Attack ") for label in choices(env))
    for branch, expected in ((unspent_branch, 0), (env, 1)):
        choose(branch, "Pass priority")
        assert not any(f"({work})" in label for label in choices(branch))
        other = observe(branch)
        (enchantment,) = battlefield(branch, other, work)
        assert columns(other, enchantment)["exhausted_abilities"] == expected


def test_epiphany_distinguishes_a_token_from_its_printing_on_the_board() -> None:
    env = priority_root(
        ("Sublime Epiphany",),
        ("Island",) * 6 + ("Gray Ogre",),
        opponent=("Hill Giant",),
    )
    choose(env, "(Sublime Epiphany)")
    choose(env, "mode 3.")
    choose(env, "mode 4.")
    choose(env, "Finish choosing modes")
    choose(env, "(Hill Giant)")
    choose(env, "(Gray Ogre)")
    resolve(env)
    scene = observe(env)
    original, token = sorted(
        (columns(scene, i) for i in battlefield(env, scene, "Gray Ogre")),
        key=lambda row: row["is_token"],
    )
    assert original["is_token"] == 0 and token["is_token"] == 1
    assert original["summoning_sick"] == 0 and token["summoning_sick"] == 1
    assert token["is_copy"] == original["is_copy"] == 0
