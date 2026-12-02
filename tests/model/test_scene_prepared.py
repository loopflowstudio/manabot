"""The prepared spell belongs to its exact source until cast. Codie copies its face."""

from dataclasses import replace

import pytest
import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choices, choose, pay
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _Scene, _scene as observe
from tests.fixtures.scene_rows import columns, read_priority, resolve, word


def spells(scene: _Scene) -> list[int]:
    return [
        i for i, row in enumerate(scene.rows) if row.kind == word("RowKind", "Spell")
    ]


def test_soul_tether_links_its_preparer_then_resolves_twice() -> None:
    creatures = ("Konstrari Improviser", "Heartwood Crafter")
    env = priority_root(
        (*creatures, "Counterspell"),
        ("Codie, Ravenous Codex", "Forest") + ("Mountain",) * 6 + ("Island",) * 2,
    )
    for creature in creatures:
        choose(env, f"({creature})")
        resolve(env)

    scene = observe(env)
    labels = choices(env)
    offers = [
        o
        for o in scene.offers
        if o.operands[0].role == word("OfferRole", "CastPrepared")
    ]
    links = {
        a.source: a.target
        for a in scene.arrows
        if a.role == word("ArrowRole", "PreparedBy")
    }
    assert len(offers) == len(links) == len(set(links.values())) == 2
    for offer in offers:
        (exile,) = offer.focus
        source = links[exile]
        assert columns(scene, exile)["zone"] == int(managym.ZoneEnum.EXILE) + 1
        assert scene.rows[source].kind == word("RowKind", "Permanent")
        assert scene.rows[source].definition == scene.rows[exile].definition
        assert scene.rows[exile].programs == [offer.operands[0].program]
    cast, kept = (
        next(o for o in offers if f"from {creature}" in labels[o.action])
        for creature in creatures
    )
    body = cast.operands[0].program
    assert body == kept.operands[0].program
    kept_printing = scene.rows[kept.focus[0]].definition
    env.step(cast.action)
    resolve(env)  # Pay for the cast, then resolve Codie's trigger.
    for _ in range(2):
        scene = observe(env)
        copy, original = spells(scene)
        assert scene.about == copy
        (link,) = [a for a in scene.arrows if a.role == word("ArrowRole", "PreparedBy")]
        assert scene.rows[link.target].definition == kept_printing
        assert [columns(scene, i)["stack_depth"] for i in (copy, original)] == [1, 2]
        assert [columns(scene, i)["from_prepared"] for i in (copy, original)] == [0, 1]
        assert all(columns(scene, i)["is_copy"] for i in (copy, original))
        assert scene.rows[copy].programs == scene.rows[original].programs == [body]
        choose(env, "Pass priority")
    scene = observe(env)
    (original,) = spells(scene)
    assert scene.about == original and columns(scene, original)["from_prepared"]
    resolve(env)
    viewer = env.current_agent_index()
    assert viewer is not None
    permanents = env.observation_for_player(viewer).agent_permanents
    tokens = [p for p in permanents if p.characteristics.name == "Heartwood Token"]
    assert len(tokens) == 2
    assert [value for kind, value in body if kind == TOKEN_KINDS["definition_ref"]] == [
        tokens[0].registry_key
    ]


def test_announced_prepared_spell_asks_for_its_own_target() -> None:
    env = priority_root(("Hallway Heckler",), ("Mountain",) * 7)
    choose(env, "(Hallway Heckler)")
    resolve(env)
    before = observe(env)
    cast = choose(env, "(Vicious Verse)")
    body = before.offers[cast].operands[0].program
    choosing = observe(env)
    assert choosing.about is not None and choosing.rows[choosing.about].programs == [
        body
    ]
    assert columns(choosing, choosing.about)["from_prepared"]
    assert choosing.rows[-1].programs == [body]
    target = choose(env, "Target Opponent")
    pay(env)
    stacked = observe(env)
    (arrow,) = stacked.arrows
    assert (
        arrow.source == stacked.about
        and stacked.rows[arrow.source].programs[0][slice(*arrow.span)] == body
    )
    assert arrow.target == choosing.offers[target].focus[0]
    resolve(env)
    assert columns(observe(env), 1)["life"] == 19


@pytest.fixture(scope="module")
def copy_pair() -> tuple[_Scene, _Scene]:
    # Leave one of each inset in exile in both branches. Their programs are
    # then packed identically even when we blank the stack copy's text gather.
    creatures = ("Konstrari Improviser", "Fatehold Chronologist") * 2
    env = priority_root(
        creatures + ("Counterspell",) * 3 + ("Opt",),
        ("Codie, Ravenous Codex",) + ("Island",) * 19 + ("Mountain",) * 7,
        opponent=("Island", "Island"),
    )
    actor = env.current_agent_index()
    assert actor is not None
    env.scenario_clear_hand(1 - actor)
    env.scenario_force_card_in_hand(1 - actor, "Counterspell")
    env.scenario_refresh()
    for creature in creatures:
        choose(env, f"({creature})")
        resolve(env)
    pair = []
    for order in [("Peer Review", "Soul Tether"), ("Soul Tether", "Peer Review")]:
        branch = env.clone_env()
        for spell in order:
            choose(branch, f"({spell})")
            pay(branch)
            # Remove the original before Codie resolves. The copy still owns
            # the departed spell's program. Counter only the first copy.
            choose(branch, "(Counterspell)")
            choose(branch, f"({spell})")
            resolve(branch)
            resolve(branch)
            if spell == order[0]:
                choose(branch, "(Counterspell)")
                choose(branch, f"({spell})")
                resolve(branch)
        choose(branch, "(Opt)")
        pay(branch)
        choose(branch, "Pass priority")
        assert [s.split()[0] for s in choices(branch)] == ["Cast", "Pass"]
        assert "(Counterspell)" in choices(branch)[0]
        scene = observe(branch)
        top, copy = spells(scene)
        assert scene.about == top and columns(scene, top)["is_copy"] == 0
        assert (
            columns(scene, copy)["is_copy"]
            and not columns(scene, copy)["from_prepared"]
        )
        pair.append(scene)
    left, right = pair
    _, occurrence = spells(left)
    for i, (a, b) in enumerate(zip(left.rows, right.rows, strict=True)):
        assert (a.kind, a.values) == (b.kind, b.values)
        if i == occurrence:
            assert a.programs != b.programs
        else:
            assert (a.definition, a.programs) == (b.definition, b.programs)
    return left, right


@pytest.mark.parametrize("seed", [609, 611, 612, 613, 614])
def test_lower_copy_program_reaches_counter_or_pass(
    seed: int, copy_pair: tuple[_Scene, _Scene]
) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        policy = ScenePolicy(32, 4).eval()
    readings = []
    for scene in copy_pair:
        _, copy = spells(scene)
        position = policy.prepare(scene)
        # Both copies retain their creature's catalog join. Isolate the
        # lower spell's effect text at an otherwise identical priority choice.
        cards = position.row_cards.clone()
        cards[copy] = 0
        text = position.row_text.clone()
        slots = (position.text_row == copy).nonzero().flatten()
        text[slots[len(scene.rows[copy].programs) :]] = 0
        isolated = replace(position, row_cards=cards, row_text=text)
        blank = isolated.row_text.clone()
        blank[isolated.text_row == copy] = 0
        readings.append(
            (
                read_priority(policy, position, copy),
                read_priority(policy, isolated, copy),
                read_priority(policy, replace(isolated, row_text=blank), copy),
            )
        )
    left, right = readings
    torch.testing.assert_close(left[2], right[2], atol=0, rtol=0)
    for lhs, rhs in zip(left[:2], right[:2], strict=True):
        for a, b in zip(lhs, rhs, strict=True):
            assert (a - b).abs().max() > 1e-7
