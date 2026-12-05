"""A prepared copy belongs to its exact source until cast. Codie copies the prepare spell."""

from dataclasses import replace

import pytest
import torch

from manabot.scene.input import SceneInput
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choices, choose, pay
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _Scene, _scene as observe
from tests.fixtures.scene_nodes import (
    about,
    answer,
    ask_text,
    columns,
    focused_target,
    literal_parts,
    object_in,
    offer_edges,
    read_priority,
    relation,
    resolve,
    seeded_policy,
    word,
)


def spells(scene: _Scene) -> list[int]:
    return [i for i, node in enumerate(scene.nodes) if object_in(node, "spell")]


def test_soul_tether_links_its_preparer_then_resolves_twice() -> None:
    creatures = ("Konstrari Improviser", "Heartwood Crafter")
    env = priority_root(
        (*creatures, "Counterspell"),
        ("Codie, Ravenous Codex", "Forest") + ("Mountain",) * 6 + ("Island",) * 2,
    )
    choose(env, f"({creatures[0]})")
    choose(env, "Choose {R} for {R/G}")
    resolve(env)
    choose(env, f"({creatures[1]})")
    resolve(env)

    scene = observe(env)
    labels = choices(env)
    offers = [
        o
        for o in offer_edges(scene)
        if literal_parts(o)[0].word == word("field", "prepared")
    ]
    links = {a.source: a.target for a in scene.edges if relation(a, "Source")}
    assert len(offers) == len(links) == len(set(links.values())) == 2
    for offer in offers:
        exile = focused_target(offer)
        source = links[exile]
        assert columns(scene, exile)["zone"] == int(managym.ZoneEnum.EXILE) + 1
        assert object_in(scene.nodes[source], "permanent")
        assert scene.nodes[source].definition == scene.nodes[exile].definition
        assert scene.nodes[exile].programs == [literal_parts(offer)[0].text]
    cast, kept = (
        next(o for o in offers if f"from {creature}" in labels[o.offered])
        for creature in creatures
    )
    body = literal_parts(cast)[0].text
    assert body == literal_parts(kept)[0].text
    kept_printing = scene.nodes[focused_target(kept)].definition
    env.step(cast.offered)
    resolve(env)  # Pay for the cast, then resolve Codie's trigger.
    for _ in range(2):
        scene = observe(env)
        copy, original = spells(scene)
        assert about(scene) == copy
        (link,) = [a for a in scene.edges if relation(a, "Source")]
        assert scene.nodes[link.target].definition == kept_printing
        assert [columns(scene, i)["stack_depth"] for i in (copy, original)] == [1, 2]
        assert all(columns(scene, i)["from_prepared"] for i in (copy, original))
        assert all(columns(scene, i)["is_copy"] for i in (copy, original))
        assert scene.nodes[copy].programs == scene.nodes[original].programs == [body]
        choose(env, "Pass priority")
    scene = observe(env)
    (original,) = spells(scene)
    assert about(scene) == original and columns(scene, original)["from_prepared"]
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
    body = literal_parts(offer_edges(before)[cast])[0].text
    choosing = observe(env)
    assert choosing.nodes[about(choosing)].programs == [body]
    assert columns(choosing, about(choosing))["from_prepared"]
    assert ask_text(choosing) == body
    target = choose(env, "Target Opponent")
    pay(env)
    stacked = observe(env)
    (edge,) = [
        e for e in stacked.edges if answer(e, "target") and e.source != stacked.turn
    ]
    assert (
        edge.source == about(stacked)
        and stacked.nodes[edge.source].programs[0][
            slice(edge.span.start, edge.span.end)
        ]
        == body
    )
    assert edge.target == focused_target(offer_edges(choosing)[target])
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
        assert about(scene) == top and columns(scene, top)["is_copy"] == 0
        assert columns(scene, copy)["is_copy"]
        assert columns(scene, copy)["from_prepared"]
        viewer = branch.current_agent_index()
        assert viewer is not None
        _, restored_copy = branch.observation_for_player(viewer).stack_objects
        assert restored_copy.from_prepared and restored_copy.mana_spent == 0
        pair.append(scene)
    left, right = pair
    _, occurrence = spells(left)
    for i, (a, b) in enumerate(zip(left.nodes, right.nodes, strict=True)):
        assert (a.kind, a.values) == (b.kind, b.values)
        if i == occurrence:
            assert a.programs != b.programs
        else:
            assert (a.definition, a.programs) == (b.definition, b.programs)
    return left, right


def test_lower_copy_program_reaches_counter_or_pass(
    copy_pair: tuple[_Scene, _Scene],
) -> None:
    policy = seeded_policy()

    def read_features(
        position: SceneInput[torch.Tensor], copy: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features: list[torch.Tensor] = []

        def capture(module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
            features.append(args[0].detach())

        # Check what each head can read before its learned scalar projection.
        # read_priority also checks that both outputs depend on the copy row.
        with (
            policy.score.register_forward_pre_hook(capture),
            policy.value.register_forward_pre_hook(capture),
        ):
            prompt, _, _ = read_priority(policy, position, copy)
        actor, critic = features
        counter, pass_priority = actor
        return prompt, counter - pass_priority, critic

    readings = []
    for scene in copy_pair:
        _, copy = spells(scene)
        position = policy.prepare(scene)
        # Both copies retain their creature's catalog join. Isolate the
        # lower spell's effect text at an otherwise identical priority choice.
        printed = position.printed_text.clone()
        printed[copy] = 0
        isolated = replace(position, printed_text=printed)
        blank = isolated.node_text.clone()
        blank[isolated.text_node == copy] = 0
        readings.append(
            (
                read_features(position, copy),
                read_features(isolated, copy),
                read_features(replace(isolated, node_text=blank), copy),
            )
        )
    left, right = readings
    torch.testing.assert_close(left[2], right[2], atol=0, rtol=0)
    for lhs, rhs in zip(left[:2], right[:2], strict=True):
        for a, b in zip(lhs, rhs, strict=True):
            assert (a - b).abs().max() > 1e-7
