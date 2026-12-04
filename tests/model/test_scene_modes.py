from collections import Counter
from dataclasses import fields, replace
from random import Random

import pytest
import torch
from torch import Tensor

from experiments.scene_mode_binding import examples, shuffle_scene
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.policy.readings import input_width
from manabot.scene.config import Encoder
from manabot.scene.input import SceneInput
from manabot.verify.scene_modes import (
    AZULA,
    EPIPHANY,
    ModalSpell,
    announce,
    choices,
    choose,
    pay,
)
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _Scene, _scene as observe
from tests.fixtures.scene_nodes import (
    about,
    answer,
    ask_text,
    columns,
    enable_messages,
    focused_target,
    literal_parts,
    object_in,
    offer_edges,
    pile_members,
    word,
)


@pytest.fixture(scope="module", params=["gru", "transformer"])
def policy(request: pytest.FixtureRequest) -> ScenePolicy:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        encoder: Encoder = request.param
        model = ScenePolicy(32, 4, encoder=encoder).eval()
        enable_messages(model)
        return model


@pytest.mark.parametrize("spell", [AZULA, EPIPHANY], ids=lambda spell: spell.name)
def test_swapping_targets_exchanges_their_printed_instructions(
    policy: ScenePolicy, spell: ModalSpell
) -> None:
    creatures = ("Gray Ogre", "Hill Giant")
    env = priority_root(
        (spell.name, "Counterspell"), spell.lands + creatures + ("Island", "Island")
    )
    bullets = announce(env, spell)
    assert bullets[0] != bullets[1]

    ends = []
    for order in [creatures, creatures[::-1]]:
        branch = env.clone_env()
        for i, name in enumerate(order):
            scene = observe(branch)
            assert ask_text(scene) == bullets[i][1:-1]
            assert all(edge.slot == 0 for edge in offer_edges(scene))
            if i:
                (edge,) = [e for e in scene.edges if answer(e, "target")]
                assert scene.nodes[edge.source].programs[0][
                    slice(edge.span.start, edge.span.end)
                ] == bullets[0][1:-1] and edge.source == about(scene)
            logits, _ = policy(policy.prepare(scene))
            index = choose(branch, f"({name})")
            assert offer_edges(scene)[index].offered == index and torch.isfinite(
                logits[index]
            )
        pay(branch)
        assert any("Counterspell" in label for label in choices(branch))
        assert "Pass priority" in choices(branch)
        scene = observe(branch)
        bindings = [
            a for a in scene.edges if answer(a, "target") and a.source != scene.turn
        ]
        assert [
            scene.nodes[a.source].programs[0][slice(a.span.start, a.span.end)]
            for a in bindings
        ] == [b[1:-1] for b in bullets]
        assert [a.slot for a in bindings] == [0, 0]
        ends.append(policy.prepare(scene))

    left, right = ends
    role = policy.vocabulary.catalog.words[word("variant", "Edge::Answers")]
    bindings = [
        (p.edge_kind == role)
        & ~p.edge_offered
        & (p.edge_span != 0)
        & (p.edge_source != p.turn)
        for p in ends
    ]
    targets = left.edge_target[bindings[0]]
    torch.testing.assert_close(targets, right.edge_target[bindings[1]].flip(0))
    first, second = left.edge_source[bindings[0]]
    assert first == second
    nodes = [
        policy.encode_scenes([p], policy.encode_programs(p.programs))[0].nodes
        for p in ends
    ]
    for node in [first, *targets]:
        assert not torch.allclose(nodes[0][node], nodes[1][node], atol=1e-7, rtol=0)
    permuted = shuffle_scene(left, seed=609)
    logits, value = policy(left)
    scores, estimate = policy(permuted)
    torch.testing.assert_close(scores, logits[list(permuted.actions)])
    torch.testing.assert_close(estimate, value)
    assert permuted.actions[int(scores.argmax())] == left.actions[int(logits.argmax())]

    # Blanking just the instructions makes both possible bindings identical.
    controls = []
    for p in ends:
        programs = policy.encode_programs(p.programs)
        blank = replace(p, edge_span=torch.full_like(p.edge_span, 0))
        controls.append(policy.encode_scenes([blank], programs)[0].nodes)
    torch.testing.assert_close(*controls)


def test_probe_labels_follow_the_first_mode_after_permutation(
    policy: ScenePolicy,
) -> None:
    target_role = policy.vocabulary.catalog.words[word("variant", "Edge::Answers")]

    def spell_targets(scene: SceneInput[Tensor]) -> Tensor:
        return scene.edge_target[
            (scene.edge_kind == target_role)
            & ~scene.edge_offered
            & (scene.edge_span != 0)
            & (scene.edge_source != scene.turn)
        ]

    for pair in examples(policy, EPIPHANY, ("Gray Ogre", "Hill Giant"), Random(2)):
        left, left_target, right, right_target = pair
        for a, b in ((left, right), (left_target, right_target)):
            assert a.action != b.action and a.scene.actions == b.scene.actions
            torch.testing.assert_close(
                spell_targets(a.scene), spell_targets(b.scene).flip(0)
            )
            # Removing the instructions must erase the evidence for opposite labels.
            blanks = [
                replace(
                    e.scene,
                    edge_span=torch.full_like(e.scene.edge_span, 0),
                )
                for e in (a, b)
            ]
            torch.testing.assert_close(policy(blanks[0]), policy(blanks[1]))
        for e in (left_target, right_target):
            edge = e.scene.offer_edges[e.scene.actions.index(e.action) :][:1]
            focus = e.scene.edge_target[edge]
            torch.testing.assert_close(focus, spell_targets(e.scene)[:1])
        for e in (left, right):
            kinds = list(policy.vocabulary.columns)
            kind = word("NodeKind", "Object")
            group = kinds.index(kind)
            fields = [field[0] for field in dict(_Scene.columns())[kind]]
            attacking = e.scene.node_values[group][
                :,
                sum(
                    input_width(r)
                    for r in policy.vocabulary.columns[kind][
                        : fields.index("attacking")
                    ]
                ),
            ]
            attackers = e.scene.value_nodes[group][attacking.bool()]
            assert len(attackers) == 1
            # Counterspell focuses its card. Pass has no focus.
            edge = e.scene.offer_edges[e.scene.actions.index(e.action)]
            assert (e.scene.edge_source[edge] != e.scene.edge_target[edge]) == bool(
                attackers[0] == spell_targets(e.scene)[0]
            )


def test_priority_prompt_names_the_spell_that_would_resolve() -> None:
    env = priority_root(("Opt", "Consider"), ("Island", "Island"))
    scene = observe(env)
    assert about(scene) == scene.turn
    for spell in ("Opt", "Consider"):
        cast = choose(env, f"({spell})")
        card = focused_target(offer_edges(scene)[cast])
        definition = scene.nodes[card].definition
        assert definition is not None
        pay(env)
        assert "Pass priority" in choices(env)
        scene = observe(env)
        assert scene.nodes[about(scene)].definition == definition
        assert object_in(scene.nodes[about(scene)], "spell")
        assert columns(scene, scene.turn)["step_after_passes"] == 0


def test_non_asking_bumi_trigger_reaches_counter_or_pass_under_a_second_spell(
    policy: ScenePolicy,
) -> None:
    # Two resolved Lessons make all three branches legal on the same board.
    bumi = "Bumi, King of Three Trials"
    env = priority_root(
        ("Azula Always Lies",) * 2 + (bumi, "Opt", "Counterspell"),
        ("Swamp",) * 4 + ("Forest",) * 6 + ("Island",) * 12 + ("Hill Giant",),
    )
    for _ in range(2):
        choose(env, "Azula Always Lies")
        choose(env, "mode 2.")
        choose(env, "(Hill Giant)")
        pay(env)
        choose(env, "Pass priority")
        choose(env, "Pass priority")
    choose(env, bumi)
    pay(env)
    choose(env, "Pass priority")
    choose(env, "Pass priority")

    paired = env.clone_env()
    bullets = []
    for mode in (2, 3):
        offers = offer_edges(observe(paired))
        bullets.append(literal_parts(offers[choose(paired, f"mode {mode}.")])[0].text)
    choose(paired, "Target ")
    choose(paired, "(Forest)")
    view = observe(paired)
    assert [
        view.nodes[a.source].programs[0][slice(a.span.start, a.span.end)]
        for a in view.edges
        if answer(a, "target") and a.source != view.turn and a.span is not None
    ] == [b[1:-1] for b in bullets]

    games: list[SceneInput[Tensor]] = []
    for pump in (False, True):
        branch = env.clone_env()
        if pump:
            choose(branch, "mode 1.")
        choose(branch, "Finish choosing modes")
        choose(branch, "(Opt)")
        pay(branch)
        assert (
            len(
                branch.observation_for_player(
                    branch.current_agent_index()
                ).stack_objects
            )
            == 2
        )
        assert any("Counterspell" in label for label in choices(branch))
        assert "Pass priority" in choices(branch)
        scene = observe(branch)
        lower = next(
            i
            for i, node in enumerate(scene.nodes)
            if node.kind == word("NodeKind", "Effect")
        )
        assert columns(scene, lower)["stack_depth"] == 2
        games.append(policy.prepare(scene))
    left, right = games
    a, b = policy.encode_programs(left.programs), policy.encode_programs(right.programs)
    # Exactly one node changed: Bumi's pending trigger under Opt. Its
    # definition, controller, the prompt, and all legal offers stayed fixed.
    changed = (
        (~torch.isclose(a[left.node_text], b[right.node_text], atol=1e-6))
        .any(1)
        .nonzero()
        .flatten()
    )
    assert len(changed) == 1
    text_slot = int(changed.item())
    assert left.text_node[text_slot] == right.text_node[text_slot] == lower
    logits, value = policy(left)
    other_logits, other_value = policy(right)
    assert not torch.isclose(
        logits[0] - logits[-1], other_logits[0] - other_logits[-1], atol=1e-8, rtol=0
    )
    assert not torch.isclose(value, other_value, atol=1e-8, rtol=0)
    # Differentiate through this occurrence's node before shared attention.
    gradients: list[Tensor] = []

    def capture(module: torch.nn.Module, args: tuple[Tensor, ...]) -> None:
        args[0].register_hook(gradients.append)

    with policy.blocks[0].register_forward_pre_hook(capture):
        scores, predicted = policy(right)
        torch.autograd.grad(
            scores[0] - scores[-1], policy.words.weight, retain_graph=True
        )
        torch.autograd.grad(predicted, policy.words.weight)
    assert len(gradients) == 2
    assert all(g[lower].norm().item() > 0 for g in gradients)

    # Give both occurrences identical text; the two full evaluations now agree.
    controls = []
    for p in games:
        text = p.node_text.clone()
        text[text_slot] = 0
        controls.append(policy(replace(p, node_text=text)))
    torch.testing.assert_close(*controls)


def test_fact_or_fiction_shows_both_piles_to_the_splitter_and_chooser() -> None:
    env = priority_root(("Fact or Fiction", "Gray Ogre"), ("Island",) * 4)
    caster = env.current_agent_index()
    assert caster is not None
    choose(env, "(Fact or Fiction)")
    pay(env)
    for _ in range(2):
        choose(env, "Pass priority")
    assert env.current_agent_index() == 1 - caster

    sides = [word("field", side) for side in ("first", "second")]
    piles: list[list[int]] = [[], []]
    for side in (0, 1, 0, 1, 1):
        scene = observe(env)
        assert ask_text(scene)[0] == word("variant", "Effect::PartitionPiles")
        assert [
            scene.nodes[offer.target].programs[0][1] for offer in offer_edges(scene)
        ] == sides

        definition = scene.nodes[about(scene)].definition
        assert definition is not None
        piles[side].append(definition)
        env.step(offer_edges(scene)[side].offered)

    assert env.current_agent_index() == caster
    scene = observe(env)
    assert ask_text(scene)[0] == word("variant", "Effect::ChoosePile")
    assert [
        scene.nodes[offer.target].programs[0][1] for offer in offer_edges(scene)
    ] == sides
    for offer, pile in zip(offer_edges(scene), piles, strict=True):
        assert Counter(
            scene.nodes[row].definition for row in pile_members(scene, offer)
        ) == Counter(pile)
    hand = managym.ZoneEnum.HAND
    before = env.observation_for_player(caster).agent.zone_counts[hand]
    env.step(offer_edges(scene)[1].offered)
    assert env.observation_for_player(caster).agent.zone_counts[hand] == before + 3


def test_chooser_reads_pile_members_only_when_revealed(policy: ScenePolicy) -> None:
    env = priority_root(
        ("Curator of Destinies", "Gray Ogre", "Lightning Bolt"), ("Island",) * 6
    )
    choose(env, "Curator of Destinies")
    for _ in range(3):
        choose(env, "Pass priority")
    # Sample before anyone inspects the library. Both worlds have the same
    # public history, and one Curator can be put face up in each world.
    viewer = env.current_agent_index()
    assert viewer is not None
    positions: list[SceneInput[Tensor]] = []
    inspected: list[list[int]] = []
    revealed: list[list[int]] = []
    for seed in (1, 2):
        branch = env.clone_env()
        branch.determinize(seed, viewer)
        choose(branch, "Pass priority")
        assert branch.current_agent_index() == 1 - viewer
        face_up = None
        hidden = []
        for _ in range(5):
            owner_scene = observe(branch)
            face = owner_scene.nodes[about(owner_scene)].definition
            assert face is not None
            if face_up is None and "Put Curator of Destinies" in choices(branch)[0]:
                face_up = face
                branch.step(0)
            else:
                hidden.append(face)
                branch.step(1)
        assert face_up is not None
        assert branch.current_agent_index() == viewer
        inspected.append(sorted(hidden))
        scene = observe(branch)
        up, down = offer_edges(scene)
        (member,) = pile_members(scene, up)
        assert scene.nodes[member].definition == face_up
        assert not pile_members(scene, down)
        assert [scene.nodes[edge.target].programs[0][1] for edge in (up, down)] == [
            word("field", face) for face in ("face_up", "face_down")
        ]
        assert [scene.nodes[edge.target].programs[0][-1] for edge in (up, down)] == [
            (4, 1),
            (4, 4),
        ]
        positions.append(policy.prepare(scene))
        branch.step(up.offered)
        # The face-down cards go to the public graveyard. The next chooser
        # sees all four printings, including any stacked copies.
        public = branch.observation_for_player(viewer)
        faces = sorted(
            c.registry_key
            for c in public.opponent_cards
            if c.zone == managym.ZoneEnum.GRAVEYARD
        )
        assert len(faces) == 4
        after = observe(branch)
        assert (
            sorted(
                node.definition
                for i, node in enumerate(after.nodes)
                if object_in(node, "card")
                and columns(after, i)["zone"] == int(managym.ZoneEnum.GRAVEYARD) + 1
                for _ in range(int(node.count))
            )
            == faces
        )
        revealed.append(faces)
    assert inspected == revealed and revealed[0] != revealed[1]
    # Includes all packed words, roles, card joins, node order and native actions.
    for field in fields(SceneInput):
        torch.testing.assert_close(
            getattr(positions[0], field.name), getattr(positions[1], field.name)
        )
