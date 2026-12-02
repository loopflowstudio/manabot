from dataclasses import fields, replace

import pytest
import torch
from torch import Tensor

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.scene.input import SceneInput
from manabot.semantic.text_observation import capture_text_decision
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _scene as observe


def choices(env: managym.Env) -> list[str]:
    return [action.description for action in capture_text_decision(env).actions]


def choose(env: managym.Env, description: str) -> int:
    index = next(i for i, label in enumerate(choices(env)) if description in label)
    env.step(index)
    return index


def pay(env: managym.Env) -> None:
    if "Pay the offered cost" in choices(env):
        choose(env, "Pay the offered cost")


@pytest.fixture(scope="module")
def policy() -> ScenePolicy:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        return ScenePolicy(32, 4)


@pytest.mark.parametrize(
    ("spell", "mana", "modes"),
    [
        ("Azula Always Lies", ("Swamp",) * 2, (1, 2)),
        ("Sublime Epiphany", ("Island",) * 6, (3, 4)),
    ],
)
def test_swapping_targets_exchanges_their_printed_instructions(
    policy: ScenePolicy, spell: str, mana: tuple[str, ...], modes: tuple[int, int]
) -> None:
    creatures = ("Gray Ogre", "Hill Giant")
    env = priority_root(
        (spell, "Counterspell"), mana + creatures + ("Island", "Island")
    )
    choose(env, spell)
    bullets = []
    for mode in modes:
        offers = observe(env).offers
        index = choose(env, f"mode {mode}.")
        bullets.append(offers[index].operands[0].program)
    if any("Finish choosing modes" in label for label in choices(env)):
        choose(env, "Finish choosing modes")
    assert bullets[0] != bullets[1]

    ends = []
    for order in [creatures, creatures[::-1]]:
        branch = env.clone_env()
        for i, name in enumerate(order):
            scene = observe(branch)
            assert scene.prompt.program == bullets[i]
            assert scene.prompt_operand == 0
            if i:
                (arrow,) = scene.arrows
                assert arrow.instruction == bullets[0] and arrow.source == scene.about
            logits, _ = policy(policy.prepare(scene))
            index = choose(branch, f"({name})")
            assert scene.offers[index].action == index and torch.isfinite(logits[index])
        pay(branch)
        assert any("Counterspell" in label for label in choices(branch))
        assert "Pass priority" in choices(branch)
        scene = observe(branch)
        assert [a.instruction for a in scene.arrows] == bullets
        assert [a.operand for a in scene.arrows] == [0, 0]
        ends.append(policy.prepare(scene))

    left, right = ends
    torch.testing.assert_close(left.arrow_target, right.arrow_target.flip(0))
    source = left.arrow_source[0]
    assert source == left.arrow_source[1]
    rows = [policy.encode_rows(p, policy.encode_programs(p)) for p in ends]
    for row in [source, *left.arrow_target]:
        assert not torch.allclose(rows[0][row], rows[1][row], atol=1e-7, rtol=0)
    # Reverse physical object rows and offer order, keeping the prompt last.
    n = len(left.row_text) - 1
    order = torch.cat((torch.arange(n - 1, -1, -1), torch.tensor([n])))
    last = len(left.actions) - 1
    permuted = replace(
        left,
        row_text=left.row_text[order],
        row_role=left.row_role[order],
        row_values=left.row_values[order],
        row_cards=left.row_cards[order],
        arrow_source=order[left.arrow_source],
        arrow_target=order[left.arrow_target],
        focus_row=order[left.focus_row],
        operand_offer=last - left.operand_offer,
        focus_offer=last - left.focus_offer,
        actions=left.actions[::-1],
    )
    logits, value = policy(left)
    scores, estimate = policy(permuted)
    torch.testing.assert_close(scores, logits.flip(0))
    torch.testing.assert_close(estimate, value)
    assert permuted.actions[int(scores.argmax())] == left.actions[int(logits.argmax())]

    # Blanking just the instructions makes both possible bindings identical.
    controls = []
    for p in ends:
        programs = policy.encode_programs(p)
        blank = replace(p, arrow_text=torch.full_like(p.arrow_text, len(programs) - 1))
        controls.append(policy.encode_rows(blank, programs))
    torch.testing.assert_close(*controls)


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
        offers = observe(paired).offers
        bullets.append(offers[choose(paired, f"mode {mode}.")].operands[0].program)
    choose(paired, "Target ")
    choose(paired, "(Forest)")
    assert [a.instruction for a in observe(paired).arrows] == bullets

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
        games.append(policy.prepare(observe(branch)))
    left, right = games
    a, b = policy.encode_programs(left), policy.encode_programs(right)
    # Exactly one row changed: Bumi's pending trigger under Opt. Its
    # definition, controller, the prompt, and all legal offers stayed fixed.
    changed = (
        (~torch.isclose(a[left.row_text], b[right.row_text], atol=1e-6))
        .any(1)
        .nonzero()
        .flatten()
    )
    assert len(changed) == 1
    occurrence = int(changed.item())
    assert left.row_values[occurrence, 9] == 2 / 128  # one spell above Bumi
    logits, value = policy(left)
    other_logits, other_value = policy(right)
    assert not torch.isclose(
        logits[0] - logits[-1], other_logits[0] - other_logits[-1], atol=1e-8, rtol=0
    )
    assert not torch.isclose(value, other_value, atol=1e-8, rtol=0)
    # Differentiate through this occurrence's row before shared attention.
    gradients: list[Tensor] = []

    def capture(module: torch.nn.Module, args: tuple[Tensor, ...]) -> None:
        args[0].register_hook(gradients.append)

    with policy.attention.register_forward_pre_hook(capture):
        scores, predicted = policy(right)
        torch.autograd.grad(
            scores[0] - scores[-1], policy.words.weight, retain_graph=True
        )
        torch.autograd.grad(predicted, policy.words.weight)
    assert len(gradients) == 2
    assert all(g[0, occurrence].norm().item() > 0 for g in gradients)

    # Give both occurrences identical text; the two full evaluations now agree.
    controls = []
    for p in games:
        text = p.row_text.clone()
        text[occurrence] = text[-1]
        controls.append(policy(replace(p, row_text=text)))
    torch.testing.assert_close(*controls)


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
            assert owner_scene.about is not None
            face = owner_scene.rows[owner_scene.about].definition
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
        up, down = scene.offers
        (member,) = up.focus
        assert scene.rows[member].definition == face_up
        assert not down.focus and up.operands[0].role != down.operands[0].role
        assert [offer.operands[0].program for offer in scene.offers] == [
            [(4, 1)],
            [(4, 4)],
        ]
        positions.append(policy.prepare(scene))
        branch.step(up.action)
        # The face-down cards go to the public graveyard. Each newly visible
        # definition has its own row in the next chooser's Scene.
        public = branch.observation_for_player(viewer)
        faces = sorted(
            c.registry_key
            for c in public.opponent_cards
            if c.zone == managym.ZoneEnum.GRAVEYARD
        )
        assert len(faces) == 4
        after = observe(branch)
        graveyard = managym.catalog_token_value("Scene::Graveyard")
        assert (
            sorted(
                row.definition for row in after.rows if row.text.role[1] == graveyard
            )
            == faces
        )
        revealed.append(faces)
    assert inspected == revealed and revealed[0] != revealed[1]
    # Includes all packed words, roles, card joins, row order and native actions.
    for field in fields(SceneInput):
        torch.testing.assert_close(
            getattr(positions[0], field.name), getattr(positions[1], field.name)
        )
