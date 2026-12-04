"""Score live Scene rows and replay the selected offers through native slots."""

from collections import Counter
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np
import pytest
import torch

from manabot.backends.torch.arrays import array_fields, on_device
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.env.decision_settings import DecisionSettings
from manabot.env.failures import CaptureScope, RecordedVectorEnv, capture_scope
from manabot.env.observation import step_buffers
from manabot.scene import input as scene_input
from manabot.scene.input import program_vocabulary
from manabot.scene.rows import PackedScenes, SceneRows, SceneSpace
from manabot.verify.scene_modes import choose, pay
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _scene
from managym.format import Constructed
from managym.recording import GameRecord
from tests.fixtures.scene_nodes import ask_text, enable_messages, offer_edges, word


def test_scene_execution_chunk_batches_projections_and_heads() -> None:
    env = priority_root(("Opt", "Unsummon"), ("Island", "Island", "Hill Giant"))
    opening = SceneRows.from_scene(_scene(env), 64)
    choose(env, "(Opt)")
    pay(env)
    scry_pending = SceneRows.from_scene(_scene(env), 64)
    retained = SceneRows.concatenate((opening, scry_pending))
    assert len({len(row.nodes) for row in retained.scenes}) == 2
    assert len(set(retained.action_counts)) == 2
    rows = retained.select(np.tile([1, 0], 8))
    torch.manual_seed(609)
    policy = ScenePolicy(64, 4, depth=2)
    enable_messages(policy)

    eager = policy.prepare_admitted(rows)
    with patch.object(
        scene_input, "read_numeric", wraps=scene_input.read_numeric
    ) as read:
        candidate = scene_input.prepare_rows(
            rows,
            policy.vocabulary,
            encoder=policy.config.encoder,
            prepare_cards=True,
            chunk_numeric=True,
        )
    assert read.call_count == sum(
        bool(len(values)) for values in eager.graph.node_values
    )
    actual = array_fields(candidate, np.ndarray)
    expected = array_fields(eager, np.ndarray)
    assert actual.keys() == expected.keys()
    for name, reference in expected.items():
        np.testing.assert_array_equal(actual[name], reference, err_msg=name)
    assert candidate.graph.node_lengths == eager.graph.node_lengths

    def score(rows: SceneRows) -> tuple[torch.Tensor, torch.Tensor]:
        prepared = policy.prepare_admitted(rows)
        assert any(len(values) == 0 for values in prepared.graph.node_values)
        return policy.forward_distribution(on_device(prepared, "cpu"))

    calls: Counter[torch.nn.Module] = Counter()

    def count(module: torch.nn.Module, _inputs: object, _output: object) -> None:
        calls[module] += 1

    modules = (*policy.columns, policy.score, policy.value_node, policy.value)
    hooks = [module.register_forward_hook(count) for module in modules]
    try:
        batch = policy.forward_distribution(on_device(candidate, "cpu"))
    finally:
        for hook in hooks:
            hook.remove()
    assert calls == dict.fromkeys(modules, 1)

    single = [score(rows.select(slice(i, i + 1))) for i in range(len(rows))]
    separate = tuple(torch.cat(parts) for parts in zip(*single, strict=True))
    torch.testing.assert_close(batch, separate, atol=2e-6, rtol=1e-5)
    eager_scores = policy.forward_distribution(on_device(eager, "cpu"))
    torch.testing.assert_close(batch, eager_scores, atol=1e-6, rtol=0)

    def gradients(
        scores: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor | None, ...]:
        logits, values = scores
        loss = (logits * torch.arange(logits.shape[1])).mean() + values.mean()
        return torch.autograd.grad(loss, tuple(policy.parameters()), allow_unused=True)

    torch.testing.assert_close(
        gradients(batch), gradients(separate), atol=2e-6, rtol=1e-5
    )
    # Gradients above free their own graphs. Run both matched forwards anew.
    torch.testing.assert_close(
        gradients(policy.forward_distribution(on_device(candidate, "cpu"))),
        gradients(eager_scores),
        atol=1e-6,
        rtol=0,
    )


@torch.no_grad()
def test_scene_execution_chunk_scatters_to_native_offer_slots() -> None:
    scene = _scene(priority_root(("Opt",), ("Island", "Island")))
    packed = PackedScenes.from_scenes([scene])
    edges = packed.edges.copy()
    offered = edges["offered"]
    live = offered >= 0
    assert live.sum() > 1
    offered[live] = offered[live][::-1]
    reordered = replace(packed, edges=edges)
    rows = SceneRows((packed.row(0), reordered.row(0)), 64)
    policy = ScenePolicy(32, 4, depth=1)
    enable_messages(policy)
    prepared = on_device(policy.prepare(rows), "cpu")
    logits, values = policy.forward_distribution(prepared)
    assert logits[0].unique().numel() > 2
    count = int(live.sum())
    torch.testing.assert_close(logits[0, :count], logits[1, :count].flip(0))
    assert torch.count_nonzero(logits[:, count:]) == 0
    torch.testing.assert_close(values[0], values[1])


@torch.no_grad()
def test_scene_vector_scores_masked_slots_and_replays_native_actions() -> None:
    setup = managym.GameSetup(
        [
            managym.PlayerConfig("p0", {"Island": 12, "Octopus Form": 12}),
            managym.PlayerConfig("p1", {"Mountain": 12, "Firebending Lesson": 12}),
        ]
    )
    buffers = step_buffers(2)
    space = SceneSpace(DecisionSettings(max_actions=64, action_overflow="first-legal"))
    policy = ScenePolicy(32, 4, depth=1).eval()
    with closing(RecordedVectorEnv(num_envs=2, seed=609, threads=2)) as env:
        space.configure(env, buffers)
        env.reset_all_into_buffers(setup)
        with pytest.raises(ValueError, match="no registered observation layout"):
            env.observation_rows()

        scalars = [managym.Env(seed=seed) for seed in env.current_game_seeds()]
        for scalar in scalars:
            scalar.reset(setup)
        reversed_rows = space.vector_rows(env, np.array([1, 0, 1])).scenes
        assert reversed_rows[0].batch is reversed_rows[1].batch
        assert reversed_rows[0].bounds == reversed_rows[2].bounds
        assert (
            reversed_rows[0].bounds["node_start"]
            > reversed_rows[1].bounds["node_start"]
        )
        for mask in ([True, True], [False, True], [True, False]):
            slots = np.flatnonzero(mask)
            scenes = space.vector_rows(env, slots).scenes
            actions = [-1, -1]
            for slot, scene, score in zip(
                slots,
                scenes,
                policy.forward_many(policy.prepare_many(scenes)),
                strict=True,
            ):
                scalar = scalars[slot]
                logits, value = score
                expected = _scene(scalar)
                assert scene.viewer == scalar.current_agent_index()
                assert scene.holder == expected.ask.holder
                assert scene.turn == expected.turn
                torch.testing.assert_close(
                    (logits, value), policy(policy.prepare(expected))
                )
                native = scalar.observation_for_player(
                    scalar.current_agent_index()
                ).action_space.actions
                assert scene.action_metadata[:, 0].tolist() == [
                    int(a.action_type) for a in native
                ]
                action = int(logits.argmax())
                actions[slot] = action
                scalar.step(action)
            env.step_isolated_into_buffers(actions, mask)
            assert env.state_digests() == [scalar.state_digest() for scalar in scalars]
            for slot in slots:
                assert env.game_inputs(int(slot)).actions[-1] == actions[slot]

        env.load_slots_into_buffers([managym.SlotLoad.fresh(1)], isolated=True)
        assert env.current_game_seeds() == [609, 612]
        (reopened,) = space.vector_rows(env, np.array([1])).scenes
        fresh = managym.Env(seed=612)
        fresh.reset(setup)
        assert reopened.holder == _scene(fresh).ask.holder
        assert env.state_digests()[1] == fresh.state_digest()


def test_scene_vector_capacity_retains_the_exact_opening(tmp_path: Path) -> None:
    setup = managym.GameSetup(
        [managym.PlayerConfig(seat, {"Island": 24}) for seat in ("p0", "p1")]
    )
    scope = CaptureScope(tmp_path)
    strict = SceneSpace(DecisionSettings(max_actions=1))
    with capture_scope(scope), closing(RecordedVectorEnv(num_envs=2, seed=609)) as env:
        strict.configure(env, step_buffers(2))
        env.reset_all_into_buffers(setup)
        slots = np.array([1])
        with pytest.raises(managym.ObservationCapacity):
            strict.vector_rows(env, slots)
        (receipt,) = scope.paths
        record = GameRecord.model_validate_json(receipt.read_bytes())
        (game,) = record.games
        assert game.seed == 610
        assert game.actions == []
        assert game.frame == env.semantic_decision_frames_json([False, True])[1]

        prefix = replace(
            strict,
            settings=strict.settings.model_copy(
                update={"action_overflow": "first-legal"}
            ),
        )
        (scene,) = prefix.vector_rows(env, slots).scenes
        assert scene.edges["offered"][scene.edges["offered"] >= 0].tolist() == [0]
        assert env.current_action_summaries()[1][0] == 2


def test_foundations_games_publish_one_answer_per_native_action() -> None:
    forests = {
        "Forest": 24,
        **dict.fromkeys(
            (
                "Llanowar Elves",
                "Elvish Regrower",
                "Wildheart Invoker",
                "Rampaging Baloths",
                "Overrun",
                "Giant Growth",
                "Bite Down",
                "Beast-Kin Ranger",
                "Mossborn Hydra",
            ),
            4,
        ),
    }
    mountains = {
        "Mountain": 24,
        **dict.fromkeys(
            (
                "Abrade",
                "Goblin Surprise",
                "Goblin Negotiation",
                "Thrill of Possibility",
                "Goblin Oriflamme",
                "Searslicer Goblin",
                "Twinflame Tyrant",
                "Firespitter Whelp",
                "Burst Lightning",
            ),
            4,
        ),
    }
    foundations = Constructed.of_sets(["fdn"])
    assert not foundations.issues(forests) and not foundations.issues(mountains)
    setup = managym.GameSetup(
        [managym.PlayerConfig("green", forests), managym.PlayerConfig("red", mountains)]
    )
    vocabulary = program_vocabulary()
    node_kinds = set(vocabulary.columns)
    assert len(node_kinds) == 4
    edge_kinds = {
        word("variant", f"Edge::{name}")
        for name in ("Answers", "Source", "Affects", "Attached", "Attacks", "Blocks")
    }
    for seed in range(60900, 60920):
        rng = Random(seed)
        env = managym.Env(seed=seed, skip_trivial=False)
        observation, _ = env.reset(setup)
        for _ in range(3000):
            scene = _scene(env)
            nodes = scene.nodes
            assert {node.kind for node in nodes} <= node_kinds
            assert {edge.kind for edge in scene.edges} <= edge_kinds
            assert ask_text(scene)
            offers = offer_edges(scene)
            assert len(offers) == len(observation.action_space.actions)
            for edge in offers:
                assert edge.kind == word("variant", "Edge::Answers")
                assert edge.source == scene.ask.holder
                assert 0 <= edge.target < len(nodes)
                assert edge.span is not None and edge.span.end > edge.span.start
            # Pass through a range of announcements and payments, with a
            # preference for progressing the game over voluntary mana actions.
            actions = observation.action_space.actions
            plays = [
                i
                for i, action in enumerate(actions)
                if action.action_type
                in (
                    managym.ActionEnum.PRIORITY_PLAY_LAND,
                    managym.ActionEnum.PRIORITY_CAST_SPELL,
                )
            ]
            choices = plays or range(len(actions))
            observation, _, terminated, truncated, _ = env.step(rng.choice(choices))
            assert not truncated
            if terminated:
                break
        else:
            raise AssertionError(f"Foundations seed {seed} did not reach game over")
