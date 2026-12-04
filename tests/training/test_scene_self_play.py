"""Exercise Scene through native self-play, rollout admission and Adam."""

from copy import deepcopy
from functools import partial
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

from etude.train.state import read_state
import numpy as np
from pydantic import ValidationError
import pytest
import torch
from torch.nn.utils.rnn import PackedSequence

from experiments import tla_frontier, tla_scene_timing
from manabot.backends.torch import learner as torch_learner, scene_policy
from manabot.backends.torch.arrays import on_device
from manabot.backends.torch.checkpoint import TorchBackend
from manabot.backends.torch.collection import CollectionSession
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.rl import policy_logs
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.env.failures import CaptureScope, RecordedVectorEnv, capture_scope
from manabot.env.match import Match, Reward
from manabot.infra.config import RewardConfig
from manabot.infra.profiler import Profiler
from manabot.policy.checkpoint import read_metadata, read_safetensors
from manabot.recipes.builders import gray_ogre_self_play
from manabot.scene import rows as scene_rows
from manabot.scene.config import SceneConfig
from manabot.scene.input import prepare_rows
from manabot.scene.rows import PackedScenes, SceneRows, SceneSpace
from manabot.training.learning import DampedPolicyLearning, Precision
from manabot.training.loops.self_play import CLOCKS, SelfPlay, root_match, self_play
from manabot.training.rollout.collection import close_collector, collect, open_collector
from manabot.training.state.game_errors import (
    GameAttempt,
    GameErrorLimit,
    GameErrorPolicy,
    append_attempt,
    open_ledger,
    replay_attempt,
)
from manabot.training.updates.damped_policy import update_damped_iteration
from manabot.verify.scene_modes import choose, pay
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _scene
from managym.recording import GameRecord
from tests.fixtures.training_records import recording

WORD = "(1, 1234567)"
ERROR = f"unadmitted Scene program word {WORD}"


def test_scene_publishes_and_resumes_without_learner_milestones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = gray_ogre_self_play(horizon=4)
    assert base.checkpoint_learner is True
    values = base.model_dump(exclude={"checkpoint_learner"}) | {
        "scene": SceneConfig(16, 2, depth=1),
        "learning": DampedPolicyLearning(gradient="damped_policy", ema=0.999),
        "transitions": 4,
        "checkpoint_every": 1,
    }
    with pytest.raises(ValidationError, match="Scene has no fork reader"):
        SelfPlay.model_validate(values | {"checkpoint_learner": True})
    settings = SelfPlay.model_validate(values)
    assert settings.model_dump()["checkpoint_learner"] is False

    out = tmp_path / "out"
    monkeypatch.setenv("ETUDE_OUT", str(out))
    record = partial(
        recording,
        experiment="test",
        run="scene",
        clocks=CLOCKS,
        directory=tmp_path / "track",
    )
    for update in (1, 2):
        with record(resume=update > 1) as run:
            policy = self_play(settings, run, updates=update)
        assert policy.name == f"{update:08d}-ema.safetensors" and policy.is_file()
        assert policy.with_name(f"{update:08d}-raw.safetensors").is_file()
        assert not list(policy.parent.glob("*-learner.safetensors"))
        saved = read_state(out / "state")
        assert saved is not None and saved.record.at["updates"] == update
        assert (saved.path / "learner.safetensors").is_file()


@pytest.mark.parametrize(
    ("device", "precision", "atol"),
    [
        ("cpu", "float32", 2e-6),
        pytest.param(
            "cuda",
            "bf16",
            2e-3,
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ],
)
def test_train_mode_collection_and_learner_agree_before_and_after_update(
    device: str, precision: Precision, atol: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    if device == "cpu":
        monkeypatch.setattr(torch_learner, "_use_fused_adam", lambda *_: True)
    warm = SceneRows.from_scene(_scene(priority_root((), ("Island",))), 64)
    env = priority_root(("Opt", "Unsummon"), ("Island", "Island", "Hill Giant"))
    before = _scene(env)
    choose(env, "(Opt)")
    pay(env)
    opening = PackedScenes.from_scenes([before]).row(0)
    scry = PackedScenes.from_scenes([_scene(env)]).row(0)
    rows = SceneRows((scry, opening, scry, opening) * 4, 64)
    with TorchBackend().runtime.scoped(1, precision, device):
        torch.manual_seed(609)
        model = ScenePolicy(64, 4, depth=2)
        learner = Learner(
            model, device, minibatch_rows=16, execution_rows=16, precision=precision
        )
        assert learner.optimizer.param_groups[0]["fused"]
        session = CollectionSession(device=device, seed=609, precision=precision)
        original = model.words.weight.detach().clone()
        for step in range(2):
            with (
                patch.object(
                    scene_policy,
                    "prepare_rows",
                    partial(prepare_rows, chunk_numeric=True),
                ),
                session.scope(model) as collection,
                patch.object(
                    model, "encode_printings", wraps=model.encode_printings
                ) as encode,
            ):
                collection.sample(warm, Profiler())
                sampled = collection.sample(rows, Profiler())
                collection.sample(rows, Profiler())
                # The fresh scope encodes the warm printing once, then only misses.
                warm_definitions, missing = [
                    call.args[0] for call in encode.call_args_list
                ]
                assert len(warm_definitions) == 1
                assert missing
                assert set(warm_definitions).isdisjoint(missing)
            admitted = on_device(model.prepare_admitted(rows), device)
            candidate = on_device(
                prepare_rows(
                    rows,
                    model.vocabulary,
                    encoder=model.config.encoder,
                    prepare_cards=True,
                    chunk_numeric=True,
                ),
                device,
            )
            with learner.forward_precision():
                logits, values = model.forward_distribution(admitted)
                candidate_logits, candidate_values = model.forward_distribution(
                    candidate
                )
            reference_logs = policy_logs(
                logits.detach().float(), admitted.legal, check_numerics=True
            )
            logs = policy_logs(
                candidate_logits.float(), candidate.legal, check_numerics=True
            )
            parity_atol = 1e-6 if device == "cpu" else atol
            torch.testing.assert_close(
                logs[candidate.legal],
                reference_logs[admitted.legal],
                atol=parity_atol,
                rtol=0,
            )
            torch.testing.assert_close(
                candidate_values, values, atol=parity_atol, rtol=0
            )
            values = candidate_values
            values = values.float()
            sampled_logs = torch.from_numpy(sampled.log_probabilities)[
                admitted.legal.cpu()
            ]
            learner_logs = logs[admitted.legal].detach().cpu()
            sampled_values = torch.from_numpy(sampled.values)
            learner_values = values[:, 0].detach().cpu()
            print(
                f"{device} {precision}, fused Adam steps {step}: "
                f"max legal log-prob error {(sampled_logs - learner_logs).abs().max().item():.8g}, "
                f"max value error {(sampled_values - learner_values).abs().max().item():.8g}"
            )
            torch.testing.assert_close(sampled_logs, learner_logs, atol=atol, rtol=0)
            torch.testing.assert_close(
                sampled_values, learner_values, atol=atol, rtol=0
            )
            if step == 0:
                actions = torch.from_numpy(sampled.actions).to(device)
                loss = (
                    values.square().mean()
                    - logs[torch.arange(len(rows), device=device), actions].mean()
                )
                learner.step(loss, 1.0)
                assert not torch.equal(original, model.words.weight)


@pytest.mark.parametrize("size", tla_frontier.SIZES)
@pytest.mark.parametrize(
    "implementation", ["compiled_scene_block", "chunked_scene_recurrence"]
)
@pytest.mark.parametrize(
    ("device", "precision", "compiler", "atol"),
    [
        ("cpu", "float32", "aot_eager", 1e-6),
        pytest.param(
            "cuda",
            "bf16",
            "inductor",
            2e-3,
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ],
)
def test_scene_candidate_matches_train_mode_and_checkpoints(
    size: tla_frontier.SizeLabel,
    implementation: str,
    device: str,
    precision: Precision,
    compiler: str,
    atol: float,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = TorchBackend()
    if device == "cpu":
        monkeypatch.setattr(torch_learner, "_use_fused_adam", lambda *_: True)
    compile_block = implementation == "compiled_scene_block"
    permanent = "Hill Giant" if compile_block else "Aang, Swift Savior"
    env = priority_root(("Opt", "Unsummon"), ("Island", "Island", permanent))
    opening = PackedScenes.from_scenes([_scene(env)]).row(0)
    choose(env, "(Opt)")
    pay(env)
    scry = PackedScenes.from_scenes([_scene(env)]).row(0)
    warm = SceneRows((opening,), 64)
    rows = SceneRows((scry, opening, scry, opening) * 4, 64)
    settings = tla_frontier.settings(
        tla_frontier.FrontierConfig(size=size, device=device)
    )
    model = settings.model
    space = SceneSpace.from_config(
        settings.observation.model_copy(update={"max_actions": 64})
    )

    with backend.runtime.scoped(1, precision, device):
        torch.manual_seed(609)
        eager = (
            ScenePolicy(
                model.hidden_dim,
                model.num_attention_heads,
                depth=model.attention_layers,
                space=space,
            )
            .to(device)
            .train()
        )
        candidate = deepcopy(eager)
        original_path = tmp_path / "eager.safetensors"
        updated_path = tmp_path / "candidate.safetensors"
        backend.save_policy(eager, space, original_path, player_configs=None)
        learner = Learner(
            candidate, device, minibatch_rows=16, execution_rows=16, precision=precision
        )
        assert learner.optimizer.param_groups[0]["fused"]
        session = CollectionSession(device=device, seed=609, precision=precision)
        prepared = on_device(candidate.prepare_admitted(rows), device)
        dispatch: set[bool] = set()
        chunk_steps: set[int] = set()
        if compile_block:
            with tla_scene_timing.compile_scene_blocks(compiler):
                update_nodes = scene_policy.SceneBlock.update_nodes

            def record_call(
                block: scene_policy.SceneBlock,
                nodes: torch.Tensor,
                edges: scene_policy.Edges,
            ) -> torch.Tensor:
                dispatch.add(torch.is_grad_enabled())
                return update_nodes(block, nodes, edges)

            candidate_scope = partial(
                patch.object, scene_policy.SceneBlock, "update_nodes", record_call
            )
        else:
            assert prepared.programs.card_batch is not None
            assert len(prepared.programs.card_batch.programs.gru_sizes) > 64
            assert candidate.gru is not None

            def record_chunk(module: torch.nn.Module, args: tuple[object, ...]) -> None:
                packed = args[0]
                assert isinstance(packed, PackedSequence)
                if torch.is_grad_enabled():
                    chunk_steps.add(len(packed.batch_sizes))

            candidate.gru.register_forward_pre_hook(record_chunk)
            candidate_scope = tla_scene_timing.chunk_scene_recurrence

        def scores(agent: ScenePolicy) -> tuple[torch.Tensor, torch.Tensor]:
            with learner.forward_precision():
                logits, values = agent.forward_distribution(prepared)
            return policy_logs(
                logits.float(), prepared.legal, check_numerics=True
            ), values.float()

        def loss(logs: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
            legal = logs.masked_fill(~prepared.legal, 0)
            return values.square().mean() + legal.square().sum() / len(rows)

        prior_graphs = (
            tla_scene_timing.compilation_metrics()["compile/graphs"]
            if compile_block
            else 0
        )
        for step in range(2):
            eager.load_state_dict(candidate.state_dict(), strict=True)
            expected_logs, expected_values = scores(eager)
            with (
                candidate_scope(),
                patch.object(
                    scene_policy,
                    "prepare_rows",
                    partial(prepare_rows, chunk_numeric=True),
                ),
            ):
                if step == 0:
                    restored, _ = backend.load_policy(original_path)
                    assert isinstance(restored, ScenePolicy)
                    load_scores = scores(restored.to(device).train())
                    torch.testing.assert_close(
                        load_scores, (expected_logs, expected_values), atol=atol, rtol=0
                    )
                with session.scope(candidate) as collection:
                    collection.sample(warm, Profiler())
                    sampled = collection.sample(rows, Profiler())
                logs, values = scores(candidate)
                torch.testing.assert_close(logs, expected_logs, atol=atol, rtol=0)
                torch.testing.assert_close(values, expected_values, atol=atol, rtol=0)
                legal = prepared.legal.cpu()
                torch.testing.assert_close(
                    logs.detach().cpu()[legal],
                    torch.from_numpy(sampled.log_probabilities)[legal],
                    atol=atol,
                    rtol=0,
                )
                torch.testing.assert_close(
                    values[:, 0].detach().cpu(),
                    torch.from_numpy(sampled.values),
                    atol=atol,
                    rtol=0,
                )
                eager_grads = torch.autograd.grad(
                    loss(expected_logs, expected_values),
                    tuple(eager.parameters()),
                    allow_unused=True,
                )
                candidate_grads = torch.autograd.grad(
                    loss(logs, values), tuple(candidate.parameters()), allow_unused=True
                )
                torch.testing.assert_close(
                    candidate_grads, eager_grads, atol=atol, rtol=0
                )
                print(
                    f"{size} {device}, Adam steps {step}: max log-prob error "
                    f"{(logs[prepared.legal] - expected_logs[prepared.legal]).abs().max().item():.8g}, "
                    f"max value error {(values - expected_values).abs().max().item():.8g}"
                )
                if step == 0:
                    logs, values = scores(candidate)
                    learner.step(loss(logs, values), 1.0)
                    assert not torch.equal(eager.words.weight, candidate.words.weight)
                    backend.save_policy(
                        candidate, space, updated_path, player_configs=None
                    )
        if compile_block:
            assert dispatch == {True, False}
            assert (
                tla_scene_timing.compilation_metrics()["compile/graphs"] > prior_graphs
            )
        else:
            assert max(chunk_steps) == 64
        assert (
            read_safetensors(original_path)[0].keys()
            == read_safetensors(updated_path)[0].keys()
        )
        assert (
            read_metadata(original_path)["architecture"]
            == read_metadata(updated_path)["architecture"]
        )
        reopened, _ = backend.load_policy(updated_path)
        assert isinstance(reopened, ScenePolicy)
        torch.testing.assert_close(
            reopened.state_dict(), eager.cpu().state_dict(), atol=0, rtol=0
        )
        torch.testing.assert_close(
            scores(reopened.to(device).train()),
            scores(eager.to(device)),
            atol=atol,
            rtol=0,
        )


def test_scene_trains_on_complete_tla_games(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        scene_policy, "prepare_rows", partial(prepare_rows, chunk_numeric=True)
    )
    settings = tla_frontier.settings(
        tla_frontier.FrontierConfig(
            size=tla_frontier.SMALL, device="cpu", streams=2, workers=2, updates=1
        )
    )
    with TorchBackend().runtime.scoped(1, settings.precision, "cpu"):
        torch.manual_seed(40902)
        agent = ScenePolicy(
            settings.model.hidden_dim,
            settings.model.num_attention_heads,
            depth=settings.model.attention_layers,
        )
        learner = Learner(agent, "cpu", minibatch_rows=32, execution_rows=16)
        numerics = CollectionSession(device="cpu", seed=50902)
        errors = GameErrorPolicy(unreadable_threshold=0.01, recover_capacity=True)
        ledger, _ = open_ledger(tmp_path / "attempts.jsonl", errors)
        collector = open_collector(
            SceneSpace.from_config(settings.observation),
            Match(root_match(settings)),
            Reward(RewardConfig()),
            num_envs=settings.streams,
            execution_rows=1,
            seed=50902,
            opponent_mode="self",
            deck_source=settings.deck_source,
            workers=settings.workers,
            numerics=numerics,
            game_errors=errors,
            record_attempt=partial(append_attempt, ledger, context={}),
        )
        unreadable_slots(collector._env, monkeypatch, {2: 1})
        try:
            batch = collect(collector, agent, settings.transitions)
            assert collector.stats.games >= settings.streams
        finally:
            close_collector(collector)
        rows = batch.observation_selection
        assert isinstance(rows, SceneRows)
        assert batch.trajectories is not None
        assert {span.seat for span in batch.trajectories} == {0, 1}
        assert not len(batch.next_done)
        for span in batch.trajectories:
            assert batch.dones[span.stop - 1, 0]
            assert all(
                scene.viewer == span.seat
                for scene in rows.scenes[span.start : span.stop]
            )
        np.testing.assert_array_equal(batch.rewards[~batch.dones], 0)
        np.testing.assert_array_equal(
            rows.action_counts, batch.action_data.legal_counts
        )
        assert all(
            np.count_nonzero(scene.edges["offered"] == action) == 1
            for scene, action in zip(rows.scenes, batch.actions.ravel(), strict=True)
        )
        critic = learner.agent.value_node.weight
        before = critic.detach().clone()
        result = update_damped_iteration(
            TorchBackend(), learner, batch, tla_frontier.learning(tla_frontier.SMALL), 1
        )
        assert result["numerical"]["optimizer_steps"] > 0
        assert result["numerical"]["nonfinite_count"] == 0
        assert critic.isfinite().all()
        assert not torch.equal(critic, before)
        attempts = [
            GameAttempt.model_validate(json.loads(line)["attempt"])
            for line in ledger.path.read_text().splitlines()
        ]
        assert attempts[0].outcome == "unreadable"
        assert attempts[0].stream == 1
        assert attempts[0].seed == 50903
        assert len(attempts[0].actions) == 1
        assert attempts[0].discarded_samples == 1
        assert attempts[0].unreadable_site == WORD
        assert attempts[0].error == ERROR
        assert attempts[0].frame_json
        assert {a.seed for a in attempts[1:] if a.outcome == "completed"} >= {
            50902,
            50905,
        }
        assert collector.game_error_state.unreadable_counts == {WORD: 1}

        def reject_word(env: managym.Env, count: int) -> None:
            raise managym.AgentError(ERROR)

        monkeypatch.setattr(scene_rows, "_scene", reject_word)
        replay = replay_attempt(attempts[0])
        assert replay["at_retained_failure"]
        assert replay["matches_binding"]
        assert replay["matches_error"]


def unreadable_slots(
    env: RecordedVectorEnv, monkeypatch: pytest.MonkeyPatch, reads: dict[int, int]
) -> None:
    """Substitute one native result in chosen calls, keeping healthy rows native."""
    native = env.native
    calls = 0

    class FailingProjection:
        def __getattr__(self, name: str) -> Any:
            return getattr(native, name)

        def _scene_rows(
            self, mask: list[bool], capacity: int, overflow: str
        ) -> tuple[dict[str, bytes], list[tuple[int, str, str]]]:
            nonlocal calls
            calls += 1
            slot = reads.get(calls)
            if slot is None:
                return native._scene_rows(mask, capacity, overflow)
            assert mask[slot]
            readable = mask.copy()
            readable[slot] = False
            tables, failures = native._scene_rows(readable, capacity, overflow)
            return tables, [*failures, (slot, WORD, ERROR)]

    monkeypatch.setattr(env, "native", FailingProjection())


@pytest.mark.parametrize(("threshold", "failures"), [(0, 1), (0.01, 2)])
def test_scene_stops_past_unreadable_bound_and_reopens_receipts(
    threshold: float, failures: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    space = SceneSpace()
    agent = ScenePolicy(16, 2, depth=1, space=space)
    errors = GameErrorPolicy(unreadable_threshold=threshold)
    ledger, _ = open_ledger(tmp_path / "first.jsonl", errors)
    collector = open_collector(
        space,
        Match(),
        Reward(RewardConfig()),
        num_envs=1,
        seed=609,
        opponent_mode="self",
        numerics=CollectionSession(device="cpu", seed=609),
        game_errors=errors,
        record_attempt=partial(append_attempt, ledger, context={}),
    )
    unreadable_slots(
        collector._env, monkeypatch, dict.fromkeys(range(1, failures + 1), 0)
    )
    try:
        with pytest.raises(
            GameErrorLimit, match=rf"unreadable_game_rate_exceeded.*{WORD[1:-1]}"
        ):
            collect(collector, agent, 2)
        assert collector.game_error_state.unreadable_counts == {WORD: failures}
    finally:
        close_collector(collector)
    _, reopened = open_ledger(
        tmp_path / "second.jsonl", errors, parents=[str(ledger.path)]
    )
    assert reopened == collector.game_error_state
    assert reopened.attempted == failures
    assert reopened.discarded_samples == 0


def test_scene_projection_error_aborts_update_with_current_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scope = CaptureScope(tmp_path)
    space = SceneSpace()
    agent = ScenePolicy(16, 2, depth=1, space=space)
    numerics = CollectionSession(device="cpu", seed=609)
    with capture_scope(scope):
        collector = open_collector(
            space,
            Match(),
            Reward(RewardConfig()),
            num_envs=1,
            seed=609,
            opponent_mode="self",
            numerics=numerics,
        )
        env = collector._env
        unreadable_slots(env, monkeypatch, {2: 0})
        try:
            with pytest.raises(
                managym.AgentError, match="unadmitted Scene program word"
            ):
                collect(collector, agent, 2)
            (receipt,) = scope.paths
            (game,) = GameRecord.model_validate_json(receipt.read_bytes()).games
            assert game.seed == 609
            assert len(game.actions) == 1
            assert game.frame == env.native.semantic_decision_frames_json([True])[0]
        finally:
            close_collector(collector)
