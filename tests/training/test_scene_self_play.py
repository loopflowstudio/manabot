"""Exercise Scene through native self-play, rollout admission and Adam."""

from contextlib import nullcontext
from functools import partial
import json
from pathlib import Path
import sys
from typing import Any
from unittest.mock import Mock, patch

from etude.train.state import read_state
import numpy as np
from pydantic import ValidationError
import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from experiments import tla_frontier
from manabot.backends.torch import learner as torch_learner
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
from manabot.recipes.builders import gray_ogre_self_play
from manabot.scene import rows as scene_rows
from manabot.scene.config import Encoder, SceneConfig
from manabot.scene.rows import PackedScenes, SceneRows, SceneSpace
from manabot.training.learning import DampedPolicyLearning, Precision
from manabot.training.loops.self_play import CLOCKS, SelfPlay, root_match, self_play
from manabot.training.rollout.collection import close_collector, collect, open_collector
from manabot.training.state import game_errors
from manabot.training.state.game_errors import (
    GameAttempt,
    GameErrorLimit,
    GameErrorPolicy,
    append_attempt,
    open_ledger,
)
from manabot.training.updates.damped_policy import update_damped_iteration
from manabot.verify.scene_modes import choose, pay
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _Scene, _scene
from managym.recording import GameRecord
from tests.fixtures.training_records import recording

WORD = "(1, 1234567)"
ERROR = f"unadmitted Scene program word {WORD}"


@pytest.mark.parametrize("card_frames", [False, True])
@pytest.mark.parametrize("encoder", ["gru", "transformer"])
def test_scene_publishes_and_resumes_without_learner_milestones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, card_frames: bool, encoder: Encoder
) -> None:
    base = gray_ogre_self_play(horizon=4)
    assert base.checkpoint_learner is True
    values = base.model_dump(exclude={"checkpoint_learner"}) | {
        "scene": SceneConfig(16, 2, depth=1, encoder=encoder, card_frames=card_frames),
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
        raw = policy.with_name(f"{update:08d}-raw.safetensors")
        restored, space = TorchBackend().load_policy(raw)
        assert isinstance(restored, ScenePolicy)
        assert restored.config.encoder == encoder
        assert isinstance(space, SceneSpace) and space.card_frames is card_frames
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
@pytest.mark.parametrize("card_frames", [False, True])
@pytest.mark.parametrize("encoder", ["gru", "transformer"])
def test_train_mode_collection_and_learner_agree_before_and_after_update(
    device: str,
    precision: Precision,
    atol: float,
    monkeypatch: pytest.MonkeyPatch,
    card_frames: bool,
    encoder: Encoder,
    tmp_path: Path,
) -> None:
    if device == "cpu":
        monkeypatch.setattr(torch_learner, "_use_fused_adam", lambda *_: True)
    observe = partial(_scene, card_frames=card_frames)
    warm = SceneRows.from_scene(observe(priority_root((), ("Island",))), 64)
    env = priority_root(("Opt", "Unsummon"), ("Island", "Island", "Hill Giant"))
    before = observe(env)
    choose(env, "(Opt)")
    pay(env)
    packed = PackedScenes.from_scenes([before, observe(env)])
    rows = SceneRows((packed.row(0), packed.row(1)) * 8, 64)
    backend = TorchBackend()
    # Require FlashAttention through the jagged program forward and backward.
    attention = (
        sdpa_kernel(SDPBackend.FLASH_ATTENTION) if device == "cuda" else nullcontext()
    )
    with backend.runtime.scoped(1, precision, device), attention:
        if device == "cuda":
            assert not torch.backends.cudnn.allow_tf32
        torch.manual_seed(609)
        model = ScenePolicy(
            160 if device == "cuda" else 30,
            5,
            depth=2,
            encoder=encoder,
            card_frames=card_frames,
        )
        learner = Learner(
            model, device, minibatch_rows=16, execution_rows=16, precision=precision
        )
        assert learner.optimizer.param_groups[0]["fused"]
        session = CollectionSession(device=device, seed=609, precision=precision)
        original = model.words.weight.detach().clone()
        for step in range(2):
            with (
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
            if encoder == "transformer":
                printed = admitted.programs.card_batch
                assert printed is not None
                for table in (admitted.programs, printed.programs):
                    assert table.jagged is not None
                    assert len(set(table.jagged.lengths)) > 1
            with learner.forward_precision():
                logits, values = model.forward_distribution(admitted)
            logs = policy_logs(logits.float(), admitted.legal, check_numerics=True)
            values = values.float()
            sampled_logs = torch.from_numpy(sampled.log_probabilities)[
                admitted.legal.cpu()
            ]
            learner_logs = logs[admitted.legal].detach().cpu()
            sampled_values = torch.from_numpy(sampled.values)
            learner_values = values[:, 0].detach().cpu()
            print(
                f"{encoder}, card_frames={card_frames}, {device} {precision}, "
                f"fused Adam steps {step}: "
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
                assert learner.step(loss, 1.0).isfinite()
                program_weight = (
                    model.transformer[0].qkv.weight
                    if model.gru is None
                    else model.gru.weight_ih_l0
                )
                gradient = program_weight.grad
                assert gradient is not None
                assert gradient.isfinite().all() and gradient.count_nonzero()
                assert not torch.equal(original, model.words.weight)
        path = tmp_path / "updated.safetensors"
        backend.save_policy(model, model.observation_space, path, player_configs=None)
        restored, _ = backend.load_policy(path)
        assert isinstance(restored, ScenePolicy)
        restored.to(device).train()
        with torch.no_grad(), learner.forward_precision():
            reopened_logits, reopened_values = restored.forward_distribution(admitted)
        torch.testing.assert_close(reopened_logits, logits.detach(), atol=atol, rtol=0)
        torch.testing.assert_close(
            reopened_values.float(), values.detach(), atol=atol, rtol=0
        )


def test_scene_trains_on_complete_tla_games(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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


def unreadable_slots(
    env: RecordedVectorEnv,
    monkeypatch: pytest.MonkeyPatch,
    reads: dict[int, int],
    *,
    required_card_frames: bool = False,
) -> None:
    """Substitute one native result in chosen calls, keeping healthy rows native."""
    native = env.native
    calls = 0

    class FailingProjection:
        def __getattr__(self, name: str) -> Any:
            return getattr(native, name)

        def _scene_rows(
            self, mask: list[bool], capacity: int, overflow: str, card_frames: bool
        ) -> tuple[dict[str, bytes], list[tuple[int, str, str]]]:
            nonlocal calls
            calls += 1
            slot = reads.get(calls)
            if slot is None or card_frames != required_card_frames:
                return native._scene_rows(mask, capacity, overflow, card_frames)
            assert mask[slot]
            readable = mask.copy()
            readable[slot] = False
            tables, failures = native._scene_rows(
                readable, capacity, overflow, card_frames
            )
            return tables, [*failures, (slot, WORD, ERROR)]

    monkeypatch.setattr(env, "native", FailingProjection())


def test_scene_replays_unreadable_decision_with_captured_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    space = SceneSpace(card_frames=True)
    errors = GameErrorPolicy()
    ledger, _ = open_ledger(tmp_path / "attempts.jsonl", errors)
    record = Mock(wraps=partial(append_attempt, ledger, context={}))
    with TorchBackend().runtime.scoped(1, "float32", "cpu"):
        agent = ScenePolicy(16, 2, depth=1, space=space, card_frames=True)
        collector = open_collector(
            space,
            Match(),
            Reward(RewardConfig()),
            num_envs=1,
            seed=609,
            opponent_mode="self",
            numerics=CollectionSession(device="cpu", seed=609),
            game_errors=errors,
            record_attempt=record,
        )
        try:
            unreadable_slots(
                collector._env, monkeypatch, {2: 0}, required_card_frames=True
            )
            with pytest.raises(GameErrorLimit, match="unreadable_game_rate_exceeded"):
                collect(collector, agent, 2)
        finally:
            close_collector(collector)

    entry = json.loads(ledger.path.read_bytes())
    attempt = GameAttempt.model_validate(entry["attempt"])
    assert len(attempt.actions) == 1
    assert attempt.outcome == "unreadable"

    projected_layouts: list[bool] = []

    def reject_word(env: managym.Env, count: int, *, card_frames: bool) -> _Scene:
        projected_layouts.append(card_frames)
        if card_frames:
            raise managym.AgentError(ERROR)
        return _scene(env, count, card_frames=card_frames)

    monkeypatch.setattr(scene_rows, "_scene", reject_word)
    _, captured = record.call_args.args
    assert game_errors.replay_attempt(captured)["matches_error"]
    monkeypatch.setattr(
        sys, "argv", ["game_errors", str(ledger.path), "--attempt", "1", "--worker"]
    )
    game_errors.main()
    replay = json.loads(capsys.readouterr().out)
    assert projected_layouts == [True, True]
    assert replay["status"] == "failed"
    assert replay["matches_runtime"]
    assert replay["at_retained_failure"]
    assert replay["matches_binding"]
    assert replay["matches_error"]
    assert replay["error"] == ERROR

    legacy = tmp_path / "legacy.jsonl"
    legacy.write_text(json.dumps({**entry, "context": {}}) + "\n")
    monkeypatch.setattr(
        sys, "argv", ["game_errors", str(legacy), "--attempt", "1", "--worker"]
    )
    game_errors.main()
    replay = json.loads(capsys.readouterr().out)
    assert projected_layouts == [True, True, False]
    assert replay["status"] == "advanced"
    assert replay["matches_binding"]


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
