"""Exercise Scene through native self-play, rollout admission and Adam."""

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

from etude.train.state import read_state
import numpy as np
from pydantic import ValidationError
import pytest
import torch

from experiments import tla_frontier, tla_scene_timing
import manabot.backends.torch as torch_backend
from manabot.backends.torch import learner as torch_learner
from manabot.backends.torch.arrays import array_fields, on_device
from manabot.backends.torch.checkpoint import TorchBackend
from manabot.backends.torch.collection import CollectionSession
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.packed_gru import packed_gru
from manabot.backends.torch.rl import policy_logs
from manabot.backends.torch.rollout import AdmittedRollout
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.env.failures import CaptureScope, RecordedVectorEnv, capture_scope
from manabot.env.match import Match, Reward
from manabot.infra.config import RewardConfig
from manabot.infra.profiler import Profiler
from manabot.recipes.builders import gray_ogre_self_play
from manabot.scene import rows as scene_rows
from manabot.scene.config import SceneConfig
from manabot.scene.input import PreparedScene, ProgramTable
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
from manabot.training.updates.targets import compute_batch_targets
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _scene
from managym.decision import DecisionFrame
from managym.recording import GameRecord
from tests.fixtures.training_records import recording
from tests.training.test_two_seat_learning import _agent, _collector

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


def _parity_rows() -> tuple[SceneRows, SceneRows]:
    warm = SceneRows.from_scene(_scene(priority_root((), ("Island",))), 64)
    env = priority_root(("Opt", "Unsummon"), ("Island", "Island", "Hill Giant"))
    before = _scene(env)
    opening_offers = DecisionFrame.from_json(env.semantic_decision_frame_json()).offers
    opt = next(
        offer["id"]
        for offer in opening_offers
        if offer.get("public_commitment") == {"kind": "cast", "card": "Opt"}
    )
    env.step(opt)
    for offer in DecisionFrame.from_json(env.semantic_decision_frame_json()).offers:
        if offer["verb"] == "pay_cost":
            env.step(offer["id"])
            break
    opening = PackedScenes.from_scenes([before]).row(0)
    scry = PackedScenes.from_scenes([_scene(env)]).row(0)
    return warm, SceneRows((scry, opening, scry, opening) * 4, 64)


def _parity_policy(size: tla_frontier.SizeLabel) -> ScenePolicy:
    torch.manual_seed(609)
    network = tla_frontier.model(size)
    return ScenePolicy(
        network.hidden_dim,
        network.num_attention_heads,
        depth=network.attention_layers,
    )


@pytest.mark.parametrize("size", tla_frontier.SIZES)
@pytest.mark.parametrize(
    ("device", "precision", "atol"),
    [
        ("cpu", "float32", 1e-6),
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
    size: tla_frontier.SizeLabel,
    device: str,
    precision: Precision,
    atol: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if device == "cpu":
        monkeypatch.setattr(torch_learner, "_use_fused_adam", lambda *_: True)
    warm, rows = _parity_rows()
    with TorchBackend().runtime.scoped(1, precision, device):
        model = _parity_policy(size)
        shape = f"w{model.config.width}l{model.config.depth}"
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
                f"{shape} {device} {precision}, fused Adam steps {step}: "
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


def _parity_trace(
    model: ScenePolicy,
    inputs: PreparedScene[torch.Tensor],
    forward: Callable[[], tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    trace: dict[str, torch.Tensor] = {}

    def record(
        name: str,
    ) -> Callable[[torch.nn.Module, tuple[object, ...], torch.Tensor], None]:
        def capture(
            module: torch.nn.Module, args: tuple[object, ...], output: torch.Tensor
        ) -> None:
            trace[name] = output.detach().float().cpu()

        return capture

    with ExitStack() as stack:
        modules = dict(model.named_modules())
        for name in (
            "printed_norm",
            "text_norm",
            "column_norm",
            "edge_norm",
            *(
                f"blocks.{depth}.{key}"
                for depth in range(model.config.depth)
                for key in ("attention_norm", "qkv", "output", "mlp")
            ),
            "norm",
            "value_node",
            "value.0",
            "value.2",
        ):
            hook = modules[name].register_forward_hook(record(name))
            stack.callback(hook.remove)
        logits, values = forward()
    logs = policy_logs(logits.float(), inputs.legal, check_numerics=True)
    trace["legal_logs"] = logs.detach().cpu()
    trace["values"] = values.detach().float().reshape(-1).cpu()
    return trace


def _printing_gru_errors(
    model: ScenePolicy,
    warm: ProgramTable[torch.Tensor],
    joint: ProgramTable[torch.Tensor],
) -> None:
    gru = model.gru
    assert gru is not None
    assert warm.gru_gather is not None and joint.gru_gather is not None
    warm_tokens, joint_tokens = (
        model.words(table.words) + model.number(table.numbers.unsqueeze(-1))
        for table in (warm, joint)
    )
    count = len(warm_tokens)
    torch.testing.assert_close(warm_tokens, joint_tokens[:count], atol=0, rtol=0)
    for allow_tf32 in (True, False):
        with torch.backends.cudnn.flags(
            enabled=None,
            benchmark=None,
            benchmark_limit=None,
            deterministic=None,
            allow_tf32=allow_tf32,
            fp32_precision=None,
            depthwise_kernel=None,
        ):
            warm_states, joint_states = (
                tokens.index_copy(0, gather, packed_gru(gru, tokens[gather], sizes)[0])
                for tokens, gather, sizes in (
                    (warm_tokens, warm.gru_gather, warm.gru_sizes),
                    (joint_tokens, joint.gru_gather, joint.gru_sizes),
                )
            )
        print(
            f"cuDNN TF32 {allow_tf32}: max printing token input error 0, "
            f"max packed GRU state error "
            f"{(warm_states - joint_states[:count]).abs().max().item():.8g}"
        )


@pytest.mark.parametrize("size", tla_frontier.SIZES)
@pytest.mark.parametrize(
    ("device", "precision", "atol"),
    [
        ("cpu", "float32", 1e-6),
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
def test_scene_critic_attribution(
    size: tla_frontier.SizeLabel, device: str, precision: Precision, atol: float
) -> None:
    warm, rows = _parity_rows()
    with TorchBackend().runtime.scoped(1, precision, device):
        model = _parity_policy(size)
        learner = Learner(
            model, device, minibatch_rows=16, execution_rows=16, precision=precision
        )
        session = CollectionSession(device=device, seed=609, precision=precision)
        host = model.prepare_admitted(rows)
        host_warm = model.prepare_rows(warm, prepare_cards=False)
        digest = sha256()
        for inputs in (host_warm, host):
            for name, array in array_fields(inputs, np.ndarray).items():
                digest.update(f"{name} {array.shape} {array.dtype}\0".encode())
                digest.update(array.tobytes())
        print(
            f"{size} {device} {precision}, inputs {digest.hexdigest()}, "
            f"weights {tla_scene_timing.weight_digest(model)}"
        )
        admitted = on_device(host, device)
        table = admitted.programs
        assert table.card_batch is not None
        definitions = table.card_definitions
        if device == "cuda":
            warm_table = on_device(model.prepare_admitted(warm), device).programs
            assert warm_table.card_batch is not None
            with torch.no_grad(), learner.forward_precision():
                _printing_gru_errors(
                    model, warm_table.card_batch.programs, table.card_batch.programs
                )
        with learner.forward_precision():
            joint = model.encode_printings(definitions, table.card_batch)
        assert model.training and joint.requires_grad

        with session.scope(model) as collection:
            collection.sample(warm, Profiler())
            sampled = collection.sample(rows, Profiler())
            collector_inputs = collection._prepare(rows)
            assert isinstance(collector_inputs, PreparedScene)
            forward = collection.inference.forward_distribution
            with torch.no_grad(), learner.forward_precision():
                cached = collection.inference.encode_printings(definitions)
                warmed = _parity_trace(
                    model, collector_inputs, partial(forward, collector_inputs)
                )
            print(
                "printing max errors",
                list(
                    zip(
                        definitions,
                        (cached - joint.detach()).abs().amax(1).tolist(),
                        strict=True,
                    )
                ),
            )
            with (
                patch.object(
                    collection.inference,
                    "encode_printings",
                    return_value=joint.detach(),
                ) as encode,
                torch.no_grad(),
                learner.forward_precision(),
            ):
                fixed = _parity_trace(
                    model, collector_inputs, partial(forward, collector_inputs)
                )
            encode.assert_called_once_with(definitions)

        with torch.no_grad(), learner.forward_precision():
            no_grad = _parity_trace(
                model, admitted, partial(model.forward_distribution, admitted)
            )
        with learner.forward_precision():
            grad = _parity_trace(
                model, admitted, partial(model.forward_distribution, admitted)
            )

        legal = admitted.legal.cpu()
        torch.testing.assert_close(
            torch.from_numpy(sampled.values), warmed["values"], atol=atol, rtol=0
        )
        for label, comparison in (
            ("warmed", warmed),
            ("joint", fixed),
            ("no_grad", no_grad),
        ):
            print(
                f"{label} learner stage errors",
                {
                    name: (value - grad[name]).abs().max().item()
                    for name, value in comparison.items()
                    if name != "legal_logs"
                },
            )
            errors = (comparison["legal_logs"] - grad["legal_logs"]).abs()
            print(
                f"{label} per-position [index, learner value, compared value, max legal log error]",
                [
                    (
                        index,
                        value,
                        comparison["values"][index].item(),
                        errors[index, legal[index]].max().item(),
                    )
                    for index, value in enumerate(grad["values"].tolist())
                ],
            )
            for name in comparison:
                valid = legal if name == "legal_logs" else ...
                assert torch.isfinite(comparison[name][valid]).all()


def test_learner_trace_uses_first_execution_chunk_after_filtering(
    tmp_path: Path,
) -> None:
    config = tla_scene_timing.reading(
        tla_scene_timing.TimingConfig(device="cpu"),
        tla_scene_timing.Arm("v11", 1, 4),
    ).model_copy(update={"trace_out": tmp_path})
    learning = DampedPolicyLearning(
        gradient="damped_policy", filter_scope="actor_critic"
    )
    with TorchBackend().runtime.scoped(1, "float32", "cpu"):
        agent = _agent()
        collector = _collector(agent)
        try:
            batch = collect(collector, agent, 1)
        finally:
            close_collector(collector)
        learner = Learner(agent, "cpu", minibatch_rows=4, execution_rows=4)
        targets = compute_batch_targets(
            torch_backend, learner, AdmittedRollout(agent, batch), learning
        )
        # Admission sees [1, 4, 7] together. The original window ends before 4.
        selected = torch.zeros_like(targets.selected)
        selected.flatten()[[1, 4, 7]] = True
        with (
            patch.object(tla_scene_timing, "trace_minibatch") as trace,
            tla_scene_timing.trace_learner(config),
        ):
            result = update_damped_iteration(
                torch_backend,
                learner,
                batch,
                learning,
                1,
                targets=replace(targets, selected=selected),
            )
        assert result["numerical"]["optimizer_steps"] == 2
        trace.assert_called_once()
        np.testing.assert_array_equal(trace.call_args.args[3], [1])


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
