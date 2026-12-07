"""CUDA forward compilation gating, state/EMA isolation, and Dynamo recompile hygiene."""

from copy import deepcopy
import logging
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import nn

from manabot.backends.torch import compile as torch_compile, runtime as torch_runtime
from manabot.backends.torch.checkpoint import load_checkpoint, save_checkpoint
from manabot.backends.torch.collection import CollectionSession
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.packed_gru import packed_gru_schedule
from manabot.backends.torch.policy import ActorCritic, PolicyInference
from manabot.backends.torch.state import (
    adam_state,
    load_adam,
    load_policy_arrays,
    policy_arrays,
)
from manabot.env.match import Match, Reward
from manabot.env.observation import ObservationSpace
from manabot.infra.config import RewardConfig
from manabot.policy.prepare import pack
from manabot.training.rollout import collection
from manabot.training.rollout.collection import close_collector, collect, open_collector
from tests.fixtures.layouts import layout
from tests.model.policy_fixture import recipe
from tests.model.prepared_routes import device_input
from tests.model.test_inference import _policy


def _make_agent(
    *,
    decision_memory: str = "none",
) -> tuple[ActorCritic, ObservationSpace, Match]:
    torch.manual_seed(41)
    config = recipe()
    config.agent.value_aggregation = "masked_mean"
    if decision_memory != "none":
        config.agent.decision_memory = decision_memory  # type: ignore[assignment]
        config.observation.max_decision_records = 16
        config.observation.max_decision_reference_details = 256
        config.observation.max_decision_references = 64
        config.observation.max_decision_members = 64
    space = ObservationSpace(config.observation)
    agent = ActorCritic(space, config.agent)
    return agent, space, Match(config.match)


def test_cpu_and_fresh_policy_never_compile() -> None:
    agent, space, match = _make_agent()
    assert agent._compile_forward is False

    learner = Learner(agent, "cpu", minibatch_rows=2, compile_forward=True)
    assert learner.agent._compile_forward is False

    collector = open_collector(
        space,
        match,
        Reward(RewardConfig()),
        num_envs=2,
        seed=7,
        opponent_mode="self",
        numerics=CollectionSession(device="cpu", seed=7),
    )
    try:
        obs = device_input(agent, collection._retain_obs_rows(collector, np.arange(2)))
    finally:
        close_collector(collector)

    agent._compile_forward = True
    with patch("manabot.backends.torch.policy.run_compiled_forward") as compiled:
        logits, values = agent.forward_distribution(obs)
    compiled.assert_not_called()
    assert torch.isfinite(values).all()
    assert torch.isfinite(logits[obs.legal]).all()


def test_compile_controls_respect_eager_scope_and_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MANABOT_TORCH_COMPILE", raising=False)
    assert torch_compile.compilation_allowed() is True

    with torch_compile.eager_forward():
        assert torch_compile.compilation_allowed() is False
    assert torch_compile.compilation_allowed() is True

    with pytest.raises(RuntimeError):
        with torch_compile.eager_forward():
            assert torch_compile.compilation_allowed() is False
            raise RuntimeError("boom")
    assert torch_compile.compilation_allowed() is True

    for disabled in ("0", "false", "no", "off", "FALSE"):
        monkeypatch.setenv("MANABOT_TORCH_COMPILE", disabled)
        assert torch_compile.compilation_allowed() is False
    monkeypatch.setenv("MANABOT_TORCH_COMPILE", "1")
    assert torch_compile.compilation_allowed() is True


def test_inductor_thread_cap_respects_env_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch._inductor.config as inductor_config

    original = inductor_config.compile_threads
    try:
        monkeypatch.delenv("TORCHINDUCTOR_COMPILE_THREADS", raising=False)
        inductor_config.compile_threads = 32
        torch_compile._configure_inductor_threads()
        assert inductor_config.compile_threads == 4

        monkeypatch.setenv("TORCHINDUCTOR_COMPILE_THREADS", "12")
        inductor_config.compile_threads = 12
        torch_compile._configure_inductor_threads()
        assert inductor_config.compile_threads == 12
    finally:
        inductor_config.compile_threads = original


def test_compiled_forward_preserves_state_dict_ema_guards_and_continuation(
    tmp_path: Path,
) -> None:
    """Real Dynamo tracing on CPU (backend='eager') verifies compilation contracts."""
    agent, space, match = _make_agent()
    collector = open_collector(
        space,
        match,
        Reward(RewardConfig()),
        num_envs=2,
        seed=13,
        opponent_mode="self",
        numerics=CollectionSession(device="cpu", seed=13),
    )
    try:
        raw_obs = collection._retain_obs_rows(collector, np.arange(2))
    finally:
        close_collector(collector)

    eager_obs = device_input(agent, raw_obs)
    with torch.no_grad():
        ref_logits, ref_values = agent.forward_distribution(eager_obs)

    expected_keys = list(agent.state_dict().keys())
    expected_params = [id(p) for p in agent.parameters()]
    expected_modules = [name for name, _ in agent.named_modules()]

    # Patch only the Inductor backend to "eager" so Dynamo traces the real
    # forward body on CPU without needing a CUDA device.
    original_compile = torch.compile

    def cpu_dynamo_compile(fn, **kwargs):
        assert kwargs == {"backend": "inductor", "dynamic": True}
        return original_compile(fn, backend="eager", dynamic=True)

    torch._dynamo.reset()
    torch_compile._COMPILED_FORWARDS.clear()

    agent._compile_forward = True
    with patch(
        "manabot.backends.torch.compile.torch.compile", side_effect=cpu_dynamo_compile
    ):
        # Invoke the compiled path directly for no_grad and grad_enabled.
        fn_eval = torch_compile.compiled_forward_body(
            agent, type(agent)._forward_distribution_body, grad_enabled=False
        )
        fn_train = torch_compile.compiled_forward_body(
            agent, type(agent)._forward_distribution_body, grad_enabled=True
        )
        assert fn_eval is not fn_train

        with torch.no_grad():
            got_logits, got_values = fn_eval(agent, eager_obs, None)
        torch.testing.assert_close(got_logits, ref_logits)
        torch.testing.assert_close(got_values, ref_values)

        # state_dict, parameter identities, and module tree stay identical.
        assert list(agent.state_dict().keys()) == expected_keys
        assert [id(p) for p in agent.parameters()] == expected_params
        assert [name for name, _ in agent.named_modules()] == expected_modules

        # deepcopy(ema) gets its own compiled handle and uses its own weights.
        ema = deepcopy(agent)
        assert ema._compile_forward is True
        assert ema not in torch_compile._COMPILED_FORWARDS
        with torch.no_grad():
            for param in ema.parameters():
                param.add_(0.25)
            ema_fn = torch_compile.compiled_forward_body(
                ema, type(ema)._forward_distribution_body, grad_enabled=False
            )
            assert ema_fn is not fn_eval
            ema_logits, ema_values = ema_fn(ema, eager_obs, None)
            ema_ref_logits, ema_ref_values = ema._forward_distribution_body(
                eager_obs, None
            )
        torch.testing.assert_close(ema_logits, ema_ref_logits)
        torch.testing.assert_close(ema_values, ema_ref_values)
        assert not torch.allclose(ema_values, ref_values)

        # Compiled backward + Adam step preserves optimizer parameter identity
        # and continuation state restores cleanly into a fresh learner.
        learner = Learner(agent, "cpu", minibatch_rows=2, compile_forward=False)
        logits, values = fn_train(learner.agent, eager_obs, None)
        loss = logits[eager_obs.legal].square().mean() + values.square().mean()
        learner.step(loss, max_grad_norm=1.0)
        assert [id(p) for p in learner.agent.parameters()] == expected_params

        saved_adam = adam_state(learner, step=1)
        saved_weights = policy_arrays(learner.agent)
        restored_agent, _, _ = _make_agent()
        restored_learner = Learner(restored_agent, "cpu", minibatch_rows=2)
        load_policy_arrays(restored_learner.agent, saved_weights)
        load_adam(restored_learner, saved_adam)
        with torch.no_grad():
            l1, v1 = learner.agent._forward_distribution_body(eager_obs, None)
            l2, v2 = restored_learner.agent._forward_distribution_body(eager_obs, None)
        torch.testing.assert_close(l1, l2)
        torch.testing.assert_close(v1, v2)

        # Checkpoint save/load exports clean weights and restores eager.
        ckpt = tmp_path / "policy.safetensors"
        save_checkpoint(
            learner.agent,
            space,
            ckpt,
            player_configs=match.to_rust(),
        )
        loaded, _ = load_checkpoint(str(ckpt))
        assert loaded._compile_forward is False
        with torch.no_grad():
            ll, lv = loaded.forward_distribution(eager_obs)
        torch.testing.assert_close(ll, l1)
        torch.testing.assert_close(lv, v1)

        # PolicyInference guards still run before the body.
        with PolicyInference(agent) as inference:
            guarded_obs = inference.prepare(raw_obs)
        with pytest.raises(RuntimeError, match="closed"):
            agent.forward_distribution(guarded_obs)

        # Debug mode stays eager and populates last_raw_logits.
        agent.debug = True
        with torch.no_grad():
            agent.forward_distribution(eager_obs)
        assert agent.last_raw_logits is not None


def test_packed_gru_schedule_avoids_dynamo_recompiles() -> None:
    torch.manual_seed(5)
    gru = nn.GRU(16, 16, batch_first=True)

    def step(tokens: torch.Tensor, schedule) -> torch.Tensor:
        out, hidden = packed_gru_schedule(gru, tokens * 2.0, schedule)
        return out.square().mean() + hidden.square().mean()

    compiled = torch.compile(step, backend="eager", dynamic=True)
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()

    schedules = [
        [4, 3, 2],
        [4, 3, 2, 1],
        [5, 4],
        [3, 3, 2, 2, 1],
        [6, 5, 4, 3, 2, 1],
        [2, 2, 2, 2, 2, 2, 2],
        [7, 1],
        [5, 5, 4, 3, 2, 2, 1, 1],
        [9],
        [3, 2, 2, 1, 1, 1, 1, 1, 1],
    ]
    for lengths in schedules:
        sched = pack(lengths)
        sched_t = type(sched)(
            gather=torch.from_numpy(sched.gather),
            sizes=sched.sizes,
            unpack=torch.from_numpy(sched.unpack),
            restore=torch.from_numpy(sched.restore),
            lengths=sched.lengths,
        )
        tokens = torch.randn(sum(lengths), 16, requires_grad=True)
        gru.zero_grad()
        loss = compiled(tokens, sched_t)
        loss.backward()
        assert tokens.grad is not None and torch.isfinite(tokens.grad).all()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in gru.parameters()
        )

    # Pre-break + post-break frames compile once; no recompile per len(sizes).
    assert torch._dynamo.utils.counters["frames"]["total"] <= 4


def test_compiled_inference_on_bucketed_checkpoint_rows() -> None:
    threads = torch.get_num_threads()
    try:
        case = _policy(semantic=True)
        agent = case.agent.eval()
        host = agent.prepare(case.obs, inference=True, layout=layout(bucketed=True))
        assert isinstance(host.bucket_needs, np.ndarray)
        assert host.bucketed
        with torch.inference_mode():
            agent.cache_programs()
            obs = device_input(agent, host)
            expected = agent.forward_distribution(obs)
            forward = torch.compile(
                type(agent)._forward_distribution_body, backend="eager", dynamic=True
            )
            actual = forward(agent, obs, agent._prepared_programs(obs))
        torch.testing.assert_close(actual, expected)
    finally:
        torch._dynamo.reset()
        torch.set_num_threads(threads)


def test_decision_memory_gru_compiles_with_exact_quota_rollout() -> None:
    """Decision-memory GRU folds run cleanly under Dynamo without schedule recompiles."""
    agent, space, match = _make_agent(decision_memory="gru")
    collector = open_collector(
        space,
        match,
        Reward(RewardConfig()),
        num_envs=2,
        execution_rows=2,
        seed=29,
        opponent_mode="self",
        batch_closure="exact-quota",
        numerics=CollectionSession(device="cpu", seed=29),
    )
    try:
        rollout = collect(collector, agent, num_steps=4)
        obs = device_input(agent, rollout.observation_selection)
    finally:
        close_collector(collector)

    with torch.no_grad():
        ref_logits, ref_values = agent.forward_distribution(obs)

    torch._dynamo.reset()
    compiled = torch.compile(
        type(agent)._forward_distribution_body, backend="eager", dynamic=True
    )
    logits, values = compiled(agent, obs, None)
    torch.testing.assert_close(logits, ref_logits)
    torch.testing.assert_close(values, ref_values)
    loss = logits[obs.legal].square().mean() + values.square().mean()
    loss.backward()
    assert agent.decision_memory is not None and agent.decision_memory.gru is not None
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in agent.decision_memory.gru.parameters()
    )


def test_compiled_inference_on_bucketed_rows_matches_eager() -> None:
    """Host-only `bucket_needs` never reaches a Dynamo guard under inference mode."""
    agent, space, match = _make_agent()
    agent.eval()
    collector = open_collector(
        space,
        match,
        Reward(RewardConfig()),
        num_envs=2,
        execution_rows=2,
        seed=31,
        opponent_mode="self",
        numerics=CollectionSession(device="cpu", seed=31, layout=layout(bucketed=True)),
    )
    try:
        rollout = collect(collector, agent, num_steps=6)
        selections = [rollout.observations(np.arange(n)).observation for n in (2, 6)]
    finally:
        close_collector(collector)

    prior = torch.fx.experimental._config.use_duck_shape
    torch._dynamo.reset()
    try:
        torch_compile._configure_dynamic_shapes()
        compiled = torch.compile(
            type(agent)._forward_distribution_body, backend="eager", dynamic=True
        )
        for selection in selections * 2:
            obs = device_input(agent, selection, layout=layout(bucketed=True))
            assert obs.bucket_needs is not None
            with torch.inference_mode():
                ref_logits, ref_values = agent.forward_distribution(obs)
                logits, values = compiled(agent, obs, None)
            torch.testing.assert_close(logits, ref_logits)
            torch.testing.assert_close(values, ref_values)
    finally:
        torch.fx.experimental._config.use_duck_shape = prior
        torch._dynamo.reset()


def test_grown_buckets_do_not_recompile_the_bucket_axes() -> None:
    """Without duck sizing, a growing bucket never specializes against a model width."""
    agent, space, match = _make_agent()
    agent.eval()
    collector = open_collector(
        space,
        match,
        Reward(RewardConfig()),
        num_envs=4,
        execution_rows=4,
        seed=31,
        opponent_mode="self",
        numerics=CollectionSession(device="cpu", seed=31, layout=layout(bucketed=True)),
    )
    try:
        rollout = collect(collector, agent, num_steps=24)
        selections = [
            rollout.observations(np.arange(n)).observation
            for n in (2, 5, 12, 40, 90, 96)
        ]
    finally:
        close_collector(collector)

    reasons: list[str] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            reasons.append(record.getMessage())

    handler = Capture()
    logger = logging.getLogger("torch._dynamo")
    prior = torch.fx.experimental._config.use_duck_shape
    torch._dynamo.reset()
    torch._logging.set_logs(recompiles=True)
    logger.addHandler(handler)
    try:
        torch_compile._configure_dynamic_shapes()
        compiled = torch.compile(
            type(agent)._forward_distribution_body, backend="eager", dynamic=True
        )
        for selection in selections:
            obs = device_input(agent, selection, layout=layout(bucketed=True))
            with torch.inference_mode():
                compiled(agent, obs, None)
    finally:
        logger.removeHandler(handler)
        torch._logging.set_logs()
        torch.fx.experimental._config.use_duck_shape = prior
        torch._dynamo.reset()

    assert any("size mismatch at index 0" in r for r in reasons), reasons
    mismatches = [r for r in reasons if re.search(r"size mismatch at index [1-9]", r)]
    assert not mismatches, mismatches


def test_public_definitions_adds_each_named_row_once() -> None:
    agent, _, _ = _make_agent()
    names = agent.name_candidates
    assert names is not None
    names.onto_definitions = True
    assert names._public_rows is not None
    programs = torch.zeros(
        int(names._public_rows.max()) + 1, names.embedding.embedding_dim
    )
    expected = programs.clone()
    for name, row in zip(names._public_names.tolist(), names._public_rows.tolist()):
        expected[row] += names.embedding.weight[name]
    torch.testing.assert_close(names.public_definitions(programs), expected)


def test_prepare_teacher_enables_compile_only_on_cuda() -> None:
    agent, _, _ = _make_agent()
    agent.train()
    cpu_teacher = torch_runtime.prepare_teacher(agent, "cpu")
    assert cpu_teacher is agent
    assert not cpu_teacher.training
    assert cpu_teacher._compile_forward is False

    # Simulate CUDA placement without requiring GPU hardware on the test host.
    with patch.object(ActorCritic, "to", return_value=agent):
        cuda_teacher = torch_runtime.prepare_teacher(agent, "cuda")
        assert not cuda_teacher.training
        assert cuda_teacher._compile_forward is True

        eager_teacher = torch_runtime.prepare_teacher(
            agent, "cuda", compile_forward=False
        )
        assert eager_teacher._compile_forward is False
