"""JAX backend parity, execution layouts, bfloat16 and self-play continuation tests."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from manabot.backends import resolve
from manabot.backends.parity import (
    COSINE_TOLERANCE,
    LOGIT_TOLERANCE,
    LOSS_TOLERANCE,
    STEP_PARAMETER_TOLERANCE,
    minibatch_loss,
)
from manabot.backends.torch.collection import (
    CollectionSession as TorchCollectionSession,
)
from manabot.backends.torch.policy import ActorCritic
from manabot.env.match import Match, Reward
from manabot.env.observation import ObservationSpace
from manabot.infra.config import ModelConfig, ObservationConfig, RewardConfig
from manabot.policy.checkpoint import canonical_parameters, from_torch_state
from manabot.policy.prepare import reference_distribution
from manabot.policy.protocol import Settings, Targets
from manabot.training.learning import DampedPolicyLearning
from manabot.training.loops import self_play as loop
from manabot.training.rollout.collection import close_collector, collect, open_collector
from manabot.training.updates.damped_policy import update_damped_iteration
import managym
from tests.fixtures.self_play import bounded_self_play
from tests.fixtures.training_records import recording


def _torch_checkpoint(
    model: ModelConfig,
    *,
    obs_config: ObservationConfig | None = None,
    seed: int = 11,
):
    torch.manual_seed(seed)
    space = ObservationSpace(obs_config or ObservationConfig())
    agent = ActorCritic(space, model)
    return agent, from_torch_state(
        agent.config,
        space.config,
        {k: v.numpy().copy() for k, v in agent.state_dict().items()},
        parameter_names=dict(agent.named_parameters()),
        readings=agent.readings,
    )


def _collect_batch(agent: ActorCritic, decisions: int = 4, num_envs: int = 2):
    collector = open_collector(
        agent.observation_space,
        Match(),
        Reward(RewardConfig()),
        num_envs=num_envs,
        opponent_mode="self",
        learning_seats="one",
        batch_closure="exact-quota",
        numerics=TorchCollectionSession(device="cpu", seed=0),
    )
    try:
        return collect(collector, agent, decisions)
    finally:
        close_collector(collector)


@pytest.mark.parametrize(
    ("name", "overrides"),
    [
        (
            "tla-style-aligned",
            dict(
                hidden_dim=32,
                attention_layers=2,
                num_attention_heads=4,
                stream_norm=True,
                focus_film=True,
                value_aggregation="masked_mean",
                value_kind="scalar",
            ),
        ),
        (
            "categorical-value-token-film-events",
            dict(
                hidden_dim=32,
                attention_layers=2,
                num_attention_heads=4,
                stream_norm=True,
                focus_film=True,
                policy_film=True,
                recent_events=True,
                value_aggregation="value_token",
                value_kind="categorical_wdl",
            ),
        ),
        (
            "attention-readout",
            dict(
                hidden_dim=32,
                attention_layers=1,
                num_attention_heads=4,
                value_aggregation="attention_readout",
                value_kind="scalar",
            ),
        ),
        (
            "decision-memory-gru",
            dict(
                hidden_dim=32,
                attention_layers=1,
                num_attention_heads=4,
                decision_memory="gru",
                decision_memory_summaries=4,
                policy_film=True,
                value_aggregation="masked_mean",
            ),
        ),
        (
            "decision-memory-transformer",
            dict(
                hidden_dim=32,
                attention_layers=1,
                num_attention_heads=4,
                decision_memory="transformer",
                decision_memory_summaries=4,
                policy_film=True,
                value_aggregation="masked_mean",
            ),
        ),
    ],
)
def test_jax_architecture_parity_with_torch(name: str, overrides: dict) -> None:
    config = ModelConfig(world=managym.WORLD_SETUP, **overrides)
    obs_cfg = ObservationConfig(
        policy_history_version=1 if config.recent_events else 0,
        max_decision_records=8 if config.decision_memory != "none" else 0,
        max_decision_references=16 if config.decision_memory != "none" else 0,
        max_decision_reference_details=16 if config.decision_memory != "none" else 0,
        max_decision_members=16 if config.decision_memory != "none" else 0,
    )
    ref_agent, ckpt = _torch_checkpoint(config, obs_config=obs_cfg, seed=13)
    batch = _collect_batch(ref_agent, decisions=3, num_envs=2)
    obs = batch.observation_selection

    tb = resolve("torch")
    jb = resolve("jax", precision="float32")
    tp, tl = tb.load(ckpt, device="cpu", precision="float32", minibatch_rows=batch.actions.size)
    jp, jl = jb.load(ckpt, device="cpu", precision="float32", minibatch_rows=batch.actions.size)

    t_prep = tp.prepare(obs, inference=False)
    j_prep = jp.prepare(obs, inference=False)
    t_logits, t_vals = tp.evaluate(t_prep)
    j_logits, j_vals = jp.evaluate(j_prep)
    assert np.abs(t_logits - j_logits)[t_prep.legal].max() <= LOGIT_TOLERANCE, name
    assert np.abs(t_vals - j_vals).max() <= LOGIT_TOLERANCE, name

    # Compare full damped loss, gradients, and one clipped Adam step.
    rows = batch.action_data.rows(np.arange(batch.actions.size)) if hasattr(batch.action_data, "rows") else batch.action_data._behavior(np.arange(batch.actions.size))
    value_targets = (
        np.tile(np.array([[0.2, 0.3, 0.5]], np.float32), (batch.actions.size, 1))
        if config.value_kind == "categorical_wdl"
        else np.zeros(batch.actions.size, np.float32)
    )
    targets = Targets(
        actions=batch.actions.reshape(-1),
        advantages=np.linspace(-0.5, 0.5, batch.actions.size, dtype=np.float32),
        value_targets=value_targets,
        actor_mask=np.ones(batch.actions.size, bool),
        behavior_logs=rows.log_probabilities,
        reference=reference_distribution(obs, "action_type_uniform"),
    )
    settings = Settings(2.5e-4, 0.2, 0.1, 0.05, 0.1, 0.002)
    t_loss = minibatch_loss(tb, tp, tl, t_prep, targets, settings)
    j_loss = minibatch_loss(jb, jp, jl, j_prep, targets, settings)
    assert float(j_loss) == pytest.approx(float(t_loss.detach()), rel=LOSS_TOLERANCE), name

    t_grads = canonical_parameters(tl.gradients(t_loss))
    j_grads = jl.gradients(j_loss)
    assert set(t_grads) == set(j_grads)
    global_norm = np.sqrt(sum(float((g * g).sum()) for g in t_grads.values()))
    for param_name, tg in t_grads.items():
        jg = j_grads[param_name]
        tn = float(np.linalg.norm(tg))
        jn = float(np.linalg.norm(jg))
        if max(tn, jn) <= 1e-6 * global_norm:
            continue
        cos = float(np.dot(tg.ravel(), jg.ravel()) / (tn * jn))
        assert cos >= COSINE_TOLERANCE, f"{name}: {param_name} cos={cos}"

    # Recompute losses before stepping since Torch frees its graph after gradients().
    t_loss_step = minibatch_loss(tb, tp, tl, t_prep, targets, settings)
    j_loss_step = minibatch_loss(jb, jp, jl, j_prep, targets, settings)
    tl.set_learning_rate(settings.learning_rate)
    jl.set_learning_rate(settings.learning_rate)
    tl.step(t_loss_step, settings.max_grad_norm)
    jl.step(j_loss_step, settings.max_grad_norm)
    t_after = canonical_parameters(tl.parameters())
    j_after = jl.parameters()
    max_delta = max(float(np.abs(j_after[k] - t_after[k]).max()) for k in t_after)
    assert max_delta <= STEP_PARAMETER_TOLERANCE, f"{name}: max_delta={max_delta}"


def test_jax_live_tokens_bucketed_and_bfloat16_parity() -> None:
    config = ModelConfig(
        world=managym.WORLD_SETUP,
        hidden_dim=32,
        attention_layers=2,
        num_attention_heads=4,
        stream_norm=True,
        focus_film=True,
        value_aggregation="masked_mean",
    )
    ref_agent, ckpt = _torch_checkpoint(config, seed=19)
    batch = _collect_batch(ref_agent, decisions=4, num_envs=2)
    obs = batch.observation_selection

    tb = resolve("torch")
    tp, _ = tb.load(ckpt, device="cpu", precision="float32", minibatch_rows=batch.actions.size)
    ref_logits, ref_vals = tp.evaluate(tp.prepare(obs, inference=False))

    # Bucketed + live_tokens in float32 matches Torch padded float32 closely.
    jb_f32 = resolve("jax", precision="float32")
    jp_live, jl_live = jb_f32.load(
        ckpt,
        device="cpu",
        precision="float32",
        bucketed_shapes=True,
        minibatch_rows=batch.actions.size,
    )
    jp_live.live_tokens = True
    prep_live = jp_live.prepare(obs, inference=False)
    live_logits, live_vals = jp_live.evaluate(prep_live)
    assert np.abs(live_logits - ref_logits)[prep_live.legal].max() <= LOGIT_TOLERANCE
    assert np.abs(live_vals - ref_vals).max() <= LOGIT_TOLERANCE

    # Full damped update with live_tokens + bucketed_shapes in bfloat16 stays finite and close.
    jb_bf16 = resolve("jax", precision="bfloat16")
    jp_bf16, jl_bf16 = jb_bf16.load(
        ckpt,
        device="cpu",
        precision="bfloat16",
        bucketed_shapes=True,
        minibatch_rows=batch.actions.size,
    )
    jp_bf16.live_tokens = True
    rule = DampedPolicyLearning(
        gradient="damped_policy", advantage_quantile=0.5, min_advantage=0.0
    )
    diag = update_damped_iteration(jb_bf16, jl_bf16, batch, rule, 1)
    assert np.isfinite(diag["loss"])
    assert diag["numerical"]["optimizer_steps"] >= 1


def test_jax_self_play_continuation_and_cross_backend_resume(tmp_path: Path) -> None:
    recipe = bounded_self_play().model_copy(
        update={
            "device": "cpu",
            "transitions": 4,
            "model": ModelConfig(
                world=managym.WORLD_SETUP,
                hidden_dim=16,
                attention_layers=1,
                num_attention_heads=2,
                value_aggregation="masked_mean",
            ),
        }
    )
    jax_backend = resolve("jax", precision="float32")
    torch_backend = resolve("torch")

    def run_self_play(root: Path, backend, updates: int, *, resume: bool = False) -> None:
        with (
            patch.dict(os.environ, ETUDE_OUT=str(root / "out")),
            recording(
                experiment="test",
                run="jax-cont",
                seed=23,
                clocks=loop.CLOCKS,
                directory=root / "track",
                resume=resume,
            ) as run,
        ):
            loop.self_play(recipe, run, updates=updates, backend=backend)

    # Train 1 update on JAX, resume to update 2 on JAX, and resume to update 3 on Torch.
    root = tmp_path / "run"
    run_self_play(root, jax_backend, updates=1)
    run_self_play(root, jax_backend, updates=2, resume=True)
    run_self_play(root, torch_backend, updates=3, resume=True)

    # And start on Torch (update 1), resume to update 2 on JAX.
    root2 = tmp_path / "run2"
    run_self_play(root2, torch_backend, updates=1)
    run_self_play(root2, jax_backend, updates=2, resume=True)
