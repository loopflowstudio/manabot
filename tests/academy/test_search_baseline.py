"""A current-world, untrained smoke checkpoint exercises the real provider."""

from dataclasses import asdict, replace
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from manabot.backends import inference
from manabot.backends.inference import mlx_available
from manabot.backends.torch import policy as torch_policy
from manabot.backends.torch.checkpoint import save_checkpoint
from manabot.backends.torch.policy import ActorCritic
from manabot.env.observation import ObservationSpace
from manabot.infra.config import ModelConfig
from manabot.sim.policy_provider import (
    BaselineFactory,
    BaselineSession,
    baseline_device,
)
import managym
from managym.academy import server
from managym.academy.opponent import set_policy_registry
from managym.academy.watch import WatchRequest, create_watch, inspect_watch, step_watch
from managym.bots import passive_policy
from managym.policy import PolicyRegistry, PolicySpec
from managym.search import SearchConfig


def test_baseline_uses_cpu_when_mlx_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MANABOT_EVAL_DEVICE", raising=False)
    monkeypatch.delenv("ETUDE_EVAL_DEVICE", raising=False)
    monkeypatch.setattr(inference, "mlx_available", lambda: False)
    monkeypatch.setattr(
        inference, "device_available", lambda target: target in {"cpu", "mps"}
    )
    assert baseline_device() == "cpu"
    monkeypatch.setenv("ETUDE_EVAL_DEVICE", "metal")
    assert baseline_device() == "cpu"
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "mps")
    assert baseline_device() == "mps"


def write_search_checkpoint(path: Path, *, hidden_dim: int = 8) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(15)
    space = ObservationSpace()
    agent = ActorCritic(
        space,
        ModelConfig(
            hidden_dim=hidden_dim,
            num_attention_heads=2,
            value_kind="categorical_wdl",
            world="ur-lessons-vs-gw-allies",
        ),
    )
    save_checkpoint(
        agent,
        space,
        path,
        player_configs=[
            managym.authored_deck_setup("ur-lessons-vs-gw-allies", key)
            for key in ("ur_lessons", "gw_allies")
        ],
    )


def test_baseline_provider_search_runs_in_play_and_either_watch_seat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cpu")
    forward = Mock(wraps=torch_policy.forward_inference)
    monkeypatch.setattr(torch_policy, "forward_inference", forward)
    monkeypatch.setattr(server.trace_store, "TRACES_DIR", tmp_path / "traces")
    path = tmp_path / "untrained-smoke.pt"
    write_search_checkpoint(path)
    factory = BaselineFactory(PolicySpec("manabot", str(path)))
    assert factory.describe().supports_search
    registry = PolicyRegistry(providers={})
    key = registry.register(factory)
    set_policy_registry(registry)
    spec = SearchConfig()
    game = server.GameSession()
    try:
        game.new_game(
            {
                "villain_type": "policy",
                "opponent_sha256": key,
                "mirror": asdict(spec),
                "seed": 42,
                "auto_pass": False,
            }
        )
        for _ in range(6):
            assert (
                game.env is not None and game.obs is not None and game.trace is not None
            )
            if any(event.bot_decision is not None for event in game.trace.events):
                break
            game.hero_action(passive_policy(game.env, game.obs))
        assert game.trace is not None
        assert any(
            event.bot_decision and event.bot_decision.mirror
            for event in game.trace.events
        )
        assert forward.call_count > 0
        forward.reset_mock()
        created = create_watch(
            WatchRequest(
                players=[f"policy:{key}", f"policy:{key}"], mirror=[spec, spec], seed=42
            )
        )
        try:
            actors: set[int] = set()
            for revision in range(8):
                step_watch(created["id"], revision)
                row = inspect_watch(created["id"], revision)
                assert row["outputs"]["mirror"]["worlds"] == 1
                assert row["outputs"]["mirror"]["depth"] == 1
                assert len(row["outputs"]["probabilities"]) == len(
                    row["decision"]["frame"]["offers"]
                )
                actors.add(row["decision"]["viewer"])
                if actors == {0, 1}:
                    break
            assert actors == {0, 1}
            assert forward.call_count > 0
        finally:
            server.end_game(created["id"], "test")
    finally:
        game.close("test")
        set_policy_registry(None)


def test_baseline_session_encodes_the_card_catalog_once_per_loaded_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cpu")
    path = tmp_path / "untrained-smoke.pt"
    write_search_checkpoint(path)
    spec = PolicySpec("manabot", str(path))
    session = BaselineSession(spec, seed=0)
    assert session.runner_identity == BaselineFactory(spec).describe().runner
    assert session.runner_identity.endswith(":cpu:float32")
    assert session.evaluator is not None
    agent = session.evaluator.policy
    assert isinstance(agent, ActorCritic)
    env = managym.Env(seed=3)
    obs, _ = env.reset(
        [
            managym.authored_deck_setup("ur-lessons-vs-gw-allies", key)
            for key in ("ur_lessons", "gw_allies")
        ]
    )
    batch = managym.encode_observation_batch([obs, obs], session.observation_layout())
    cache = agent._program_cache
    assert cache is not None
    projected = session.evaluator.prepare(batch)
    assert projected.programs is None
    reference = session.evaluator.forward(agent.prepare(batch, inference=True))
    actual = session.evaluator.forward(projected)
    np.testing.assert_array_equal(actual[0], reference[0])
    np.testing.assert_array_equal(actual[1], reference[1])
    before = session.evaluate(batch)
    after = session.evaluate(batch)
    np.testing.assert_array_equal(after[0], before[0])
    np.testing.assert_array_equal(after[1], before[1])
    assert agent._program_cache is cache
    session.close()
    with pytest.raises(ValueError, match="closed"):
        session.evaluate(batch)


def test_baseline_loads_without_the_training_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cpu")
    path = tmp_path / "inference-only.safetensors"
    write_search_checkpoint(path)
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules["manabot.training"] = None
from manabot.sim.policy_provider import BaselineSession
from managym.policy import PolicySpec
session = BaselineSession(PolicySpec("manabot", sys.argv[1]), seed=0)
session.close()
""",
            str(path),
        ],
        check=True,
    )


@pytest.mark.skipif(not mlx_available(), reason="MLX Metal is unavailable")
def test_baseline_session_records_mlx_bf16(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "mlx")
    path = tmp_path / "bf16-smoke.safetensors"
    write_search_checkpoint(path, hidden_dim=160)
    factory = BaselineFactory(PolicySpec("manabot", str(path)))
    session = BaselineSession(factory.spec, seed=0)
    try:
        assert ":mlx/" in session.runner_identity
        assert session.runner_identity.endswith(":mlx:bf16")
        assert factory.describe().runner == session.runner_identity
        env = managym.Env(seed=3)
        obs, _ = env.reset(
            [
                managym.authored_deck_setup("ur-lessons-vs-gw-allies", key)
                for key in ("ur_lessons", "gw_allies")
            ]
        )
        batch = managym.encode_observation_batch(
            [obs, obs], session.observation_layout()
        )
        logits, values = session.evaluate(batch)
        assert logits.dtype == values.dtype == np.float32
        assert np.all(np.abs(values) <= 1)
    finally:
        session.close()


@pytest.mark.parametrize(
    "estimate", [-1.0149, 1.0149, float("nan"), float("inf"), -float("inf")]
)
def test_baseline_session_projects_signed_outcome_estimates_onto_their_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, estimate: float
) -> None:
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cpu")
    path = tmp_path / "untrained-smoke.pt"
    write_search_checkpoint(path)
    session = BaselineSession(PolicySpec("manabot", str(path)), seed=0)
    assert session.evaluator is not None
    env = managym.Env(seed=3)
    obs, _ = env.reset(
        [
            managym.authored_deck_setup("ur-lessons-vs-gw-allies", key)
            for key in ("ur_lessons", "gw_allies")
        ]
    )
    batch = managym.encode_observation_batch([obs], session.observation_layout())

    original = session.evaluator.run
    session.evaluator = replace(
        session.evaluator,
        run=lambda prepared, values: (
            original(prepared, values)[0],
            np.array([estimate]),
        ),
    )
    try:
        if not np.isfinite(estimate):
            with pytest.raises(ValueError, match="nonfinite value estimate"):
                session.evaluate(batch)
        else:
            _, values = session.evaluate(batch)
            assert values[0] == (-1 if estimate < 0 else 1)
    finally:
        session.close()
