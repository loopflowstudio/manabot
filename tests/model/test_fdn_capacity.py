"""Replay the MTG-540 FDN capacity receipts through policy input v11."""

import json
from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from manabot.backends.torch.checkpoint import save_checkpoint
from manabot.backends.torch.policy import ActorCritic
from manabot.env.match import Match
from manabot.env.observation import ObservationSpace, encode_policy_batch
from manabot.infra.config import ModelConfig
from manabot.policy.protocol import BackendPolicy
from manabot.training.learning import DampedPolicyLearning, Kickstart
from manabot.training.loops.self_play import (
    SelfPlay,
    load_published_policy,
    teacher_policy,
)
from manabot.training.state.game_errors import GameAttempt, replay_attempt
import managym
from tests.training.backend_fixtures import installed_backend

MODEL = ModelConfig(world=managym.WORLD_SETUP, hidden_dim=16, num_attention_heads=2)


@pytest.fixture(scope="module")
def receipts() -> dict[int, GameAttempt]:
    path = Path(__file__).parents[1] / "fixtures/fdn-stack-and-facts-capacity.jsonl"
    attempts = [
        GameAttempt.model_validate(json.loads(line)["entry"]["attempt"])
        for line in path.read_text().splitlines()
    ]
    return {attempt.seed: attempt for attempt in attempts}


def replay_position(attempt: GameAttempt) -> managym.Observation:
    env = managym.Env(seed=attempt.seed, skip_trivial=True, decision_memory=False)
    obs, _ = env.reset(Match(attempt.matchup).to_rust())
    for action in attempt.actions:
        assert isinstance(action, int)
        obs, _, terminated, truncated, _ = env.step(action)
        assert not (terminated or truncated)
    return obs


@pytest.fixture(
    scope="module",
    params=[
        pytest.param((65868, "stack", "max_stack_objects", 34, 128), id="stack"),
        pytest.param((113993, "facts", "max_facts", 599, 2048), id="facts"),
    ],
)
def sized_batch(
    request: pytest.FixtureRequest, receipts: dict[int, GameAttempt]
) -> tuple[ObservationSpace, managym.ObservationBatch]:
    seed, field, limit, count, capacity = request.param
    attempt = receipts[seed]
    config = attempt.observation
    assert config is not None
    obs = replay_position(attempt)
    small = ObservationSpace(config.model_copy(update={limit: count - 1}))
    with pytest.raises(
        managym.ObservationCapacity, match=f"{field} {count} > {count - 1}"
    ):
        encode_policy_batch(small, [obs])
    space = ObservationSpace(config.model_copy(update={limit: capacity}))
    batch = encode_policy_batch(space, [obs])
    assert np.frombuffer(batch.tables()[field][1], np.int32).tolist() == [0, count]
    restored = managym.ObservationBatch.from_bytes(batch.to_bytes())
    assert restored.layout == space.layout
    assert restored.tables() == batch.tables()
    return space, restored


@pytest.mark.parametrize(
    "seed,error", [(65868, "stack 34 > 32"), (113993, "facts 599 > 512")]
)
def test_recorded_fdn_capacity_failure(
    receipts: dict[int, GameAttempt], seed: int, error: str
) -> None:
    report = replay_attempt(receipts[seed])
    assert report["at_retained_failure"] and report["matches_binding"]
    assert report["error_class"] == "ObservationCapacity" and report["matches_error"]
    assert report["error"] == f"observation capacity exceeded: {error}"


def score(policy: BackendPolicy, batch: managym.ObservationBatch) -> np.ndarray:
    prepared = policy.prepare(batch)
    probabilities, value = policy.evaluate_probabilities(prepared)
    assert prepared.legal.any()
    assert np.isfinite(probabilities).all() and np.isfinite(value).all()
    assert probabilities[prepared.legal].sum() == pytest.approx(1.0)
    return probabilities[prepared.legal]


@pytest.mark.parametrize("backend_name", ["torch", "mlx"])
def test_sized_fdn_batch_scores(
    sized_batch: tuple[ObservationSpace, managym.ObservationBatch],
    backend_name: Literal["torch", "mlx"],
) -> None:
    space, batch = sized_batch
    backend = installed_backend(backend_name)
    backend.seed(42)
    padded = backend.runtime.create_policy(space, MODEL).to("cpu")
    backend.seed(42)
    bucketed = backend.runtime.create_policy(
        space, MODEL, bucketed_shapes=True, live_tokens=True
    ).to("cpu")
    np.testing.assert_allclose(score(bucketed, batch), score(padded, batch), atol=1e-6)


@pytest.mark.parametrize("backend_name", ["torch", "mlx"])
def test_legacy_policy_kickstarts_and_warm_starts_at_wider_fact_budget(
    receipts: dict[int, GameAttempt],
    tmp_path: Path,
    backend_name: Literal["torch", "mlx"],
) -> None:
    backend = installed_backend(backend_name)
    attempt = receipts[113993]
    assert attempt.observation is not None
    saved_space = ObservationSpace(attempt.observation)
    space = ObservationSpace(saved_space.config.model_copy(update={"max_facts": 2048}))
    path = tmp_path / "policy.safetensors"
    setup = Match(attempt.matchup).to_rust()
    save_checkpoint(
        ActorCritic(saved_space, MODEL),
        saved_space,
        path,
        player_configs=setup,
        extra={"value_semantic": "signed_outcome"},
    )
    settings = SelfPlay(
        match=attempt.matchup,
        observation=space.config,
        model=MODEL,
        teacher=path,
        pretrained=path,
        learning=DampedPolicyLearning(
            gradient="damped_policy",
            kickstart=Kickstart(policy_weight=0.2, fade_updates=2),
        ),
    )
    teacher = teacher_policy(settings, space, backend)
    assert teacher.observation_space.config.max_facts == 512
    published = load_published_policy(settings, space, backend, role="pretrained")
    learner = backend.runtime.create_policy(space, MODEL, pretrained=published).to(
        "cpu"
    )
    assert learner is not published
    assert published.observation_space.config.max_facts == 512
    assert learner.observation_space.config.max_facts == 2048
    assert learner.readings == published.readings
    assert published.value_semantic == "signed_outcome"
    assert learner.value_semantic is None
    assert getattr(learner, "world_binding", None) is None

    batch = encode_policy_batch(space, [replay_position(attempt)])
    np.testing.assert_allclose(score(teacher, batch), score(learner, batch), atol=1e-6)

    for field, value in (("max_stack_objects", 128), ("max_actions", 32)):
        other = ObservationSpace(space.config.model_copy(update={field: value}))
        with pytest.raises(
            ValueError,
            match=rf"teacher policy has another observation config \({field}\)$",
        ):
            teacher_policy(settings, other, backend)
        with pytest.raises(
            ValueError,
            match=rf"pretrained policy has another observation config \({field}\)$",
        ):
            load_published_policy(settings, other, backend, role="pretrained")
