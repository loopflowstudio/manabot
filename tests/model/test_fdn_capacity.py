"""Replay the MTG-540 FDN capacity receipts through policy input v11."""

import json
from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from manabot.backends import resolve
from manabot.backends.torch.checkpoint import save_checkpoint
from manabot.backends.torch.policy import ActorCritic
from manabot.env.match import Match
from manabot.env.observation import ObservationSpace, encode_policy_batch
from manabot.infra.config import ModelConfig
from manabot.policy.protocol import BackendPolicy
from manabot.training.learning import DampedPolicyLearning, Kickstart
from manabot.training.loops.self_play import (
    SelfPlay,
    pretrained_policy,
    teacher_policy,
)
from manabot.training.state.game_errors import GameAttempt, replay_attempt
import managym

MODEL = ModelConfig(world=managym.WORLD_SETUP, hidden_dim=16, num_attention_heads=2)


@pytest.fixture(scope="module")
def receipts() -> dict[int, GameAttempt]:
    path = Path(__file__).parents[1] / "fixtures/fdn-stack-and-facts-capacity.jsonl"
    attempts = [
        GameAttempt.model_validate(json.loads(line)["entry"]["attempt"])
        for line in path.read_text().splitlines()
    ]
    return {attempt.seed: attempt for attempt in attempts}


@pytest.fixture(scope="module", params=[65868, 113993], ids=["stack", "facts"])
def position(
    request: pytest.FixtureRequest, receipts: dict[int, GameAttempt]
) -> tuple[GameAttempt, managym.Observation]:
    attempt = receipts[int(request.param)]
    return attempt, replay_position(attempt)


def replay_position(attempt: GameAttempt) -> managym.Observation:
    env = managym.Env(seed=attempt.seed, skip_trivial=True, decision_memory=False)
    obs, _ = env.reset(Match(attempt.matchup).to_rust())
    for index, action in enumerate(attempt.actions):
        assert isinstance(action, int)
        if index == len(attempt.actions) - 1:
            assert env.semantic_decision_frame_json() == attempt.frame_json
        obs, _, terminated, truncated, _ = env.step(action)
        assert not (terminated or truncated)
    return obs


@pytest.fixture(scope="module")
def sized_batch(
    position: tuple[GameAttempt, managym.Observation],
) -> tuple[ObservationSpace, managym.ObservationBatch]:
    attempt, obs = position
    assert attempt.observation is not None
    config = attempt.observation
    if attempt.seed == 65868:
        field, limit, count, capacity = "stack", "max_stack_objects", 34, 128
    else:
        field, limit, count = "facts", "max_facts", 599
        capacity = managym.ObservationLimits().facts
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
    if backend_name == "mlx":
        pytest.importorskip("mlx.core")
    space, batch = sized_batch
    backend = resolve(backend_name)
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
    if backend_name == "mlx":
        pytest.importorskip("mlx.core")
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
    backend = resolve(backend_name)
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
    published = pretrained_policy(settings, space, backend)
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
            pretrained_policy(settings, other, backend)
