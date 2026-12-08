"""Exercise the stack and fact limits found by MTG-540 through policy input v11."""

from contextlib import closing
import json
from pathlib import Path

from etude.checkpoints import CheckpointRef
from etude.records import ArtifactRef
import numpy as np
import pytest

from manabot.backends.torch.checkpoint import BACKEND, save_checkpoint
from manabot.backends.torch.policy import ActorCritic
from manabot.backends.torch.runtime import create_policy
from manabot.env.env import Env
from manabot.env.match import Match, Reward
from manabot.env.observation import ObservationSpace, encode_policy_batch, shared_space
from manabot.eval.agents import PolicyCache, Sampler
from manabot.infra.config import ModelConfig, RewardConfig
from manabot.infra.identity import file_sha256
from manabot.policy.inference import InferenceLayout
from manabot.policy.prepare import Prepared
from manabot.policy.protocol import BackendPolicy
from manabot.sim.player import ModelPlayer
from manabot.sim.search.flat_mc import AgentMatchupPlayer
from manabot.training.learning import DampedPolicyLearning, Kickstart
from manabot.training.loops.self_play import (
    SelfPlay,
    load_published_policy,
    teacher_policy,
)
from manabot.training.state.game_errors import GameAttempt, replay_attempt
from manabot.verify.text_observation import keep_opening_hands
import managym
from tests.eval.policy_fixture import stub_evaluator

MODEL = ModelConfig(world=managym.WORLD_SETUP, hidden_dim=16, num_attention_heads=2)


@pytest.fixture(scope="module")
def receipts() -> dict[int, GameAttempt]:
    path = Path(__file__).parents[1] / "fixtures/fdn-stack-and-facts-capacity.jsonl"
    attempts = [
        GameAttempt.model_validate(json.loads(line)["entry"]["attempt"])
        for line in path.read_text().splitlines()
    ]
    return {attempt.seed: attempt for attempt in attempts}


@pytest.fixture(scope="module")
def fact_attempt(receipts: dict[int, GameAttempt]) -> GameAttempt:
    attempt = receipts[113993]
    actions = list(attempt.actions)
    # The original PayCost offers moved back one slot when an additional land
    # stopped folding under closed decklists. The retained failure frame is exact.
    for offset in (46, 74, 91, 117):
        assert isinstance(actions[offset], int)
        actions[offset] += 1
    return attempt.model_copy(update={"actions": actions})


def replay_position(attempt: GameAttempt) -> managym.Observation:
    env = managym.Env(seed=attempt.seed, skip_trivial=True, decision_memory=False)
    obs, _ = env.reset(Match(attempt.matchup).to_rust())
    for action in attempt.actions:
        assert isinstance(action, int)
        obs, _, terminated, truncated, _ = env.step(action)
        assert not (terminated or truncated)
    return obs


def stack_position() -> managym.Observation:
    """Put 34 Authority triggers on the stack with an instant still in hand."""
    env = managym.Env(seed=7, skip_trivial=False, decision_memory=False)
    decks = [
        managym.PlayerConfig(
            "goblins",
            {
                "Mountain": 5,
                "Krenko, Mob Boss": 1,
                "Goblin Boarders": 33,
                "Burst Lightning": 1,
            },
        ),
        managym.PlayerConfig("consuls", {"Plains": 39, "Authority of the Consuls": 1}),
    ]
    obs, _ = env.reset(decks)
    keep_opening_hands(env, obs)
    env.scenario_clear_hand(0)
    env.scenario_force_card_in_hand(0, "Burst Lightning")
    env.scenario_force_battlefield(0, "Mountain")
    env.scenario_force_battlefield(0, "Krenko, Mob Boss")
    for _ in range(33):
        env.scenario_force_battlefield(0, "Goblin Boarders")
    env.scenario_force_battlefield(1, "Authority of the Consuls")
    obs = env.scenario_refresh()

    activate = next(
        i
        for i, action in enumerate(obs.action_space.actions)
        if action.action_type == managym.ActionEnum.PRIORITY_ACTIVATE_ABILITY
        and not action.is_mana_ability
    )
    obs = env.step(activate)[0]
    for _ in range(2):
        passed = next(
            i
            for i, action in enumerate(obs.action_space.actions)
            if action.action_type == managym.ActionEnum.PRIORITY_PASS_PRIORITY
        )
        obs = env.step(passed)[0]
    for _ in range(34):
        if obs.action_space.action_space_type != managym.ActionSpaceEnum.ORDER_TRIGGERS:
            break
        obs = env.step(0)[0]

    assert len(obs.stack_objects) == 34
    assert obs.action_space.action_space_type == managym.ActionSpaceEnum.PRIORITY
    assert len(obs.action_space.actions) > 1
    return obs


@pytest.fixture(
    scope="module",
    params=[
        pytest.param((65868, "stack", "max_stack_objects", 34, 32, 128), id="stack"),
        pytest.param((113993, "facts", "max_facts", 599, 512, 2048), id="facts"),
    ],
)
def sized_batch(
    request: pytest.FixtureRequest,
    receipts: dict[int, GameAttempt],
    fact_attempt: GameAttempt,
) -> tuple[ObservationSpace, managym.ObservationBatch]:
    seed, field, limit, count, original_capacity, capacity = request.param
    attempt = receipts[seed] if field == "stack" else fact_attempt
    config = attempt.observation
    assert config is not None
    # The historical stack tape's action slots depend on the old combat
    # offers. Build the capacity boundary directly.
    obs = stack_position() if field == "stack" else replay_position(attempt)
    for cap in (original_capacity, count - 1):
        small = ObservationSpace(config.model_copy(update={limit: cap}))
        with pytest.raises(
            managym.ObservationCapacity, match=f"{field} {count} > {cap}"
        ):
            encode_policy_batch(small, [obs])
    space = ObservationSpace(config.model_copy(update={limit: capacity}))
    batch = encode_policy_batch(space, [obs])
    assert np.frombuffer(batch.tables()[field][1], np.int32).tolist() == [0, count]
    restored = managym.ObservationBatch.from_bytes(batch.to_bytes())
    assert restored.layout == space.layout
    assert restored.tables() == batch.tables()
    return space, restored


def test_recorded_fdn_fact_capacity_failure(fact_attempt: GameAttempt) -> None:
    report = replay_attempt(fact_attempt)
    assert report["at_retained_failure"] and report["matches_binding"]
    assert report["error_class"] == "ObservationCapacity" and report["matches_error"]
    assert report["error"] == "observation capacity exceeded: facts 599 > 512"


def score(
    policy: BackendPolicy,
    batch: managym.ObservationBatch,
    rows: InferenceLayout | None = None,
) -> np.ndarray:
    prepared = policy.prepare(batch, layout=rows)
    probabilities, value = policy.evaluate_probabilities(prepared)
    assert prepared.legal.any()
    assert np.isfinite(probabilities).all() and np.isfinite(value).all()
    assert probabilities[prepared.legal].sum() == pytest.approx(1.0)
    return probabilities[prepared.legal]


def test_sized_fdn_batch_scores(
    sized_batch: tuple[ObservationSpace, managym.ObservationBatch],
) -> None:
    space, batch = sized_batch
    backend = BACKEND
    backend.seed(42)
    padded = backend.runtime.create_policy(space, MODEL).to("cpu")
    backend.seed(42)
    bucketed = backend.runtime.create_policy(space, MODEL).to("cpu")
    rows = InferenceLayout.fastest("cuda", MODEL.attention_on, rows=1)
    np.testing.assert_allclose(
        score(bucketed, batch, rows),
        score(padded, batch, InferenceLayout.PADDED),
        atol=1e-6,
    )


def test_legacy_policy_kickstarts_and_warm_starts_at_wider_fact_budget(
    fact_attempt: GameAttempt,
    tmp_path: Path,
) -> None:
    attempt = fact_attempt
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
    teacher = teacher_policy(settings, space)
    assert teacher.observation_space.config.max_facts == 512
    published = load_published_policy(settings, space, role="pretrained", source=path)
    learner = create_policy(space, MODEL, pretrained=published).to(settings.device)
    assert learner is not published
    assert published.observation_space.config.max_facts == 512
    assert learner.observation_space.config.max_facts == 2048
    assert learner.readings == published.readings
    assert published.value_semantic == "signed_outcome"
    assert learner.value_semantic is None
    assert getattr(learner, "world_binding", None) is None

    observation = replay_position(attempt)
    batch = encode_policy_batch(space, [observation])
    np.testing.assert_allclose(score(teacher, batch), score(learner, batch), atol=1e-6)

    ref = CheckpointRef(
        address="fixture/policy",
        artifact=ArtifactRef(
            uri=path.as_uri(), sha256=file_sha256(path), size_bytes=path.stat().st_size
        ),
    )

    def forward(inputs: Prepared[np.ndarray]) -> np.ndarray:
        return teacher.evaluate(inputs)[0]

    teacher.cache_programs()
    policies = PolicyCache(
        lambda ref, precision: stub_evaluator(ref, precision, forward)
    )
    scalar = Sampler(ref.key, policies.forward(ref, "float32"))
    deal_space = shared_space(saved_space, space, seat_mana=False)
    with closing(
        Env(Match(attempt.matchup), deal_space, Reward(RewardConfig()))
    ) as env:
        count = len(observation.action_space.actions)
        assert 0 <= scalar.choose(env, observation, seed=1) < count
        assert 0 <= AgentMatchupPlayer(published).act(env, observation) < count
        assert (
            0
            <= ModelPlayer("old", published).get_action(observation, space=deal_space)
            < count
        )

    for field, value in (("max_stack_objects", 128), ("max_actions", 32)):
        other = ObservationSpace(space.config.model_copy(update={field: value}))
        with pytest.raises(
            ValueError,
            match=rf"teacher policy has another observation config \({field}\)$",
        ):
            teacher_policy(settings, other)
        with pytest.raises(
            ValueError,
            match=rf"pretrained policy has another observation config \({field}\)$",
        ):
            load_published_policy(settings, other, role="pretrained", source=path)
