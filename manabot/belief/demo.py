"""Engine-derived proof for the belief-forming manabot seam."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Protocol

from manabot.belief.agent import AgentStep
from manabot.belief.encoding import (
    HAND_ZONE_ID,
    LIBRARY_ZONE_ID,
    BeliefEncodingSchema,
    belief_schema_from_engine,
    encode_belief,
)
from manabot.belief.protocol import BeliefPolicy
from manabot.belief.runtime import ManabotPlayer, viewer_decision_from_engine
from manabot.belief.state import EmptyBeliefSupport, condition_belief, query_mass
from manabot.env.env import Env
from manabot.env.match import Match, Reward
from manabot.env.observation import ObservationSpace
from manabot.infra.config import MatchConfig, ModelConfig, RewardConfig
from manabot.policy.protocol import BackendPolicy, PolicyLoader
from manabot.sim.search.flat_mc import make_player
from manabot.verify.games import INTERACTIVE_DECK
from manabot.verify.text_observation import keep_opening_index
import managym
from managym import GameSetup
from managym.possible_worlds import PossibleWorldSpace, WorldQuery


class PolicyFactory(Protocol):
    def create_policy(
        self, space: ObservationSpace, config: ModelConfig
    ) -> BackendPolicy: ...


class FreshPolicies(Protocol):
    @property
    def runtime(self) -> PolicyFactory: ...
    def seed(self, seed: int) -> None: ...


class BeliefDemoBackend(FreshPolicies, PolicyLoader, Protocol):
    def save_policy(
        self,
        agent: BeliefPolicy,
        obs_space: ObservationSpace,
        path: Path,
        *,
        player_configs: GameSetup,
        belief_schema: BeliefEncodingSchema,
    ) -> None: ...


def runtime_env() -> tuple[Env, managym.Observation]:
    observation_space = ObservationSpace()
    match = Match(
        MatchConfig(
            hero="belief-demo-hero",
            villain="belief-demo-villain",
            hero_deck=dict(INTERACTIVE_DECK),
            villain_deck=dict(INTERACTIVE_DECK),
        )
    )
    env = Env(
        match,
        observation_space,
        Reward(RewardConfig()),
        seed=19,
        enable_profiler=False,
    )
    observation, _ = env.reset(seed=19)
    while env.last_raw_obs.turn.turn_number == 0:
        observation, *_ = env.step(keep_opening_index(env.last_raw_obs))
    return env, observation


def _schema_and_agent(
    engine: Any, viewer: int, *, backend: FreshPolicies
) -> tuple[BeliefEncodingSchema, BeliefPolicy]:
    space = PossibleWorldSpace.from_engine(engine, viewer)
    count_buckets = max(2, max(count for _, count in space.pool) + 1)
    schema = belief_schema_from_engine(
        engine,
        space,
        count_buckets=count_buckets,
    )
    card_vocab_size = 1 + max(row.card_def_id for row in schema.rows)
    backend.seed(19)
    # With 2*|catalog| belief rows and PPO's 0.01 policy-head gain, a 1-layer
    # 8-dim untrained policy can quantize a single-card belief intervention
    # below float32 softmax precision. Two 16-dim layers keep the policy delta
    # cleanly resolved across seeds as the card catalog grows.
    policy_value = backend.runtime.create_policy(
        ObservationSpace(),
        ModelConfig(
            hidden_dim=16,
            num_attention_heads=2,
            attention_layers=2,
            belief_count_buckets=schema.count_buckets,
            belief_card_vocab_size=card_vocab_size,
        ),
    )
    if not isinstance(policy_value, BeliefPolicy):
        raise ValueError("the belief demo requires a belief-enabled policy")
    return schema, policy_value


def _run_swapped_world(
    engine: Any,
    viewer: int,
    policy_value: BeliefPolicy,
    schema: BeliefEncodingSchema,
) -> AgentStep:
    player = ManabotPlayer(policy_value, belief_schema=schema)
    player.start_game(engine, viewer)
    player.act(engine, engine.observation_for_player(viewer))
    if player.last_step is None:
        raise RuntimeError("materialized ManabotPlayer did not produce an AgentStep")
    return player.last_step


def run_demo(*, backend: BeliefDemoBackend) -> dict[str, Any]:
    """Run the keystone checks through one real managym decision."""

    env, observation = runtime_env()
    # Opening keep/mulligan modes have no object focus for this actor head.
    while observation.turn.turn_number == 0:
        env.step(keep_opening_index(observation))
        observation = env.last_raw_obs
    viewer = int(observation.agent.player_index)
    schema, policy_value = _schema_and_agent(env._engine, viewer, backend=backend)
    with TemporaryDirectory(prefix="manabot-belief-demo-") as tmp_dir:
        checkpoint_path = Path(tmp_dir) / "belief.safetensors"
        backend.save_policy(
            policy_value,
            policy_value.observation_space,
            checkpoint_path,
            belief_schema=schema,
            player_configs=env.match.to_rust(),
        )
        player, _ = make_player(
            {"kind": "checkpoint", "path": str(checkpoint_path)},
            seed=19,
            backend=backend,
        )
    if not isinstance(player, ManabotPlayer):
        raise RuntimeError("belief checkpoint did not load as a ManabotPlayer")
    player.start_game(env, viewer)
    player.act(env, observation)
    if player.last_step is None or player.manabot is None or player.history is None:
        raise RuntimeError("ordinary ManabotPlayer did not produce an AgentStep")
    autonomous = player.last_step
    generated = autonomous.belief_update.belief
    decision = viewer_decision_from_engine(env._engine, observation, player.history)
    supplied = player.manabot.evaluate_under_belief(decision, generated)

    has_query = WorldQuery.has("Lightning Bolt")
    lacks_query = WorldQuery.lacks("Lightning Bolt")
    has_bolt = condition_belief(generated, has_query)
    lacks_bolt = condition_belief(generated, lacks_query)
    if isinstance(has_bolt, EmptyBeliefSupport) or isinstance(
        lacks_bolt, EmptyBeliefSupport
    ):
        raise RuntimeError("engine-derived Bolt root must have both query supports")
    has_result = player.manabot.evaluate_under_belief(decision, has_bolt)
    lacks_result = player.manabot.evaluate_under_belief(decision, lacks_bolt)
    has_view = encode_belief(has_bolt, schema)
    lacks_view = encode_belief(lacks_bolt, schema)
    bolt_rows = {
        "library": next(
            index
            for index, row in enumerate(schema.rows)
            if row.card_name == "Lightning Bolt"
            and row.hidden_zone_id == LIBRARY_ZONE_ID
        ),
        "hand": next(
            index
            for index, row in enumerate(schema.rows)
            if row.card_name == "Lightning Bolt" and row.hidden_zone_id == HAND_ZONE_ID
        ),
    }

    has_indexes, _ = generated.space.condition_indexes(has_query)
    lacks_indexes, _ = generated.space.condition_indexes(lacks_query)
    has_engine = generated.space.materialize(has_indexes[0], seed=101)
    lacks_engine = generated.space.materialize(lacks_indexes[0], seed=101)
    has_observation = has_engine.semantic_observation_json(viewer)
    lacks_observation = lacks_engine.semantic_observation_json(viewer)
    swap_a = _run_swapped_world(has_engine, viewer, policy_value, schema)
    swap_b = _run_swapped_world(lacks_engine, viewer, policy_value, schema)

    legal_actions = tuple(
        zip(
            decision.legal_commands,
            autonomous.result.legal_action_indexes,
            strict=True,
        )
    )
    legal_policy = {
        command.command_id: float(autonomous.result.policy[action_index])
        for command, action_index in legal_actions
    }
    delta = {
        command.command_id: float(
            has_result.policy[action_index] - lacks_result.policy[action_index]
        )
        for command, action_index in legal_actions
    }
    return {
        "generated_belief_identity": generated.digest,
        "checkpoint_schema_bound": player.checkpoint_binding is not None,
        "viewer_history_identity": player.history.identity,
        "p_has_bolt": query_mass(generated, has_query),
        "legal_action_distribution": legal_policy,
        "value": float(autonomous.result.value),
        "command": autonomous.command.command_id,
        "generated_override_byte_identical": (
            autonomous.result.output_bytes == supplied.output_bytes
        ),
        "bolt_count_tokens": {
            zone: {
                "has": has_view.count_probabilities[index].tolist(),
                "lacks": lacks_view.count_probabilities[index].tolist(),
            }
            for zone, index in bolt_rows.items()
        },
        "policy_delta_has_minus_lacks": delta,
        "viewer_hidden_swap_identical": (
            has_observation == lacks_observation
            and swap_a.belief_update.belief.digest == swap_b.belief_update.belief.digest
            and swap_a.result.output_bytes == swap_b.result.output_bytes
        ),
        "receipts": {
            "belief_update": autonomous.belief_update.update_receipt.identity,
            "belief_encoding": autonomous.result.belief_encoding_receipt,
            "policy_inference": autonomous.result.inference_receipt,
        },
        "latency_ms": {
            "belief_update": autonomous.belief_update_seconds * 1000.0,
            "belief_encoding": autonomous.result.encoding_seconds * 1000.0,
            "policy_inference": autonomous.result.inference_seconds * 1000.0,
        },
    }


def main() -> None:
    from manabot.backends import resolve

    print(json.dumps(run_demo(backend=resolve("torch")), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
