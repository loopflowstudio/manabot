"""A frozen flat policy opponent for the native text-game proof.

Checkpoint loading owns world/input admission. This adapter preserves the saved
encoder and samples the trained policy on CPU, with an isolated RNG per decision.
It never upgrades legacy observations or silently substitutes random actions.
"""

import hashlib
from pathlib import Path

from pydantic import BaseModel

from manabot.env.observation import encode_policy_batch
from manabot.model.world import validate_agent_setup
from manabot.policy.protocol import SeededPolicyLoader
from manabot.semantic.text_observation import TextDecision
import managym


class CheckpointIdentity(BaseModel):
    path: str
    sha256: str
    size_bytes: int
    parameters: int
    policy_input_version: int
    policy_history_version: int
    seed: int
    deterministic: bool = False
    device: str = "cpu"


class CheckpointOpponent:
    def __init__(
        self,
        path: Path,
        players: list[managym.PlayerConfig],
        seed: int,
        *,
        backend: SeededPolicyLoader,
    ) -> None:
        self.backend = backend
        self.agent, self.space = backend.load_policy(str(path))
        if self.agent.belief_count_buckets:
            raise ValueError("text-game opponent requires an ordinary flat policy")
        validate_agent_setup(self.agent, players)
        self.identity = CheckpointIdentity(
            path=str(path.resolve()),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            size_bytes=path.stat().st_size,
            parameters=self.agent.parameter_count,
            policy_input_version=self.space.config.policy_input_version,
            policy_history_version=self.space.config.policy_history_version,
            seed=seed,
        )
        self.decisions = 0

    def select(self, env: managym.Env, decision: TextDecision) -> str:
        raw = env.observation_for_player(env.current_agent_index())
        if len(raw.action_space.actions) != len(decision.actions):
            raise ValueError("policy action space differs from the captured decision")
        with self.backend.seeded_inference(
            self.identity.seed + self.decisions, cpu_only=True
        ):
            prepared = self.agent.prepare(
                encode_policy_batch(self.agent.observation_space, [raw]),
                inference=True,
            )
            index = int(self.agent.sample(prepared, deterministic=False)[0])
        if not 0 <= index < len(decision.actions):
            raise ValueError("policy selected an unavailable action")
        self.decisions += 1
        return decision.actions[index].reference
