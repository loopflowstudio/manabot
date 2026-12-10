"""Time the CPU host path collection calls for a mid-game TLA batch."""

import argparse
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import random
import time

from experiments.tla_frontier import OBSERVATION, corpus, model
from manabot.backends.torch.policy import ActorCritic, PolicyInference
from manabot.env.match import Match
from manabot.env.observation import ObservationSpace
from manabot.infra.config import MatchConfig
from manabot.policy.admission import admit
from manabot.policy.inference import InferenceLayout
import managym


def tla_batch(space: ObservationSpace, rows: int) -> managym.ObservationBatch:
    rng = random.Random(7)
    decks = corpus().decks
    envs = []
    for row in range(rows):
        a, b = rng.sample(range(len(decks)), 2)
        match = Match(
            MatchConfig(hero_deck=dict(decks[a].main), villain_deck=dict(decks[b].main))
        )
        setup = match.to_rust()
        env = managym.Env(seed=1000 + row)
        obs, _ = env.reset(setup)
        for _ in range(rng.randrange(20, 160)):
            obs, _, terminal, truncated, _ = env.step(
                rng.randrange(len(obs.action_space.actions))
            )
            if terminal or truncated:
                obs, _ = env.reset(setup)
        envs.append(env)
    return managym.encode_observation_batch(envs, space.layout, "first-legal")


def milliseconds(prepare: Callable[[], object], rounds: int, workers: int) -> float:
    """Wall time per round, with one call per worker in each round."""
    prepare()

    def work(_: int) -> None:
        for _ in range(rounds):
            prepare()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        start = time.perf_counter()
        list(pool.map(work, range(workers)))
        return (time.perf_counter() - start) * 1000 / rounds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--rounds", type=int, default=60)
    args = parser.parse_args()
    if min(args.rows, args.rounds) < 1:
        parser.error("rows and rounds must be positive")

    space = ObservationSpace(
        OBSERVATION.model_copy(update={"policy_input_version": 11})
    )
    batch = tla_batch(space, args.rows)
    config = model("w160l8").model_copy(
        update={"focus_film": True, "stream_norm": True}
    )
    agent = ActorCritic(space, config).eval()
    spec = agent._admission_spec()

    print(f"{args.rows} TLA rows, CPU, bucketed, w160l8")
    admission_ms = milliseconds(
        lambda: admit(batch, spec, bucketed=True), args.rounds, 1
    )
    print(f"Admission with bucket selection {admission_ms:.2f} ms")
    bucketed = InferenceLayout(True, "used_columns", "padded")
    with PolicyInference(agent, layout=bucketed) as scope:
        for workers in (1, 2, 4):
            elapsed = milliseconds(lambda: scope.prepare(batch), args.rounds, workers)
            print(f"workers={workers}, {elapsed:.2f} ms per round")


if __name__ == "__main__":
    main()
