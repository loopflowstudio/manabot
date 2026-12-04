"""Reinforce the deck builder: opening-value reward versus game-outcome reward.

For MTG-349. Both arms start from the same imitation weights
(`deck_sequential.py`), train only the builder, share one update rule and one
frozen pilot, and differ only in what a finished deck is rewarded with:

- `value`: the pilot's value at the hero's first own decision, averaged over
  `--samples` deals, each against a villain from the training field. No game
  is played past that decision.
- `game`: +1 or -1 from full games against the same kind of villains, with
  the pilot sampling its policy in both seats.

Update (per update, `--pools` training pools, `--builds` sampled builds each):

    loss = -mean_i( A_i * sum_t log pi(a_t | s_t) )  +  kl * mean_i( sum_t KL(pi || h)(s_t) )

`A_i` is the build's reward minus the mean of the other builds of its pool
(leave-one-out), divided by the batch's standard deviation, so both arms take
steps of the same size whatever their reward scale. `h` is a frozen copy of the
starting weights; the reverse KL is exact over each visited state's legal
tokens. Builds are sampled from the categorical over tokens; evaluation uses
`deck_sequential.build`, the same greedy reading for every checkpoint.

The villain field is split once: training rewards use `train` lists,
evaluation uses the `held` lists, so gains that only exploit the training
lists do not count. Failed reward games follow
`manabot.training.state.game_errors` with a 25% limit over 1,000 games: the
build's sample is dropped, the failure is retained with its replay inputs, and
the run stops only past the limit.

Per-time comparison: every update logs worker CPU seconds for rewards and wall
seconds for the whole update, so arms compare at equal updates and at equal
compute.

    uv run python experiments/deck_rl.py train --arm value --out <dir> ...
    uv run python experiments/deck_rl.py evaluate --checkpoints a.pt b.pt --out eval.csv ...
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import random
import sys
import time
from typing import Literal

import numpy as np
import torch
from torch import Tensor

from manabot.env.env import Env
from manabot.env.match import Match, Reward
from manabot.infra.config import RewardConfig
from manabot.model.admission import admit_observation
from manabot.pools import Pool, PoolCorpus
from manabot.training.decks import UniformDecks, pair_match
from manabot.training.state.game_errors import (
    GameAttempt,
    GameErrorLedger,
    GameErrorLimit,
    GameErrorPolicy,
)
import managym

sys.path.insert(0, str(Path(__file__).parent))
from adopt_pilot import adopt, read_writer_names  # noqa: E402
from deck_imitation import DECK_SIZE, Vocabulary  # noqa: E402
from deck_sequential import Pools, SequentialBuilder, build, encode, token_names  # noqa: E402

Mode = Literal["value", "game"]
MAX_DECISIONS = 4000
HELD_VILLAINS = 34
ERROR_POLICY = GameErrorPolicy(threshold=0.25, window=1000, warmup=1000)


# --------------------------------------------------------------------------
# Reward workers: one pilot and one env per process


@dataclass(frozen=True)
class Request:
    deck: dict[str, int]
    villain: int
    seed: int
    seat: int
    mode: Mode


@dataclass(frozen=True)
class Result:
    """`reward` is from the hero's side: the value in [-1, 1] or +1/0/-1.
    `outcome` follows `GameOutcome`; only "completed" carries a reward."""

    reward: float | None
    outcome: str
    actions: list[int]
    error_class: str | None
    error: str | None
    cpu_seconds: float


_AGENT: torch.nn.Module | None = None
_ENV: Env | None = None
_VILLAINS: list[managym.PlayerConfig] = []


def _field(path: Path) -> list[managym.PlayerConfig]:
    source = json.loads(json.loads(path.read_text())["config"])["regime"]["deck_source"]
    return UniformDecks.model_validate(source).players()


def _start_worker(checkpoint: Path, writer_names: Path, field: Path) -> None:
    global _AGENT, _ENV, _VILLAINS
    torch.set_num_threads(1)
    _AGENT, space, _ = adopt(checkpoint, read_writer_names(writer_names))
    _VILLAINS = _field(field)
    _ENV = Env(Match(pair_match(_VILLAINS[0], _VILLAINS[1])), space, Reward(RewardConfig()), seed=0)


def _match(request: Request) -> Match:
    hero = managym.PlayerConfig("hero", request.deck, {}, _VILLAINS[0].world)
    villain = _VILLAINS[request.villain]
    return Match(pair_match(*((hero, villain) if request.seat == 0 else (villain, hero))))


def _run(request: Request) -> Result:
    """One reward sample. Value mode reads the critic at the hero's first own
    decision (the critic is the acting viewer's); game mode plays to the end.
    The pilot samples its policy from a generator seeded by the request."""
    assert _AGENT is not None and _ENV is not None
    started = time.process_time()
    generator = torch.Generator().manual_seed(request.seed)
    actions: list[int] = []
    try:
        obs, _ = _ENV.reset(seed=request.seed, options={"match": _match(request)})
        for _ in range(MAX_DECISIONS):
            batch = {key: torch.as_tensor(np.asarray(value)).unsqueeze(0) for key, value in obs.items()}
            with torch.no_grad():
                logits, value = _AGENT(admit_observation(_AGENT, batch))
            if request.mode == "value" and int(_ENV.last_raw_obs.agent.player_index) == request.seat:
                return Result(float(value), "completed", actions, None, None, time.process_time() - started)
            action = int(torch.multinomial(logits.softmax(-1), 1, generator=generator))
            actions.append(action)
            obs, _, terminated, truncated, info = _ENV.step(action)
            if terminated or truncated:
                winner = info.get("winner_index")
                if request.mode == "value":
                    # The game ended before the hero acted; nothing to read.
                    return Result(None, "truncated", actions, None, None, time.process_time() - started)
                reward = 0.0 if winner is None else (1.0 if winner == request.seat else -1.0)
                return Result(reward, "completed", actions, None, None, time.process_time() - started)
        return Result(None, "action_limit", actions, None, None, time.process_time() - started)
    except (ValueError, managym.AgentError) as error:
        return Result(None, "engine_error", actions, type(error).__name__, str(error), time.process_time() - started)


def _run_many(requests: list[Request]) -> list[Result]:
    return [_run(request) for request in requests]


class Rewards:
    """A process pool of reward workers plus the game-error ledger."""

    def __init__(self, arguments: argparse.Namespace, ledger_path: Path) -> None:
        self.pool = ProcessPoolExecutor(
            arguments.workers,
            initializer=_start_worker,
            initargs=(arguments.checkpoint, arguments.writer_names, arguments.field),
        )
        self.workers = arguments.workers
        self.villains = _field(arguments.field)
        self.ledger = GameErrorLedger(ledger_path, ERROR_POLICY)

    def run(self, requests: list[Request], context: dict[str, object]) -> list[Result]:
        chunks = [requests[index :: self.workers] for index in range(self.workers)]
        results: list[Result | None] = [None] * len(requests)
        for index, chunk in zip(range(self.workers), self.pool.map(_run_many, chunks)):
            for offset, result in enumerate(chunk):
                results[index + offset * self.workers] = result
        for request, result in zip(requests, results, strict=True):
            assert result is not None
            self._settle(request, result, context)
        return [result for result in results if result is not None]

    def _settle(self, request: Request, result: Result, context: dict[str, object]) -> None:
        hero = managym.PlayerConfig("hero", request.deck, {}, self.villains[0].world)
        villain = self.villains[request.villain]
        attempt = GameAttempt(
            stream=0,
            seed=request.seed,
            seat=request.seat,
            matchup=pair_match(*((hero, villain) if request.seat == 0 else (villain, hero))),
            outcome=result.outcome,  # type: ignore[arg-type]
            actions=result.actions if result.outcome != "completed" else [],
            error_class=result.error_class,
            error=result.error,
            seconds=result.cpu_seconds,
        )
        # Every failure is written with its replay inputs; completed samples
        # only enter the rolling window, so the ledger stays small.
        if result.outcome == "completed":
            self.ledger.state.settle(attempt, ERROR_POLICY)
        else:
            self.ledger.record(attempt, {**context, "mode": request.mode, "villain": request.villain})
        if self.ledger.state.stop_reason is not None:
            raise GameErrorLimit(f"{self.ledger.state.error_rate:.1%} of the last {ERROR_POLICY.window} reward games failed")

    def close(self) -> None:
        self.pool.shutdown()


# --------------------------------------------------------------------------
# Builder rollouts and the update


@dataclass(frozen=True)
class Rollout:
    """`taken`: [40, n, t] counts before each pick; `actions`: [40, n]; `decks`: n decklists."""

    pools: Pools
    taken: Tensor
    actions: Tensor
    decks: list[dict[str, int]]


def sample_builds(model: SequentialBuilder, pools: Pools, names: list[list[str]], generator: torch.Generator) -> Rollout:
    taken = torch.zeros_like(pools.cards)
    states, actions = [], []
    rows = torch.arange(pools.cards.shape[0])
    with torch.no_grad():
        for _ in range(DECK_SIZE):
            probabilities = model(pools, taken).softmax(dim=-1)
            action = torch.multinomial(probabilities, 1, generator=generator).squeeze(1)
            states.append(taken.clone())
            actions.append(action)
            taken[rows, action] += 1
    decks = [
        {name: int(count) for name, count in zip(row_names, row, strict=False) if count}
        for row_names, row in zip(names, taken, strict=True)
    ]
    return Rollout(pools, torch.stack(states), torch.stack(actions), decks)


def advantages(rewards: list[float | None], builds: int) -> Tensor:
    """Leave-one-out within each pool's builds, then divided by the batch
    standard deviation. A build without a reward, or alone in its pool, gets 0."""
    out = torch.zeros(len(rewards))
    for start in range(0, len(rewards), builds):
        group = [(index, reward) for index, reward in enumerate(rewards[start : start + builds], start) if reward is not None]
        for index, reward in group:
            others = [other for other_index, other in group if other_index != index]
            if others:
                out[index] = reward - sum(others) / len(others)
    spread = out[out != 0].std() if (out != 0).sum() > 1 else torch.tensor(1.0)
    return out / (spread + 1e-6)


def update(
    model: SequentialBuilder,
    anchor: SequentialBuilder,
    optimizer: torch.optim.Optimizer,
    rollout: Rollout,
    weights: Tensor,
    kl: float,
) -> dict[str, float]:
    """One gradient step on every pick of every build (40 × n states in one batch)."""
    steps, count = rollout.actions.shape
    pools = rollout.pools.rows(torch.arange(count).repeat(steps))
    taken = rollout.taken.reshape(steps * count, -1)
    log_probabilities = model(pools, taken).log_softmax(dim=-1)
    with torch.no_grad():
        anchor_log = anchor(pools, taken).log_softmax(dim=-1)
    chosen = log_probabilities.gather(1, rollout.actions.reshape(-1, 1)).view(steps, count)
    # Illegal tokens are -inf in both; zero them before multiplying, since a
    # `where` over -inf - -inf still sends NaN gradients through the other branch.
    legal = torch.isfinite(log_probabilities)
    own = log_probabilities.masked_fill(~legal, 0.0)
    probabilities = own.exp() * legal
    divergence = (probabilities * (own - anchor_log.masked_fill(~legal, 0.0))).sum(-1).view(steps, count)
    entropy = -(probabilities * own).sum(-1)
    policy_loss = -(weights * chosen.sum(0)).mean()
    kl_per_build = divergence.sum(0).mean()
    optimizer.zero_grad()
    (policy_loss + kl * kl_per_build).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return {"policy_loss": policy_loss.item(), "kl_per_build": kl_per_build.item(), "pick_entropy": entropy.mean().item()}


def colour_spread(decks: list[dict[str, int]], builds: int, basics: tuple[str, ...]) -> float:
    """Share of pools whose sampled builds use more than one set of basic kinds."""
    kinds = [frozenset(name for name in basics if deck.get(name)) for deck in decks]
    groups = [kinds[start : start + builds] for start in range(0, len(kinds), builds)]
    return sum(len(set(group)) > 1 for group in groups) / len(groups)


# --------------------------------------------------------------------------
# Shared setup


def field_split(size: int) -> tuple[list[int], list[int]]:
    held = sorted(random.Random("mtg-349-rl-field").sample(range(size), HELD_VILLAINS))
    return [index for index in range(size) if index not in held], held


def corpus(arguments: argparse.Namespace) -> tuple[list[Pool], Vocabulary]:
    data = PoolCorpus.read(arguments.corpus)
    basics = tuple(sorted(data.provenance.basic_lands, key="Plains Island Swamp Mountain Forest".split().index))
    vocabulary = Vocabulary(cards=tuple(sorted({name for pool in data.pools for name in pool.cards})), basics=basics)
    return list(data.pools), vocabulary


def load_builder(path: Path, vocabulary: Vocabulary, width: int) -> SequentialBuilder:
    model = SequentialBuilder(len(vocabulary.cards), len(vocabulary.basics), width=width, layers=2, heads=4, dropout=0.1)
    model.load_state_dict(torch.load(path))
    return model.eval()


def shared_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--field", type=Path, required=True, help="Etude run spec whose deck source is the villain field")
    parser.add_argument("--checkpoint", type=Path, required=True, help="pilot checkpoint")
    parser.add_argument("--writer-names", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--width", type=int, default=64)


# --------------------------------------------------------------------------
# Train


def train(arguments: argparse.Namespace) -> None:
    pools, vocabulary = corpus(arguments)
    excluded = set(json.loads(arguments.exclude.read_text()))
    training = sorted((pool for pool in pools if pool.id not in excluded), key=lambda pool: pool.id)
    model = load_builder(arguments.weights, vocabulary, arguments.width)
    anchor = load_builder(arguments.weights, vocabulary, arguments.width)
    for parameter in anchor.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=arguments.lr)
    arguments.out.mkdir(parents=True, exist_ok=False)
    (arguments.out / "arguments.json").write_text(json.dumps({k: str(v) for k, v in vars(arguments).items()}, indent=1))
    rewards = Rewards(arguments, arguments.out / "game-errors.jsonl")
    train_villains, _ = field_split(len(rewards.villains))
    rng = random.Random(f"mtg-349-rl:{arguments.seed}")
    generator = torch.Generator().manual_seed(arguments.seed)
    torch.save(model.state_dict(), arguments.out / "update-0000.pt")
    reward_cpu = 0.0
    started = time.perf_counter()
    with (arguments.out / "updates.jsonl").open("a") as log:
        for step in range(1, arguments.updates + 1):
            update_started = time.perf_counter()
            chosen = rng.sample(training, arguments.pools)
            repeated = [pool for pool in chosen for _ in range(arguments.builds)]
            rollout = sample_builds(model, encode(repeated, vocabulary), [token_names(pool, vocabulary) for pool in repeated], generator)
            requests = [
                Request(deck, rng.choice(train_villains), rng.randrange(2**31), rng.randrange(2), arguments.arm)
                for deck in rollout.decks
                for _ in range(arguments.samples)
            ]
            rollout_seconds = time.perf_counter() - update_started
            results = rewards.run(requests, {"update": step, "arm": arguments.arm})
            reward_cpu += sum(result.cpu_seconds for result in results)
            per_build: list[float | None] = []
            for index in range(len(rollout.decks)):
                got = [r.reward for r in results[index * arguments.samples : (index + 1) * arguments.samples] if r.reward is not None]
                per_build.append(sum(got) / len(got) if got else None)
            stats = update(model, anchor, optimizer, rollout, advantages(per_build, arguments.builds), arguments.kl)
            valid = [reward for reward in per_build if reward is not None]
            row = {
                "update": step,
                "builds": len(per_build),
                "rewarded_builds": len(valid),
                "failed_samples": sum(result.outcome != "completed" for result in results),
                "mean_reward": sum(valid) / len(valid) if valid else None,
                "colour_spread": colour_spread(rollout.decks, arguments.builds, vocabulary.basics),
                **stats,
                "reward_cpu_seconds_total": reward_cpu,
                "rollout_seconds": rollout_seconds,
                "update_seconds": time.perf_counter() - update_started,
                "wall_seconds_total": time.perf_counter() - started,
                "error_rate": rewards.ledger.state.error_rate,
            }
            log.write(json.dumps(row) + "\n")
            log.flush()
            if step % arguments.save_every == 0 or step == arguments.updates:
                torch.save(model.state_dict(), arguments.out / f"update-{step:04d}.pt")
    rewards.close()


# --------------------------------------------------------------------------
# Evaluate checkpoints on held-out pools against the held-out villains


def schedule(pool: str, games: int, held: list[int]) -> list[tuple[int, int, int]]:
    rng = random.Random(f"mtg-349-rl-eval:{pool}")
    return [(villain, rng.randrange(2**31), game % 2) for game, villain in enumerate(rng.sample(held, games))]


def evaluate(arguments: argparse.Namespace) -> None:
    pools, vocabulary = corpus(arguments)
    wanted = set(json.loads(arguments.pools_file.read_text()))
    chosen = sorted((pool for pool in pools if pool.id in wanted), key=lambda pool: pool.id)
    encoded = encode(chosen, vocabulary)
    rewards = Rewards(arguments, arguments.out.with_suffix(".game-errors.jsonl"))
    _, held = field_split(len(rewards.villains))
    with arguments.out.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["checkpoint", "pool", "game", "villain", "seed", "hero_seat", "mode", "outcome", "reward"])
        for path in arguments.checkpoints:
            model = load_builder(path, vocabulary, arguments.width)
            taken = build(model, encoded, len(vocabulary.cards) + 1)
            requests, keys = [], []
            for row, pool in enumerate(chosen):
                deck = {name: int(count) for name, count in zip(token_names(pool, vocabulary), taken[row], strict=False) if count}
                for game, (villain, seed, seat) in enumerate(schedule(pool.id, arguments.games, held)):
                    for mode in ("value", "game"):
                        requests.append(Request(deck, villain, seed, seat, mode))
                        keys.append((pool.id, game, villain, seed, seat, mode))
            results = rewards.run(requests, {"checkpoint": str(path)})
            for key, result in zip(keys, results, strict=True):
                writer.writerow([path.name, *key, result.outcome, "" if result.reward is None else result.reward])
            file.flush()
            print(path, "done", flush=True)
    rewards.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    shared_arguments(training)
    training.add_argument("--arm", choices=("value", "game"), required=True)
    training.add_argument("--weights", type=Path, required=True, help="imitation builder weights to start from")
    training.add_argument("--exclude", type=Path, required=True, help="JSON list of pool ids never trained on")
    training.add_argument("--out", type=Path, required=True)
    training.add_argument("--updates", type=int, default=64)
    training.add_argument("--pools", type=int, default=16)
    training.add_argument("--builds", type=int, default=4)
    training.add_argument("--samples", type=int, default=1, help="reward samples per build")
    training.add_argument("--lr", type=float, default=1e-4)
    training.add_argument("--kl", type=float, default=0.01, help="reverse-KL weight to the starting builder")
    training.add_argument("--save-every", type=int, default=16)
    training.add_argument("--seed", type=int, default=0)
    evaluating = commands.add_parser("evaluate")
    shared_arguments(evaluating)
    evaluating.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    evaluating.add_argument("--pools-file", type=Path, required=True, help="JSON list of pool ids to build from")
    evaluating.add_argument("--games", type=int, default=10)
    evaluating.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    train(arguments) if arguments.command == "train" else evaluate(arguments)


if __name__ == "__main__":
    main()
