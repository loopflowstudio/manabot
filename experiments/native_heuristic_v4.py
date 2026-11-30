"""Score the native heuristic against a sampled float32 checkpoint on TLA deals.

Use training deals for tuning and held-out deals for the final score. The
ordinary arena retains replay-checked games and native-seat behaviour counts.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
from time import perf_counter, perf_counter_ns

from etude.eval.records import Code, Match, checkpoint_player
from etude.eval.result import Result
import numpy as np
from pydantic import TypeAdapter

from experiments import tla_trophies as trophies
from experiments.eval_throughput import checkpoint_ref
from manabot.env.match import Match as GameMatch
from manabot.eval.admission import register_anchor
from manabot.eval.agent_loader import select_device
from manabot.eval.agents import checkpoint_reader, registration
from manabot.eval.behaviour import PlayCounts
from manabot.eval.evaluation import attempt_play_counts
from manabot.eval.pairing import PairingSpec
from manabot.eval.results import EvaluationRow, bootstrap_mean_interval
from manabot.eval.workers import eval_workers
from manabot.infra.files import atomic_json
from manabot.infra.identity import file_sha256
from manabot.sim.heuristic import HEURISTIC_VERSION, heuristic_source_paths
from manabot.sim.replay import read_trace
import managym

TRAIN_SEED = 1_492_900
LEGS = range(4)
ROWS = TypeAdapter(list[EvaluationRow])
EXPERIMENT = "native-heuristic-v4"


def behaviour(rows: Sequence[PlayCounts]) -> dict[str, float | None]:
    def rate(count: int, total: int) -> float | None:
        return count / total if total else None

    return {
        "land_play": rate(
            sum(r.lands_played for r in rows), sum(r.land_turns for r in rows)
        ),
        "spell_cast": rate(
            sum(r.casts_made for r in rows), sum(r.cast_turns for r in rows)
        ),
        "attack_rate": rate(
            sum(r.attackers_declared for r in rows),
            sum(r.attackers_offered for r in rows),
        ),
        "block_rate": rate(
            sum(r.blockers_declared for r in rows),
            sum(r.blockers_offered for r in rows),
        ),
        "chump_attack": rate(
            sum(r.attackers_lost_for_nothing for r in rows),
            sum(r.attackers_committed or 0 for r in rows),
        ),
    }


def setups(specs: Sequence[PairingSpec]) -> list[tuple[int, managym.GameSetup]]:
    return [
        (spec.deal, GameMatch(spec.matchup.match(leg)).to_rust())
        for spec in specs
        for leg in LEGS
    ]


def comparison_inputs(
    out: Path, games: Sequence[tuple[int, managym.GameSetup]]
) -> None:
    atomic_json(
        out / "baseline-games.json",
        [
            (
                seed,
                [{"name": p.name, "world": p.world, **p.deck.to_dict()} for p in setup],
            )
            for seed, setup in games
        ],
    )


def latency(games: Sequence[tuple[int, managym.GameSetup]]) -> dict[str, float | int]:
    samples: list[int] = []
    started = perf_counter()
    for seed, setup in games:
        env = managym.Env(seed=seed)
        selectors = [managym.Heuristic(max_actions=64) for _ in range(2)]
        obs, _ = env.reset(setup)
        for _ in range(10_000):
            selector = selectors[obs.agent.player_index]
            start = perf_counter_ns()
            index = selector.select_action(obs)
            samples.append(perf_counter_ns() - start)
            obs, _, done, truncated, _ = env.step(index)
            if truncated:
                raise RuntimeError(f"self-play truncated at seed {seed}")
            if done:
                break
        else:
            raise RuntimeError(f"self-play exceeded 10,000 choices at seed {seed}")
    return {
        "games": len(games),
        "seconds": perf_counter() - started,
        "decisions": len(samples),
        "mean_us": float(np.mean(samples)) / 1_000,
        "p99_us": float(np.percentile(samples, 99)) / 1_000,
        "max_us": max(samples) / 1_000,
    }


def summarize(
    out: Path, matches: Sequence[Match], failures: dict[str, str]
) -> dict[str, object]:
    by_player: tuple[list[PlayCounts], list[PlayCounts]] = ([], [])
    blocks: list[float] = []
    scores: list[float] = []
    losses = 0
    for match in matches:
        directory = out / "arena" / match.key
        if match.key in failures:
            continue
        rows = sorted(
            ROWS.validate_json((directory / "rows.json").read_bytes()),
            key=lambda row: row.leg,
        )
        if [row.leg for row in rows] != list(LEGS) or not all(
            row.valid for row in rows
        ):
            failures[match.key] = "one or more legs failed arena validation"
            continue
        counts = attempt_play_counts(directory, rows)
        if counts is None:
            raise ValueError(f"missing behaviour counts for {match.key}")
        block = []
        for row in rows:
            assert row.score_a is not None
            pair = counts[row.deal_seed, row.leg]
            for participant in (0, 1):
                by_player[participant].append(pair[(row.leg + participant) % 2])
            block.append(1.0 - row.score_a)
            if row.score_a == 1.0 and losses < 16:
                trace = read_trace(directory / row.trace_path)
                game = next(g for g in trace if g["leg"] == row.leg)
                atomic_json(out / "losses" / f"{row.deal_seed}-{row.leg}.json", game)
                losses += 1
        scores.extend(block)
        blocks.append(float(np.mean(block)))
    interval = None
    if blocks:
        indices = np.random.default_rng(529).integers(
            len(blocks), size=(10_000, len(blocks))
        )
        interval = bootstrap_mean_interval(blocks, indices).model_dump()
    return {
        "games": len(scores),
        "unscored_games": 4 * len(matches) - len(scores),
        "wins": scores.count(1.0),
        "losses": scores.count(0.0),
        "draws": scores.count(0.5),
        "score": interval,
        "failures": failures,
        "loss_samples": losses,
        "checkpoint_behaviour": behaviour(by_player[0]),
        "heuristic_behaviour": behaviour(by_player[1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "held_out"), required=True)
    parser.add_argument("--deals", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("mlx", "cpu"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timing-deals", type=int, default=4)
    args = parser.parse_args()

    if args.deals < 1 or not 0 <= args.timing_deals <= 32:
        parser.error("deals must be positive and timing-deals must be between 0 and 32")
    source = trophies.corpus_input()
    if file_sha256(trophies.corpus_path()) != source.sha256:
        raise ValueError("trophy corpus differs from its data manifest")
    pools = trophies.playable(args.split)
    needed = 2 * args.deals
    if len(pools) < needed:
        raise ValueError(f"{args.split} has fewer than {needed} playable trophy pools")

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "losses").mkdir(exist_ok=True)
    arena = f"{EXPERIMENT}-{args.split}"
    ref = checkpoint_ref(args.checkpoint, EXPERIMENT)
    checkpoint = checkpoint_player(ref)
    read = checkpoint_reader(1)
    sources = heuristic_source_paths()
    matches: list[Match] = []
    specs: dict[str, PairingSpec] = {}
    for index in range(args.deals):
        deal = trophies.held_out_deal(index)
        if args.split == "train":
            deal = deal.model_copy(update={"seed": TRAIN_SEED + index})
        spec = trophies.held_out_pairing(deal, pools, source.sha256, arena=arena)
        candidate = registration(
            checkpoint,
            name="candidate",
            match=spec.matchup.match(),
            content_suite=spec.matchup.content_suite,
            role="challenger",
            read=read,
        )
        # A code seat exposes the native selector's choices to the replay
        # reducer. A built-in seat steps inside the checkpoint's command.
        anchor = register_anchor(
            candidate, "heuristic", player_id="opponent", heuristic_actions=64
        )
        opponent = Code(
            name="heuristic",
            source=sources,
            config={"registration": anchor.model_dump(mode="json")},
        )
        match = Match(players=(checkpoint, opponent), config=deal, games=4)
        matches.append(match)
        specs[match.key] = spec

    comparison_inputs(out, setups(list(specs.values())[:32]))
    device = select_device(args.device)
    failures: dict[str, str] = {}

    def emit(match: Match, result: Result | Exception) -> None:
        if isinstance(result, Exception):
            failures[match.key] = f"{type(result).__name__}: {result}"

    started = perf_counter()
    with eval_workers(
        args.workers, device=device, output_dir=out, replay_workers=1
    ) as play:
        play(matches, emit, lambda match: specs[match.key])
    seconds = perf_counter() - started
    summary = {
        "checkpoint_sha256": ref.artifact.sha256,
        "corpus_sha256": source.sha256,
        "split": args.split,
        "deals": args.deals,
        "heuristic_version": HEURISTIC_VERSION,
        "device": device,
        "precision": "float32",
        "seconds": seconds,
        **summarize(out, matches, failures),
    }
    if args.timing_deals:
        summary["self_play"] = latency(
            setups(list(specs.values())[: args.timing_deals])
        )
    atomic_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
