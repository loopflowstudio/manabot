"""Score the native heuristic against a sampled float32 checkpoint on TLA deals.

Use training deals for tuning and held-out deals for the final score. The
vector runner settles replay-checked deals; each leg's record is retained and
replayed once more for both seats' behaviour counts.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import replace
import json
from pathlib import Path
import shutil
from time import perf_counter, perf_counter_ns

from etude.eval.records import Match, checkpoint_player
from etude.eval.result import Result, Tables
from etude.report import Report, markdown_file
import numpy as np

from experiments import tla_trophies as trophies
from experiments.eval_throughput import checkpoint_ref
from manabot.env.match import Match as GameMatch
from manabot.eval.agent_loader import select_device
from manabot.eval.behaviour import Play, PlayCounts
from manabot.eval.pairing import PairingSpec, leg_directory
from manabot.eval.results import bootstrap_mean_interval
from manabot.eval.workers import eval_workers
from manabot.infra.files import atomic_json
from manabot.infra.identity import file_sha256
from manabot.sim.heuristic import HEURISTIC_VERSION
from manabot.sim.replay import verify_record
import managym
from managym.recording import GameRecord
from managym.statistics import Reduction

TRAIN_SEED = 1_492_900
LEGS = range(4)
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


def retained_counts(
    directory: Path, spec: PairingSpec
) -> list[tuple[PlayCounts, PlayCounts]]:
    """Native-seat play counts of each leg, replayed from its retained record."""
    counts = []
    for leg in LEGS:
        record = GameRecord.model_validate_json(
            (directory / f"{spec.deal}.{leg}.jsonl").read_bytes()
        )
        reduction = Reduction((Play(),))
        receipt, _ = verify_record(record, failed=False, reduction=reduction)
        rows = reduction.rows[0]
        if not receipt.passed or reduction.error is not None or len(rows) != 2:
            raise ValueError(f"behaviour replay failed for deal {spec.deal} leg {leg}")
        counts.append((rows[0], rows[1]))
    return counts


def summarize(
    out: Path,
    matches: Sequence[Match],
    specs: Mapping[str, PairingSpec],
    results: Mapping[str, Result],
    failures: dict[str, str],
) -> dict[str, object]:
    by_player: tuple[list[PlayCounts], list[PlayCounts]] = ([], [])
    blocks: list[float] = []
    scores: list[float] = []
    losses = 0
    for match in matches:
        if match.key in failures:
            continue
        spec = specs[match.key]
        plays = sorted(
            (row for row in results[match.key].tables["plays"] if row["seat"] == 0),
            key=lambda row: int(row["game"] or 0),
        )
        if not all(row["valid"] for row in plays):
            failures[match.key] = "one or more legs failed arena validation"
            continue
        directory = leg_directory(match, out)
        block = []
        for leg, pair in enumerate(retained_counts(directory, spec)):
            for participant in (0, 1):
                by_player[participant].append(pair[(leg + participant) % 2])
            score = float(plays[leg]["score"] or 0.0)
            block.append(1.0 - score)
            if score == 1.0 and losses < 16:
                shutil.copyfile(
                    directory / f"{spec.deal}.{leg}.jsonl",
                    out / "losses" / f"{spec.deal}-{leg}.json",
                )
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
    device = select_device(args.device)
    # A code seat exposes the native selector's choices to the replay reducer.
    opponent = trophies.trophy_heuristic(HEURISTIC_VERSION)
    matches: list[Match] = []
    specs: dict[str, PairingSpec] = {}
    for index in range(args.deals):
        deal = trophies.held_out_deal(index)
        if args.split == "train":
            deal = deal.model_copy(update={"seed": TRAIN_SEED + index})
        spec = trophies.filtered_pool_pairing(deal, pools, source.sha256, arena=arena)
        match = Match(players=(checkpoint, opponent), config=deal, games=4)
        matches.append(match)
        specs[match.key] = replace(spec, keep_game_logs=True)

    failures: dict[str, str] = {}
    results: dict[str, Result] = {}

    def emit(match: Match, result: Tables | Result | Exception) -> None:
        if isinstance(result, Exception):
            failures[match.key] = f"{type(result).__name__}: {result}"
        else:
            results[match.key] = (
                result if isinstance(result, Result) else Result(tables=result)
            )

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
        **summarize(out, matches, specs, results, failures),
    }
    if args.timing_deals:
        summary["self_play"] = latency(
            setups(list(specs.values())[: args.timing_deals])
        )
    atomic_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    if failures:
        raise SystemExit(1)


def report() -> Report:
    return Report(
        title="Native heuristic v4 on TLA trophy decks",
        summary=(
            "Pre-review v4 beat v3 in 105 of 128 games, and the per-clause "
            "selector averaged 4.37 µs while scoring 33.9% against trained w160l8."
        ),
        tier="experiment",
        verdict="promoted",
        tags=("evaluation", "heuristic", "tla", "latency"),
        revisit=(
            "A priority change has matched-position evidence and a held-out score.",
            "Wide-board selector latency matters on a latency-critical path.",
        ),
        body=markdown_file("reports/native_heuristic_v4.md"),
        evals=(),
        perf=(),
        ml=(),
    )


if __name__ == "__main__":
    main()
