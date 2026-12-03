"""Compare three removal policies on complete TLA deals with the ordinary arena."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import islice
import json
from pathlib import Path
from time import perf_counter, perf_counter_ns, thread_time_ns

from etude.eval.records import Code, Match, checkpoint_player
from etude.eval.result import Result
import numpy as np

from experiments import tla_trophies as trophies
from experiments.eval_throughput import checkpoint_ref
from experiments.native_heuristic_v4 import LEGS, ROWS, TRAIN_SEED, setups
from manabot.eval.agent_loader import select_device
from manabot.eval.pairing import PairingSpec
from manabot.eval.results import bootstrap_mean_interval
from manabot.eval.workers import eval_workers
from manabot.infra.files import atomic_json
from manabot.infra.identity import canonical_sha256
from manabot.sim.heuristic import HEURISTIC_VERSION, heuristic_source_paths
import managym
from managym.recording import GameRecord
from managym.replay import walk

EXPERIMENT = "instant-removal-timing"
ARMS = ("v4", "hold", "hold+exceptions")
COMPARISONS = ((1, 0), (2, 0), (2, 1))


@dataclass(frozen=True)
class Cast:
    index: int
    turn: int
    window: str
    card: str


@dataclass
class Census:
    casts: Counter[str]
    without_mana: Counter[str]
    held_at_game_end: Counter[str]


@dataclass(frozen=True)
class Game:
    score: float
    candidate_seed: int
    trace: str
    casts: list[Cast]


def removal_window(obs: managym.Observation) -> str:
    own = obs.turn.active_player_id == obs.agent.id
    seat = "own" if own else "opponent"
    step = obs.turn.step
    if step in (
        managym.StepEnum.PRECOMBAT_MAIN_STEP,
        managym.StepEnum.POSTCOMBAT_MAIN_STEP,
    ):
        return f"{seat} main"
    if step == managym.StepEnum.COMBAT_BEGIN:
        return f"{seat} beginning of combat"
    if step in (
        managym.StepEnum.COMBAT_DECLARE_ATTACKERS,
        managym.StepEnum.COMBAT_DECLARE_BLOCKERS,
        managym.StepEnum.COMBAT_FIRST_STRIKE_DAMAGE,
        managym.StepEnum.COMBAT_DAMAGE,
        managym.StepEnum.COMBAT_END,
    ):
        return f"{seat} combat"
    if step == managym.StepEnum.ENDING_END:
        return f"{seat} end"
    return f"{seat} other priority"


def observe_game(record: GameRecord, seat: int, arm: str, census: Census) -> list[Cast]:
    """Expand native commitments to include priority passes the chooser skipped."""
    walker = walk(record, capture_choices=True)
    for _ in walker.run():
        pass
    if walker.stop is None or walker.stop.status != "complete":
        raise ValueError(f"cannot read commitments from {walker.stop}")
    source = walker.game
    env = managym.Env(
        seed=source.seed,
        skip_trivial=False,
        decision_memory=source.decision_memory,
        decision_memory_include_own=source.decision_memory_include_own,
    )
    obs, _ = env.reset(source.setup())
    choices = walker.choices()
    index = 0
    casts: list[Cast] = []
    held: dict[int, str] = {}
    # Collapse repeat priority in one step to one mana miss per copy.
    unavailable: set[tuple[int, int, str, int]] = set()
    done = False
    for _ in range(30_000):
        actions = obs.action_space.actions
        actor = obs.agent.player_index
        if len(actions) == 1:
            choice = 0
        else:
            if index >= len(choices) or choices[index][0] != actor:
                raise ValueError(
                    "expanded priorities do not follow the verified commitments"
                )
            choice = choices[index][1]
            index += 1
        if actor == seat:
            hand = {
                card.id: card.characteristics.name
                for card in obs.agent_cards
                if card.zone == managym.ZoneEnum.HAND
            }
            held = {card: window for card, window in held.items() if card in hand}
            action = actions[choice]
            cast = (
                action.focus[0]
                if action.action_type == managym.ActionEnum.PRIORITY_CAST_SPELL
                else None
            )
            for (
                card_id,
                open_window,
                has_mana,
            ) in managym._managym._heuristic_removal_opportunities(obs, arm):
                window = removal_window(obs)
                occurrence = (obs.turn.turn_number, int(obs.turn.step), window, card_id)
                if card_id == cast and open_window:
                    casts.append(
                        Cast(index - 1, obs.turn.turn_number, window, hand[card_id])
                    )
                    census.casts[window] += 1
                elif open_window and not has_mana:
                    unavailable.add(occurrence)
                elif not open_window and has_mana:
                    held[card_id] = window
            if cast is not None:
                held.pop(cast, None)
        obs, _, done, truncated, _ = env.step(choice)
        if done or truncated:
            break
    if not done or index != len(choices) or env.winner_index() != walker.stop.winner:
        raise ValueError("expanded priorities did not reach the verified result")
    final = env.observation_for_player(seat)
    final_hand = {
        card.id for card in final.agent_cards if card.zone == managym.ZoneEnum.HAND
    }
    census.without_mana.update(window for _, _, window, _ in unavailable)
    census.held_at_game_end.update(
        window for card, window in held.items() if card in final_hand
    )
    return casts


def arm_results(
    out: Path, matches: Sequence[Match], arm: str, failures: dict[str, str]
) -> tuple[dict[tuple[int, int], Game], Census]:
    games: dict[tuple[int, int], Game] = {}
    census = Census(Counter(), Counter(), Counter())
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
        paths = {row.trace_path for row in rows}
        records = {}
        for path in paths:
            for line in (directory / path).read_bytes().splitlines():
                record = GameRecord.model_validate_json(line)
                leg = record.context["evaluation"]["leg"]
                records[leg] = record
        for row in rows:
            assert row.score_a is not None
            seed = (row.model_extra or {}).get("player_a_seed")
            if type(seed) is not int:
                raise ValueError("arena row lacks the checkpoint's sampling seed")
            trace = str((directory / row.trace_path).relative_to(out))
            casts = observe_game(records[row.leg], (row.leg + 1) % 2, arm, census)
            games[row.deal_seed, row.leg] = Game(1.0 - row.score_a, seed, trace, casts)
    return games, census


def selector_latency(
    games: Sequence[tuple[int, managym.GameSetup]], arm: str
) -> dict[str, int | float]:
    samples: list[int] = []
    cpu_max = 0
    started = perf_counter()
    for seed, setup in games:
        env = managym.Env(seed=seed)
        selectors = [managym._managym._heuristic_with_timing(64, arm) for _ in range(2)]
        obs, _ = env.reset(setup)
        for _ in range(10_000):
            selector = selectors[obs.agent.player_index]
            start_cpu = thread_time_ns()
            start = perf_counter_ns()
            index = selector.select_action(obs)
            samples.append(perf_counter_ns() - start)
            cpu_max = max(cpu_max, thread_time_ns() - start_cpu)
            obs, _, done, truncated, _ = env.step(index)
            if truncated:
                raise ValueError(f"self-play truncated at seed {seed}")
            if done:
                break
        else:
            raise ValueError(f"self-play exceeded 10,000 choices at seed {seed}")
    return {
        "games": len(games),
        "seconds": perf_counter() - started,
        "decisions": len(samples),
        "mean_us": float(np.mean(samples)) / 1_000,
        "p99_us": float(np.percentile(samples, 99)) / 1_000,
        "max_us": max(samples) / 1_000,
        "max_cpu_us": cpu_max / 1_000,
    }


def matched_scores(arms: Sequence[dict[tuple[int, int], Game]]) -> dict[str, object]:
    coordinates = sorted(arms[0])
    if not coordinates or any(sorted(arm) != coordinates for arm in arms):
        raise ValueError("every arm must settle the same deal legs")
    if len(coordinates) % len(LEGS) or any(
        [leg for _, leg in coordinates[start : start + len(LEGS)]] != list(LEGS)
        or coordinates[start][0] != coordinates[start + len(LEGS) - 1][0]
        for start in range(0, len(coordinates), len(LEGS))
    ):
        raise ValueError("every deal must have four legs")
    seeds = [[arm[key].candidate_seed for key in coordinates] for arm in arms]
    if any(arm_seeds != seeds[0] for arm_seeds in seeds[1:]):
        raise ValueError("checkpoint sampling seeds differ across comparison arms")
    deal_scores = (
        np.array([[arm[key].score for key in coordinates] for arm in arms])
        .reshape(len(ARMS), -1, 4)
        .mean(axis=-1)
    )
    indices = np.random.default_rng(529).integers(
        deal_scores.shape[1], size=(10_000, deal_scores.shape[1])
    )
    examples = {}
    for left, right in COMPARISONS:
        key = f"{ARMS[left]} minus {ARMS[right]}"
        examples[key] = list(
            islice(
                (
                    {
                        "seed": coord[0],
                        "leg": coord[1],
                        ARMS[left]: asdict(arms[left][coord]),
                        ARMS[right]: asdict(arms[right][coord]),
                    }
                    for coord in coordinates
                    if arms[left][coord].score != arms[right][coord].score
                    and arms[left][coord].casts != arms[right][coord].casts
                ),
                4,
            )
        )
    return {
        "seed_coordinates_sha256": canonical_sha256(
            [(*coord, seed) for coord, seed in zip(coordinates, seeds[0], strict=True)]
        ),
        "arm_scores": {
            name: bootstrap_mean_interval(scores, indices).model_dump()
            for name, scores in zip(ARMS, deal_scores, strict=True)
        },
        "paired_deltas": {
            f"{ARMS[left]} minus {ARMS[right]}": bootstrap_mean_interval(
                deal_scores[left] - deal_scores[right], indices
            ).model_dump()
            for left, right in COMPARISONS
        },
        "divergent_examples": examples,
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
    if args.deals < 1 or not 0 <= args.timing_deals <= args.deals:
        parser.error("deals must be positive and timing-deals must fit within the run")

    source = trophies.corpus_input()
    pools = trophies.playable(args.split)
    if len(pools) < 2 * args.deals:
        raise ValueError(
            f"{args.split} has fewer than {2 * args.deals} playable trophy pools"
        )
    ref = checkpoint_ref(args.checkpoint, EXPERIMENT)
    checkpoint = checkpoint_player(ref)
    sources = heuristic_source_paths()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device)
    matches: dict[str, list[Match]] = {arm: [] for arm in ARMS}
    specs: dict[str, PairingSpec] = {}
    for index in range(args.deals):
        deal = trophies.held_out_deal(index)
        if args.split == "train":
            deal = deal.model_copy(update={"seed": TRAIN_SEED + index})
        spec = trophies.filtered_pool_pairing(
            deal, pools, source.sha256, arena=f"{EXPERIMENT}-{args.split}"
        )
        for arm in ARMS:
            opponent = Code(
                name="heuristic",
                source=sources,
                config={
                    "version": HEURISTIC_VERSION,
                    "max_actions": 64,
                    "removal_timing": arm,
                },
            )
            match = Match(players=(checkpoint, opponent), config=deal, games=4)
            matches[arm].append(match)
            specs[match.key] = spec

    failures: dict[str, str] = {}

    def emit(match: Match, result: Result | Exception) -> None:
        if isinstance(result, Exception):
            failures[match.key] = f"{type(result).__name__}: {result}"

    by_arm: dict[str, dict[str, object]] = {}
    results: list[dict[tuple[int, int], Game]] = []
    with eval_workers(
        args.workers, device=device, output_dir=out, replay_workers=1
    ) as play:
        for arm, pairings in matches.items():
            started = perf_counter()
            play(pairings, emit, lambda match: specs[match.key])
            seconds = perf_counter() - started
            games, census = arm_results(out, pairings, arm, failures)
            results.append(games)
            by_arm[arm] = {
                "games": len(games),
                "unscored_games": 4 * args.deals - len(games),
                "arena_seconds": seconds,
                "timing": {
                    "cast": dict(census.casts),
                    "window_open_without_mana": dict(census.without_mana),
                    "held_at_game_end": dict(census.held_at_game_end),
                },
            }
            if args.timing_deals:
                by_arm[arm]["self_play"] = selector_latency(
                    setups([specs[m.key] for m in pairings[: args.timing_deals]]), arm
                )
    summary = {
        "checkpoint_sha256": ref.artifact.sha256,
        "corpus_sha256": source.sha256,
        "split": args.split,
        "deals": args.deals,
        "device": device,
        "precision": "float32",
        "arms": by_arm,
        "failures": failures,
    }
    if not failures:
        summary.update(matched_scores(results))
    atomic_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
