"""Play swapped-seat Forge fixtures or measure the same seat without a JVM."""

import argparse
from collections import Counter
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
import json
from math import isfinite
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from manabot.eval.forge.bridge import forge_worker
from manabot.eval.forge.control import play_control
from manabot.eval.forge.decks import (
    ScheduledPair,
    random_pool_decks,
    smoke_fdn_deck,
    trophy_main_decks,
)
from manabot.eval.forge.protocol import (
    DEFAULT_GAME_SECONDS,
    MAX_GAME_SECONDS,
    Decision,
    ForgeMC,
    Reply,
    Result,
    SeatId,
)
from manabot.eval.forge.seats import (
    SEARCH_SECONDS,
    EvaluationSeat,
    TimedChoice,
    checkpoint_seat,
    summarize_search,
)
from manabot.eval.forge.translate import (
    Agreement,
    DecisionMetrics,
    PositionLoss,
    translate,
)
from manabot.eval.probe_decks import FDN_POOLS, TLA_POOLS
from manabot.eval.results import bootstrap_mean_interval
from manabot.infra.confidence import wilson_interval
from managym import Env, Observation

_SCORE = {"win": 1.0, "loss": 0.0, "draw": 0.5}


@dataclass
class Leg:
    deck_id: str
    seed: int
    seat: SeatId
    result: Result
    metrics: DecisionMetrics
    search: list[TimedChoice] = field(default_factory=list)

    @property
    def score(self) -> float | None:
        return _SCORE.get(self.result.outcome)


def summarize(legs: Sequence[Leg], elapsed: float) -> dict:
    counts = Counter(leg.result.outcome for leg in legs)
    fallback_counts = Counter(
        (f.method, f.reason) for leg in legs for f in leg.result.fallbacks
    )
    fallback_count = sum(fallback_counts.values())
    bridged = sum(leg.result.bridged_decisions for leg in legs)
    rebuilt_prompts = sum(leg.metrics.rebuilt_prompts for leg in legs)
    opaque_stack_prompts = sum(leg.metrics.opaque_stack_prompts for leg in legs)
    stack_total = sum(len(leg.metrics.rebuilt_stack_non_spell_ids) for leg in legs)
    stack_executable = sum(
        len(leg.metrics.rebuilt_stack_executable_ids) for leg in legs
    )
    agreement = Agreement()
    for leg in legs:
        agreement.add(leg.metrics.agreement)
    scores = [score for leg in legs if (score := leg.score) is not None]
    clean_scores = [
        score
        for leg in legs
        if not leg.result.fallbacks
        and not leg.result.translation_errors
        and not leg.metrics.native_translation_errors
        and (score := leg.score) is not None
    ]
    pairs = list(zip(legs[::2], legs[1::2], strict=True))
    mirrored = bool(pairs) and all(
        second.result.opening_deal_mirrored is True for _, second in pairs
    )
    paired_ci = None
    if mirrored and len(scores) == len(legs):
        indices = np.random.default_rng(0).integers(
            0, len(pairs), size=(10_000, len(pairs))
        )
        interval = bootstrap_mean_interval(
            np.asarray(scores).reshape(-1, 2).mean(axis=1), indices
        )
        paired_ci = [interval.lower, interval.upper]
    return {
        "pairs": len(pairs),
        "pairs_verified_mirrored": mirrored,
        "games": {
            "wins": counts["win"],
            "losses": counts["loss"],
            "draws": counts["draw"],
            "timeout_draws": counts["timeout_draw"],
        },
        "win_rate": sum(scores) / len(scores) if scores else None,
        "wilson_95_ci": wilson_interval(sum(scores), len(scores)) if scores else None,
        "paired_deal_95_ci": paired_ci,
        "zero_fallback_win_rate": sum(clean_scores) / len(clean_scores)
        if clean_scores
        else None,
        "bridged_decisions": bridged,
        "auto_pass_no_options": sum(leg.result.auto_pass_no_options for leg in legs),
        "legal_set_agreement": agreement.fractions(),
        "legal_set_counts": asdict(agreement),
        "fallback_count": fallback_count,
        "fallback_rate": fallback_count / (bridged + fallback_count)
        if bridged + fallback_count
        else None,
        "fallbacks_per_game": fallback_count / len(legs) if legs else None,
        "fallback_breakdown": [
            {"method": method, "reason": reason, "count": count}
            for (method, reason), count in sorted(fallback_counts.items())
        ],
        "delegated_payments": sum(
            leg.result.delegated_payments + leg.metrics.delegated_payments
            for leg in legs
        ),
        "rebuilt_stack_non_spell_total": stack_total,
        "rebuilt_stack_executable": stack_executable,
        "rebuilt_stack_executable_rate": stack_executable / stack_total
        if stack_total
        else None,
        "opaque_stack_prompt_rate": opaque_stack_prompts / rebuilt_prompts
        if rebuilt_prompts
        else None,
        "translation_errors": sum(
            leg.result.translation_errors + leg.metrics.native_translation_errors
            for leg in legs
        ),
        "games_per_minute": 60.0 * len(scores) / elapsed,
        "legs": [
            {
                "deck_id": leg.deck_id,
                "seed": leg.seed,
                "seat": leg.seat,
                **leg.result.model_dump(exclude={"type"}),
                "agreement": asdict(leg.metrics.agreement),
                "delegated_payments": leg.result.delegated_payments
                + leg.metrics.delegated_payments,
                "native_translation_errors": leg.metrics.native_translation_errors,
                "rebuilt_prompts": leg.metrics.rebuilt_prompts,
                "opaque_stack_prompts": leg.metrics.opaque_stack_prompts,
                "rebuilt_stack_non_spell_total": len(
                    leg.metrics.rebuilt_stack_non_spell_ids
                ),
                "rebuilt_stack_executable": len(
                    leg.metrics.rebuilt_stack_executable_ids
                ),
            }
            for leg in legs
        ],
    }


def play_forge(
    pairs: Sequence[ScheduledPair],
    log_path: Path,
    policy: EvaluationSeat,
    *,
    forge_mc: ForgeMC = "off",
    game_seconds: int = DEFAULT_GAME_SECONDS,
) -> dict:
    started = perf_counter()
    legs: list[Leg] = []
    with ExitStack() as worker:
        play = worker.enter_context(forge_worker(log_path))
        for pair in pairs:
            for request in pair.games(forge_mc, game_timeout_seconds=game_seconds):
                seed = request.seed
                setup = policy.setup(request, control=False)
                metrics = DecisionMetrics()
                search: list[TimedChoice] = []
                choose_native = policy.open_game(rows=search)
                rng = random.Random(seed % 2**64)
                samples = random.Random(f"policy:{seed}")
                game_deadline = perf_counter() + request.game_timeout_seconds

                def respond(prompt: Decision) -> Reply:
                    # One socket prompt can expand to many native sub-decisions.
                    deadline = min(game_deadline, perf_counter() + SEARCH_SECONDS)

                    def choose(env: Env, obs: Observation, loss: PositionLoss) -> int:
                        return choose_native(
                            env,
                            obs,
                            samples.getrandbits(64),
                            deadline=deadline,
                            loss=loss,
                        )

                    return translate(
                        prompt, setup, choose, metrics, seed=rng.getrandbits(64)
                    )

                result = play(request, respond)
                legs.append(
                    Leg(pair.deck_id, seed, request.seat, result, metrics, search)
                )
                if result.outcome == "timeout_draw" and len(legs) < 2 * len(pairs):
                    worker.close()
                    timeout_log = log_path.with_name(f"{log_path.name}.{len(legs)}")
                    play = worker.enter_context(forge_worker(timeout_log))
    report = summarize(legs, perf_counter() - started)
    if policy.search is not None:
        report["search"] = summarize_search([row for leg in legs for row in leg.search])
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seat", choices=["heuristic", "checkpoint"], default="heuristic"
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--decklists", choices=["closed", "open"], default="closed")
    parser.add_argument(
        "--precision", choices=["auto", "float32", "bf16"], default="auto"
    )
    parser.add_argument("--search", choices=["none", "flat_mirror"], default="none")
    parser.add_argument("--search-budget", type=int)
    parser.add_argument("--search-depth", type=int)
    parser.add_argument("--search-beta", type=float)
    parser.add_argument("--search-threads", type=int, default=1)
    parser.add_argument("--game-seconds", type=int, default=600)
    parser.add_argument("--control", action="store_true")
    parser.add_argument(
        "--deck-suite",
        choices=["smoke-fdn", "fdn-trophies", "tla-trophies", "random-pools"],
        default="smoke-fdn",
    )
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--forge-mc", choices=["off", "on", "max"], default="off")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.pairs < 1 or not -(2**63) <= args.seed <= 2**63 - args.pairs:
        parser.error("provide positive --pairs and a signed 64-bit seed for every pair")
    if (args.seat == "checkpoint") != (args.checkpoint is not None):
        parser.error("--seat checkpoint and --checkpoint PATH must be used together")
    if args.deterministic and args.checkpoint is None:
        parser.error("--deterministic requires a checkpoint")
    if args.control and args.forge_mc != "off":
        parser.error("--forge-mc does not apply to --control")
    if not 1 <= args.game_seconds <= MAX_GAME_SECONDS:
        parser.error(f"--game-seconds must be in 1..{MAX_GAME_SECONDS}")
    search = None
    if args.search == "flat_mirror":
        if not args.checkpoint or args.decklists != "open" or args.deterministic:
            parser.error(
                "flat_mirror requires --checkpoint and --decklists open without --deterministic"
            )
        sizes = (args.search_budget, args.search_depth, args.search_threads)
        if any(value is not None and value < 1 for value in sizes) or (
            args.search_beta is not None
            and (args.search_beta <= 0 or not isfinite(args.search_beta))
        ):
            parser.error(
                "search budget, depth, threads and beta must be positive and finite"
            )
        from manabot.eval.search_benchmark import END_OF_TURN_SEARCH, SearchArm

        params = END_OF_TURN_SEARCH.params | {
            "gate": "no_mana_payment",
            "threads": args.search_threads,
        }
        if args.search_budget is not None:
            del params["worlds"]
        if args.search_depth is not None:
            params["depth"] = args.search_depth
        if args.search_beta is not None:
            params["beta"] = args.search_beta
        search = SearchArm(
            algorithm=END_OF_TURN_SEARCH.algorithm,
            budget=args.search_budget,
            params=params,
        )
    policy = (
        checkpoint_seat(
            args.checkpoint,
            deterministic=args.deterministic,
            decklists=args.decklists,
            precision=args.precision,
            search=search,
        )
        if args.checkpoint
        else EvaluationSeat(decklists=args.decklists)
    )
    screening = None
    corpora = {"fdn-trophies": FDN_POOLS, "tla-trophies": TLA_POOLS}
    if args.deck_suite in corpora:
        decks, screening = trophy_main_decks(
            args.pairs, args.seed, corpus=corpora[args.deck_suite]
        )
        scheduled_decks = list(decks.items())
    elif args.deck_suite == "random-pools":
        decks, screening = random_pool_decks(args.pairs, args.seed)
        scheduled_decks = list(decks.items())
    else:
        scheduled_decks = [("smoke-fdn", smoke_fdn_deck())] * args.pairs
    pairs = [
        ScheduledPair(deck_id, args.seed + i, deck)
        for i, (deck_id, deck) in enumerate(scheduled_decks)
    ]
    policy.warm(next(pairs[0].games()), control=args.control)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = (
        play_control(pairs, policy, game_seconds=args.game_seconds)
        if args.control
        else play_forge(
            pairs,
            args.out.with_suffix(".forge.log"),
            policy,
            forge_mc=args.forge_mc,
            game_seconds=args.game_seconds,
        )
    )
    report.update(
        **policy.receipt(),
        seat=args.seat,
        deck_suite=args.deck_suite,
        deck_screening=screening,
        seed=args.seed,
        game_seconds=args.game_seconds,
        forge_mc=None if args.control else args.forge_mc,
        control=args.control,
    )
    output = json.dumps(report, indent=2) + "\n"
    args.out.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
