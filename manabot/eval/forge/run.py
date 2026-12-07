"""Play swapped-seat Forge fixtures and retain the fidelity of each leg."""

import argparse
from collections import Counter
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from functools import partial
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from manabot.eval.forge.bridge import forge_worker
from manabot.eval.forge.decks import smoke_fdn_deck
from manabot.eval.forge.protocol import Decision, GameRequest, Reply, Result, SeatId
from manabot.eval.forge.seats import heuristic_seat
from manabot.eval.forge.translate import Agreement, DecisionMetrics, translate
from manabot.eval.results import bootstrap_mean_interval, wilson_interval
from managym import GameSetup, PlayerConfig

_SCORE = {"win": 1.0, "loss": 0.0, "draw": 0.5}


@dataclass
class Leg:
    seed: int
    seat: SeatId
    result: Result
    metrics: DecisionMetrics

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
        "delegated_payments": sum(leg.metrics.delegated_payments for leg in legs),
        "translation_errors": sum(
            leg.result.translation_errors + leg.metrics.native_translation_errors
            for leg in legs
        ),
        "games_per_minute": 60.0 * len(scores) / elapsed,
        "legs": [
            {
                "seed": leg.seed,
                "seat": leg.seat,
                **leg.result.model_dump(exclude={"type"}),
                **asdict(leg.metrics),
            }
            for leg in legs
        ],
    }


def play_smoke(request: GameRequest, pairs: int, log_path: Path) -> dict:
    players = [
        PlayerConfig(str(i), {card.name: card.count for card in deck})
        for i, deck in enumerate(request.decks)
    ]
    setup = GameSetup(players, decklists="closed", mana_payment=("auto", "auto"))
    started = perf_counter()
    legs: list[Leg] = []
    with ExitStack() as worker:
        play = worker.enter_context(forge_worker(log_path))
        for pair in range(pairs):
            seed = request.seed + pair
            for seat in (0, 1):
                metrics = DecisionMetrics()
                choose = heuristic_seat()
                rng = random.Random(seed)
                decide = partial(translate, setup=setup, choose=choose, metrics=metrics)

                def respond(prompt: Decision) -> Reply:
                    return decide(prompt, seed=rng.getrandbits(64))

                result = play(
                    request.model_copy(update={"seed": seed, "seat": seat}), respond
                )
                legs.append(Leg(seed, seat, result, metrics))
                if result.outcome == "timeout_draw" and len(legs) < 2 * pairs:
                    worker.close()
                    timeout_log = log_path.with_name(f"{log_path.name}.{len(legs)}")
                    play = worker.enter_context(forge_worker(timeout_log))
    return summarize(legs, perf_counter() - started)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seat", choices=["heuristic"], default="heuristic")
    parser.add_argument("--deck-suite", choices=["smoke-fdn"], default="smoke-fdn")
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--forge-mc", choices=["off", "on", "max"], default="off")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.pairs < 1 or not -(2**63) <= args.seed <= 2**63 - args.pairs:
        parser.error("provide positive --pairs and a signed 64-bit seed for every pair")
    deck = smoke_fdn_deck()
    request = GameRequest(
        seed=args.seed, seat=0, decks=(deck, deck), forge_mc=args.forge_mc
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = play_smoke(request, args.pairs, args.out.with_suffix(".forge.log"))
    report.update(
        seat=args.seat,
        deck_suite=args.deck_suite,
        seed=args.seed,
        forge_mc=args.forge_mc,
    )
    output = json.dumps(report, indent=2) + "\n"
    args.out.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
