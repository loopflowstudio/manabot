"""Ingest public game records and verify individual emitted positions."""

import argparse
from collections import Counter
from collections.abc import Iterator
from itertools import chain
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from manabot.infra.files import atomic_json
from manabot.tactics.ingest.coverage import coverage_turns
from manabot.tactics.ingest.reconstruct import catalog, observed_names
from manabot.tactics.ingest.replay_archive import seventeen_lands
from manabot.tactics.ingest.turn import ExtractedTurn
from manabot.tactics.ingest.verification import (
    INGEST_PROOF_LIMIT,
    ingest_format,
    response_check,
    verify_turn,
)
from manabot.tactics.play import matchup
from manabot.tactics.position import read_position
from manabot.tactics.proof import NodeBudget
from manabot.tactics.validation import review, validate
import managym


def run(turns: Iterator[ExtractedTurn], counters: Counter[str], out: Path) -> None:
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"{out} already holds data; choose a fresh output directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    cards = catalog()
    gaps: Counter[tuple[str, str, bool]] = Counter()
    reasons: Counter[str] = Counter()
    observed: set[str] = set()
    with TemporaryDirectory(dir=out.parent) as staging:
        output = Path(staging)
        (output / "positions").mkdir()
        with (output / "candidates.jsonl").open("w", encoding="utf-8") as stream:
            for turn in turns:
                counters["turning_points"] += 1
                observed.update(observed_names(turn))
                result = verify_turn(turn, cards)
                if result.status != "rejected":
                    counters["reconstructed"] += 1
                if result.status in ("replay_consistent", "verified"):
                    counters["replay_consistent"] += 1
                if result.reason is not None:
                    reasons[result.reason] += 1
                gaps.update(
                    {(gap.kind, gap.detail, gap.blocking) for gap in result.gaps}
                )
                verification = result.model_dump(mode="json", exclude={"position"})
                stream.write(
                    json.dumps(
                        {
                            "turn": turn.model_dump(mode="json"),
                            "verification": verification,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                if result.position is not None:
                    counters["verified"] += 1
                    atomic_json(
                        output / "positions" / f"{turn.key}.json",
                        result.position.model_dump(mode="json", exclude_none=True),
                    )

        atomic_json(
            output / "gaps.json",
            {
                "counts": dict(counters),
                "reasons": dict(reasons),
                "catalog_overlap": {
                    "supported": len(
                        observed & (cards.cards.keys() | cards.tokens.keys())
                    ),
                    "observed": len(observed),
                },
                "gaps": [
                    {
                        "kind": kind,
                        "detail": detail,
                        "blocking": blocking,
                        "count": count,
                    }
                    for (kind, detail, blocking), count in sorted(
                        gaps.items(), key=lambda row: (-row[1], row[0])
                    )
                ],
            },
        )
        output.rename(out)

    print("Funnel")
    for item in (
        "games_read",
        "turning_points",
        "reconstructed",
        "replay_consistent",
        "verified",
    ):
        print(f"  {item.replace('_', ' '):<20} {counters[item]:>6}")
    for label, count in sorted(reasons.items(), key=lambda row: (-row[1], row[0])):
        print(f"  {label} = {count}")
    for label in sorted(
        counters.keys()
        - {
            "archive_rows",
            "games_read",
            "turning_points",
            "reconstructed",
            "replay_consistent",
            "verified",
        }
    ):
        print(f"  {label} = {counters[label]}")
    print(f"Wrote {out}/{{candidates.jsonl,positions/,gaps.json}}")


def verify(path: Path, set_code: str | None = None) -> int:
    deck_format = ingest_format(set_code)
    position = read_position(path)
    validation = validate(position, deck_format=deck_format)
    verdict = review(validation)
    print(f"Position {position.key}")
    print(f"  suite = {verdict.decision} ({len(validation.proofs)} proof deals)")
    for reason in verdict.reasons:
        detail = f": {reason.message}" if reason.message else ""
        print(f"  {reason.code}{detail}")
    if (ladder := validation.ladder) is not None:
        print(f"  band = {ladder.band}")
        random = ladder.random
        print(f"  random_rate = {random.rate} ({random.solved}/{random.trials})")
    refuted = False
    if validation.proofs:
        proof = validation.proofs[0]
        if not any(failure.code == "win_failed" for failure in proof.failures):
            response = response_check(
                position,
                proof,
                matchup(position),
                budget=NodeBudget(INGEST_PROOF_LIMIT),
            )
            refuted = response.outcome == "refuted"
            print(
                f"  all_responses = {response.outcome} "
                f"(deal 0 only, seed {proof.seed}, {response.terminal_branches} terminal branches)"
            )
    return int(verdict.decision != "accept" or refuted)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("run")
    ingest.add_argument(
        "--source", required=True, choices=["17lands", "coverage", "mixed"]
    )
    ingest.add_argument("--set", dest="set_code", default="TLA")
    ingest.add_argument("--event", default="PremierDraft")
    ingest.add_argument("--rank", default="mythic")
    ingest.add_argument("--max-bytes", type=int, default=6_000_000)
    ingest.add_argument(
        "--cache-dir", type=Path, default=Path(".runs/tactics-ingest-cache")
    )
    ingest.add_argument("--out", type=Path, required=True)
    offline = commands.add_parser("verify")
    offline.add_argument("path", type=Path)
    offline.add_argument(
        "--set", dest="set_code", help="Limited booster set (default: TLA)"
    )
    args = parser.parse_args()
    try:
        if args.command == "verify":
            return verify(args.path, args.set_code)
        if args.source != "coverage":
            ingest_format(args.set_code)
        counters: Counter[str] = Counter()
        turns = chain(
            coverage_turns(args.cache_dir, counters)
            if args.source != "17lands"
            else (),
            seventeen_lands(
                args.set_code,
                args.event,
                args.rank,
                args.max_bytes,
                args.cache_dir,
                counters,
            )
            if args.source != "coverage"
            else (),
        )
        run(turns, counters, args.out)
        return 0
    except (ValueError, OSError, managym.AgentError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
