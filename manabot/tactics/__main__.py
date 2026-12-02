"""Score win-or-lose tactics against a refuting villain with closed decklists."""

import argparse
import json
from pathlib import Path
import sys
from typing import get_args

from manabot.tactics.admission import (
    SUITE_ROOT,
    Admission,
    load_suite,
    make_admission,
    position_files,
    record_admissions,
    require_position_path,
)
from manabot.tactics.calibration import calibrate, write_calibration
from manabot.tactics.matrix import (
    MatrixEntry,
    cohort_entries,
    parse_matrix_entry,
    score_matrix,
    write_matrix,
)
from manabot.tactics.position import Category, read_position
from manabot.tactics.run import SolverSpec, score_suites, write_results
from manabot.tactics.validation import Validation, review, validate, validation_error


def validate_paths(
    root: Path,
    paths: list[Path],
    *,
    admit: bool,
    attempt: int,
    max_attempts: int,
) -> int:
    paths = paths or position_files(root)
    if not paths:
        raise ValueError("no tactics positions found")
    accepted: dict[Path, Admission] = {}
    records: list[dict[str, object]] = []
    for path in paths:
        position = None
        try:
            position = read_position(path)
            if admit:
                require_position_path(root, path, position)
            validation = validate(position)
        except (OSError, ValueError) as error:
            validation = Validation(errors=(validation_error(error),))
        verdict = review(validation, attempt=attempt, max_attempts=max_attempts)
        if admit and verdict.decision == "accept":
            assert position is not None
            accepted[path] = make_admission(position, validation)
        records.append(
            {
                "path": str(path),
                "position": position.key if position is not None else None,
                **verdict.model_dump(mode="json", exclude_none=True),
                "validation": validation.model_dump(mode="json"),
                "band": validation.ladder.band
                if validation.ladder is not None
                else None,
            }
        )
    if accepted:
        record_admissions(root, accepted)
    print(json.dumps(records[0] if len(records) == 1 else records, indent=2))
    return int(any(record["decision"] != "accept" for record in records))


def positive_int(value: str) -> int:
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return count


def checkpoint_file(value: str) -> Path:
    path = Path(value)
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"no checkpoint file at {path}")
    return path


def parse_solver(value: str) -> SolverSpec:
    if value in ("random", "heuristic", "flat_mc"):
        return value
    kind, _, path = value.partition(":")
    if kind == "checkpoint" and path:
        return checkpoint_file(path)
    raise argparse.ArgumentTypeError(
        "choose random, heuristic, flat_mc, or checkpoint:<path>"
    )


def main(argv: list[str] | None = None, *, root: Path = SUITE_ROOT) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m manabot.tactics",
        description=__doc__,
        epilog=f"Categories include {', '.join(get_args(Category))}.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    validate_parser = commands.add_parser(
        "validate",
        help="Prove the win, allowed prefixes and trap losses, then run the ladder",
        description=(
            "Prove a game win by the deadline against every legal reply. "
            "Outside playing_around, any unseen villain cards are basic lands "
            "whose identities the solver is never shown. "
            "For playing_around, derive the possible hidden hands from the deck and "
            "prove one strategy across all hands. Each trap must win with at least "
            "one hand known and fail when the hand is hidden. Check whether an "
            "unlisted format card can break the win while a trap can beat it."
        ),
    )
    validate_parser.add_argument("paths", nargs="*", type=Path)
    validate_parser.add_argument("--attempt", type=positive_int, default=1)
    validate_parser.add_argument("--max-attempts", type=positive_int, default=3)
    validate_parser.add_argument(
        "--admit",
        action="store_true",
        help="Record accepted positions from their suite paths",
    )

    score_parser = commands.add_parser(
        "score",
        help="Score the suite against a refuting villain",
        description=(
            "Score game wins against a refuting villain. Outside playing_around, any "
            "unseen villain cards are basic lands whose identities the solver is never "
            "shown. A playing_around position is solved only when hero wins in every "
            "world derived from the authored deck."
        ),
    )
    source = score_parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--checkpoint",
        dest="solver",
        metavar="CHECKPOINT",
        type=checkpoint_file,
        help="policy checkpoint that plays the hero greedily",
    )
    source.add_argument(
        "--solver",
        type=parse_solver,
        help="random (32 seeded trials), heuristic, flat_mc, or checkpoint:<path>",
    )
    score_parser.add_argument("--out", type=Path, required=True)
    score_parser.add_argument("--workers", type=positive_int, default=4)

    calibrate_parser = commands.add_parser(
        "calibrate", help="Compare tactics scores with held-out win rates"
    )
    calibrate_parser.add_argument("--checkpoints", type=Path, required=True)
    calibrate_parser.add_argument("--out", type=Path, required=True)
    calibrate_parser.add_argument("--workers", type=positive_int, default=4)

    matrix_parser = commands.add_parser(
        "matrix",
        help="Score multiple policies and emit a policy × category heat matrix",
    )
    matrix_parser.add_argument(
        "--solver",
        dest="solvers",
        action="append",
        default=[],
        help=(
            "Repeatable solver entry: random, heuristic, flat_mc, checkpoint:<path>, "
            "or <label>=<solver>"
        ),
    )
    matrix_parser.add_argument(
        "--checkpoints",
        type=Path,
        default=None,
        help="Optional calibration cohort JSON whose checkpoints are appended as rows",
    )
    matrix_parser.add_argument("--out", type=Path, required=True)
    matrix_parser.add_argument("--workers", type=positive_int, default=4)

    for command in (score_parser, calibrate_parser, matrix_parser):
        command.add_argument(
            "--backend",
            choices=("torch", "mlx"),
            default="torch",
            help="CPU float32 backend that opens checkpoints (default %(default)s)",
        )
        command.add_argument(
            "--subset",
            choices=("all", "tla", "tla-launch"),
            default="all",
            help=(
                "Choose all admitted positions, every position with TLA Limited decks "
                "(including playing_around), or the frozen 40-position TLA launch roster "
                "(default %(default)s)."
            ),
        )

    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            return validate_paths(
                root,
                args.paths,
                admit=args.admit,
                attempt=args.attempt,
                max_attempts=args.max_attempts,
            )
        suite = load_suite(root, args.subset)
        if args.command == "calibrate":
            calibration = calibrate(
                suite, args.checkpoints, workers=args.workers, backend=args.backend
            )
            report = write_calibration(args.out, calibration)
            incomplete = calibration.verdict == "incomplete"
            written = f"{args.out / 'results.json'} and {args.out / 'report.md'}"
        elif args.command == "matrix":
            entries: list[MatrixEntry] = [
                parse_matrix_entry(spec) for spec in args.solvers
            ]
            if args.checkpoints is not None:
                entries.extend(cohort_entries(args.checkpoints))
            matrix = score_matrix(
                suite, entries, workers=args.workers, backend=args.backend
            )
            report = write_matrix(args.out, matrix)
            incomplete = matrix.has_failures
            written = (
                f"{args.out / 'results.json'}, {args.out / 'report.md'}, "
                f"and {args.out / 'matrix.html'}"
            )
        else:
            (result,) = score_suites(
                suite, (args.solver,), workers=args.workers, backend=args.backend
            )
            report = write_results(args.out, result)
            incomplete = bool(result.failures)
            written = f"{args.out / 'results.json'} and {args.out / 'report.md'}"
        print(report, end="")
        print(f"Wrote {written}")
        return int(incomplete)
    except (OSError, ValueError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
