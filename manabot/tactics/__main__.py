"""Prove game wins against every legal reply and score ten MTG tactics categories."""

import argparse
import json
from multiprocessing.connection import Connection
from pathlib import Path
import sys

from manabot.backends import local_cpu_backend
from manabot.policy.protocol import BackendPolicy
from manabot.tactics.admission import (
    SUITE_ROOT,
    Admission,
    SuitePosition,
    load_suite,
    make_admission,
    position_files,
    record_admissions,
    require_position_path,
)
from manabot.tactics.calibration import calibrate, write_calibration
from manabot.tactics.position import read_position
from manabot.tactics.run import (
    SolverSpec,
    error_message,
    position_result,
    score_entry,
    score_suite,
    write_results,
)
from manabot.tactics.score import Baseline
from manabot.tactics.validation import Validation, review, validate, validation_error


def score_worker(
    connection: Connection, entries: tuple[SuitePosition, ...], solver: SolverSpec
) -> None:
    player: Baseline | BackendPolicy
    if isinstance(solver, Path):
        try:
            backend = local_cpu_backend("torch")
            player, _space = backend.load_policy(solver)
        except Exception as error:
            for entry in entries:
                connection.send(position_result(entry, failed=error_message(error)))
            return
    else:
        player = solver
    for entry in entries:
        connection.send(score_entry(entry, player))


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
        prog="python -m manabot.tactics", description=__doc__
    )
    commands = parser.add_subparsers(dest="command", required=True)

    validate_parser = commands.add_parser(
        "validate",
        help="Prove the win, allowed prefixes and trap losses, then run the ladder",
    )
    validate_parser.add_argument("paths", nargs="*", type=Path)
    validate_parser.add_argument("--attempt", type=positive_int, default=1)
    validate_parser.add_argument("--max-attempts", type=positive_int, default=3)
    validate_parser.add_argument("--admit", action="store_true")

    score_parser = commands.add_parser(
        "score", help="Score the suite against a refuting villain"
    )
    source = score_parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--checkpoint", dest="solver", metavar="CHECKPOINT", type=checkpoint_file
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

    for command in (score_parser, calibrate_parser):
        command.add_argument(
            "--subset",
            choices=("all", "tla", "tla-launch"),
            default="all",
            help=(
                "all admitted positions, every position with TLA Limited decks, "
                "or the frozen 40-position TLA launch roster (default: all)"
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
            calibration = calibrate(suite, args.checkpoints, workers=args.workers)
            report = write_calibration(args.out, calibration)
            incomplete = calibration.verdict == "incomplete"
        else:
            result = score_suite(suite, args.solver, workers=args.workers)
            report = write_results(args.out, result)
            incomplete = bool(result.failures)
        print(report, end="")
        print(f"Wrote {args.out / 'results.json'} and {args.out / 'report.md'}")
        return int(incomplete)
    except (OSError, ValueError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
