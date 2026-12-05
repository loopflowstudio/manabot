"""List or replay outstanding deals from the frozen Scene scoring revision."""

import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from etude.eval.records import assemble
from etude.eval.tournament import evaluating
from etude.experiment import state_of
from etude.jobs import fetch_checkpoints
from etude.run import RunListing, as_storage
from etude.train.read import read_all

from experiments import tla_scene_scale as study
from manabot.eval.tla_control import read_endpoint_deals
from manabot.infra.provenance import (
    ContractError,
    process_fingerprints,
    validate_runtime_fingerprints,
)
from manabot.recipes.tla_trophy_pools import corpus_path

EXPERIMENT = "tla_scene_scale"
REVISION = "e7b6dc71ba2adda5d6b557197abdbaaf52412929"
ENVIRONMENT = "52122c1c97a923ccab1cb5157590c9045bc0558eb48625fa3dcf1e53fb3ecb20"
SCORING_RUNTIME = {
    "engine_extension_sha256": (
        "5470f623411da9faca1eda2de56ba3644d63266ec4e28189d1be9bdcd3ee8e8a"
    ),
    "engine_source_sha256": (
        "e1ba4a9169f078552ed117f48cd2e7291c9e54481bdbe0a2a06fb92166213c3a"
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="Use Etude SDK 0.5.3 for the frozen store."
    )
    parser.add_argument("--source", required=True)
    parser.add_argument("--run", help="write deliveries under a fresh tournament name")
    parser.add_argument(
        "--directory", type=Path, help="local run and receipt directory"
    )
    parser.add_argument(
        "--limit", type=int, help="score at most this many pending deals"
    )
    parser.add_argument("--workers", type=int, default=1, help="CPU evaluation workers")
    args = parser.parse_args()
    if args.run and args.directory is None:
        parser.error("--run requires --directory")
    if args.limit is not None and (not args.run or args.limit < 1):
        parser.error("--limit requires --run and a positive deal count")
    if args.workers < 1:
        parser.error("--workers must be positive")

    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if head != REVISION:
        parser.error(f"run from the {REVISION} checkout")
    if args.run:
        try:
            validate_runtime_fingerprints(SCORING_RUNTIME, process_fingerprints())
        except ContractError as error:
            parser.error(str(error))
        if not corpus_path().is_file():
            parser.error(f"fetch the frozen TLA corpus before scoring: {corpus_path()}")
    storage = as_storage(args.source)
    listing = RunListing.read(storage, experiments={EXPERIMENT})
    state = state_of(
        read_all(listing, EXPERIMENT, metrics=frozenset()), EXPERIMENT, retained=()
    )
    grid = study.comparisons(state)
    for issue in grid.missing:
        print(issue, file=sys.stderr)
    if len(grid.arms) != len(study.ENCODER_COHORT):
        parser.error(f"expected four frozen training roots, found {len(grid.arms)}")
    jobs = study.scoring_jobs(grid.matchups)
    if not jobs:
        parser.error("no frozen recovery schedule")
    environment = jobs[0].tournament.environment
    if environment.identity != ENVIRONMENT:
        parser.error(
            f"expected scoring environment {ENVIRONMENT}, got {environment.identity}"
        )

    labels = {}
    matches = []
    for pair, job in zip(grid.matchups, jobs, strict=True):
        resolved, gaps = assemble([job.recorded()]).resolve(
            state.lines, experiment=EXPERIMENT
        )
        for gap in gaps:
            print(f"{pair.label}: {gap}", file=sys.stderr)
        for item in resolved.schedule():
            if item.match.key in labels:
                parser.error(f"duplicate match key in {pair.label}: {item.match.key}")
            labels[item.match.key] = (pair.family, pair.label)
            matches.append(item.match)
    deliveries = read_endpoint_deals(
        matches, experiment=EXPERIMENT, environment=environment, source=listing
    )
    pending = Counter()
    outstanding = []
    for deal in deliveries:
        if study.admitted_score(deal) is not None:
            continue
        family, label = labels[deal.match.key]
        pending[family] += 1
        outstanding.append(deal.match)
        print(label, study.held_out_index(deal.match.config), deal.match.key, sep="\t")
    scheduled = Counter(family for family, _ in labels.values())
    for family, total in sorted(scheduled.items()):
        count = pending[family]
        print(
            f"{family}: {total - count}/{total} admitted, {count} outstanding",
            file=sys.stderr,
        )
    print(f"Total: {len(outstanding)} of {len(matches)} outstanding", file=sys.stderr)

    if args.run and outstanding:
        from etude.eval.records import relocate_match

        directory = args.directory.resolve()
        directory.mkdir(parents=True, exist_ok=True)
        os.environ["MANABOT_EVAL_DEVICE"] = "cpu"
        os.environ["ETUDE_OUTPUT_DIR"] = str(directory)
        selected = outstanding[: args.limit]
        with TemporaryDirectory(prefix="scene-recovery-inputs-") as folder:
            paths = fetch_checkpoints(selected, state, (), Path(folder))
            local = [relocate_match(match, paths) for match in selected]
            if [match.key for match in local] != [match.key for match in selected]:
                raise ValueError("staging checkpoints changed the frozen match keys")
            with evaluating(
                environment,
                experiment=EXPERIMENT,
                matches=local,
                directory=directory,
                storages=(storage,),
                run=args.run,
            ) as recovery:
                print(
                    recovery.play_batch(
                        study.play_complete_deals, workers=args.workers
                    ),
                    file=sys.stderr,
                )


if __name__ == "__main__":
    main()
