"""Read the two initial Colab screens from an archive of 2d3a0973f2."""

from pathlib import Path
from unittest.mock import patch

from etude.eval.query import statsdb
from etude.eval.records import TournamentRun, assemble
from etude.run import RunListing
from etude.storage import storage_from_uri

from experiments import search_ladder as ladder
from manabot.eval import search_benchmark as benchmark
from manabot.eval.tla_trophy_deals import scoring_sources

SOURCE = "r2://manabot/jobs/search_ladder"
LAUNCHES = {"w64": "evals-5e5d7c7ea8e3", "w384l8": "evals-367e8a369d4a"}
TARGETS = (("flat", 0.1), ("flat", 0.5), ("flat", 2.0), ("tree", 0.5))


def archived_sources() -> list[Path]:
    paths = scoring_sources()
    # This file was absent at launch and Git also omitted it from the hash.
    obsolete = Path.cwd() / "managym/extension.rs"
    assert not obsolete.exists() and obsolete in paths
    return [path for path in paths if path != obsolete]


def read_screens() -> None:
    store = storage_from_uri(SOURCE)
    listing = RunListing.read(store)
    with statsdb(ladder.EXPERIMENT, store) as db:
        for width, launch in LAUNCHES.items():
            records = {}
            for key in listing.objects:
                if key.startswith(launch + "/") and key.endswith("/tournament.json"):
                    record = TournamentRun.model_validate_json(store.get(key))
                    records[record.tournament.name] = record
            if len(records) != 3:
                print(f"{width}: {len(records)}/3 tournament manifests delivered")
                continue
            stage = ladder.read_stage(
                Path(f".lf/scratch/search-ladder/{width}-screen.json")
            )
            (digest,) = {
                record.tournament.environment.config["card_digest"]
                for record in records.values()
            }
            # Only the recorded digest enters this read. The local extension
            # may be newer and never plays or replays a game here.
            with (
                patch.object(benchmark, "scoring_sources", archived_sources),
                patch.object(
                    benchmark.managym,
                    "world_identity",
                    return_value={"card_digest": digest},
                ),
            ):
                results = []
                for job in ladder.jobs_for(stage):
                    record = records[job.tournament.name]
                    assert (
                        record.tournament.environment.identity
                        == job.tournament.environment.identity
                    )
                    scheduled = {
                        match.key
                        for seating in job.tournament.seatings
                        for match in seating.matches()
                    }
                    delivered = {
                        call.match.key for call in assemble([record]).schedule()
                    }
                    assert scheduled == delivered and len(scheduled) == 16
                    results.append(benchmark.search_results(db, job))
                print(ladder.render_results(stage, results))
                complete = {
                    arm.name: all(deal.score is not None for deal in deals)
                    for arm, deals in zip(stage.comparisons, results, strict=True)
                }
                for name, target in TARGETS:
                    if complete["raw"] and complete[name]:
                        print(
                            f"{width}/{name} "
                            + ladder.calibrate([stage], SOURCE, name, target)
                        )


if __name__ == "__main__":
    read_screens()
