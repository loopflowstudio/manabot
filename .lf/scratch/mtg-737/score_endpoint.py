"""Resume the frozen Scene endpoint on the writer engine with a 300 s leg cap."""

import argparse
from collections.abc import Sequence
from dataclasses import replace
import hashlib
from inspect import getsource
from pathlib import Path

from duckdb import DuckDBPyConnection
from etude.eval.query import statsdb
from etude.eval.records import (
    Benchmark,
    Environment,
    Match,
    assemble,
    digest,
    relocate_player,
)
from etude.eval.result import Emit
from etude.eval.tournament import evaluating
from etude.jobs import EvalJob, ExperimentState, fetch_checkpoints
from etude.storage import storage_from_uri

from experiments import tla_scene_encoder_2x2 as study
from manabot.eval.batch_play import SpecFor, play_deals
from manabot.eval.pairing import PairingSpec
from manabot.eval.tla_control import EndpointDeal, read_endpoint_deals
from manabot.eval.tla_trophy_deals import scoring_sources, trophy_pairings
from manabot.infra.provenance import source_bundle_sha256
import managym

EXPERIMENT = "tla_scene_encoder_2x2"
STAGES = ("equal-time", "fdn", "equal-update", "own-u50")
LEGACY_FILES = "7c492620b9500bcc17520decdf57da69375b985a0e711d3d240590e9e146c798"
WRITER_CARDS = "cabcaa824d239809b672dc89a264a8cbca038598be0c3f1d9fcf560c8d7e75ae"
GAME_SECONDS = 300
PROBE_DEAL = 40939
PROBE_TAG = study.comparison_tag("equal-time", "gru-frames", study.NATIVE, 73702)


def amended_pairing(spec_for: SpecFor[study.Deal]) -> SpecFor[study.Deal]:
    def pairing(match: Match[study.Deal]) -> PairingSpec:
        spec = spec_for(match)
        return replace(
            spec, game_seconds=GAME_SECONDS, keep_game_logs=spec.deal == PROBE_DEAL
        )

    return pairing


def play_tla(matches: Sequence[Match[study.Deal]], emit: Emit[study.Deal]) -> None:
    play_deals(
        matches,
        emit,
        amended_pairing(trophy_pairings()),
        device="cpu",
        replay_workers=2,
    )


def play_fdn(matches: Sequence[Match[study.Deal]], emit: Emit[study.Deal]) -> None:
    play_deals(
        matches,
        emit,
        amended_pairing(study.fdn_pairing),
        device="cpu",
        replay_workers=2,
    )


def amended_environment(before: Environment, files: str) -> Environment:
    return before.model_copy(
        update={
            "files": files,
            "config": {**before.config, "game_seconds": GAME_SECONDS},
        }
    )


def scorer_files() -> str:
    engine_and_scorer = source_bundle_sha256(
        [
            *(path for path in scoring_sources() if path.is_file()),
            Path(study.__file__).resolve(),
            Path(study.tla_scene_object_stats.__file__).resolve(),
        ]
    )
    callbacks = "".join(map(getsource, (amended_pairing, play_tla, play_fdn)))
    return hashlib.sha256(
        bytes.fromhex(engine_and_scorer) + callbacks.encode()
    ).hexdigest()


def environments(
    legacy: Environment, stage: str, files: str | None
) -> tuple[Environment, ...]:
    if stage == "early" or files is None:
        return (legacy,)
    return (legacy, amended_environment(legacy, files))


def endpoint_deliveries(
    matches: Sequence[Match], db: DuckDBPyConnection, sources: tuple[Environment, ...]
) -> dict[str, tuple[Environment, EndpointDeal]]:
    """Use a sealed score once, scoped to the arena that played it."""
    deliveries = {}
    for environment in sources:
        pending = [
            match
            for match in matches
            if match.key not in deliveries or deliveries[match.key][1].score is None
        ]
        for deal in read_endpoint_deals(pending, db=db, environment=environment):
            deliveries[deal.match.key] = environment, deal
    return deliveries


def scheduled(job: EvalJob, state: ExperimentState) -> dict[str, list[Match]]:
    recorded = job.recorded().bind(state.lines, experiment=state.experiment)
    groups: dict[str, list[Match]] = {}
    for call in assemble([recorded]).schedule():
        groups.setdefault(call.tags[0], []).append(call.match)
    return groups


def frozen_panel(stage: str, groups: dict[str, list[Match]]) -> None:
    deal_seeds = tuple(deal.seed for deal in study.stage_deals(stage, study.TLA_DEALS))
    expected = {
        study.comparison_tag(stage, first, second, seed): sorted(deal_seeds)
        for first, second in study.COMPARISONS[stage]
        for seed in study.SEEDS
    }
    actual = {
        tag: sorted(study.Deal.model_validate(match.config).seed for match in group)
        for tag, group in groups.items()
    }
    if actual != expected:
        raise ValueError(f"{stage} is not the complete frozen schedule for both seeds")


def score_stage(
    job: EvalJob,
    state: ExperimentState,
    track: Path,
    checkpoint_dir: Path,
    files: str,
    *,
    workers: int,
    probe: bool,
) -> int:
    tournament = job.tournament
    assert isinstance(tournament, Benchmark)
    stage = job.name.removeprefix(study.STUDY + "-")
    groups = scheduled(job, state)
    frozen_panel(stage, groups)
    if probe:
        matches = [
            match
            for match in groups[PROBE_TAG]
            if study.Deal.model_validate(match.config).seed == PROBE_DEAL
        ]
        (match,) = matches
        print(f"Recovery probe {match.key}", flush=True)
    else:
        matches = list(
            {match.key: match for group in groups.values() for match in group}.values()
        )
    sources = environments(tournament.environment, stage, files)
    legacy, amended = sources
    storage = storage_from_uri(track)
    with statsdb(EXPERIMENT, storage) as db:
        deliveries = endpoint_deliveries(matches, db, sources)
    pending = [match for match in matches if deliveries[match.key][1].score is None]
    if pending:
        # Use an explicit run for the selected subset. Previously delivered 300 s
        # results, including invalid deals, stay sealed and are never replayed.
        with statsdb(EXPERIMENT, storage) as db:
            failed = {
                key
                for (key,) in db.execute(
                    """
                    select distinct m.match from matches m join runs r using (run)
                    where r.environment = ? and m.state = 'failed'
                      and m.match in (select unnest(?::varchar[]))
                    """,
                    [amended.identity, [match.key for match in pending]],
                ).fetchall()
            }
        new = [
            match
            for match in pending
            if match.key not in failed and deliveries[match.key][1].run is None
        ]
        if new:
            here = fetch_checkpoints(new, state, (), checkpoint_dir)
            new = [
                match.model_copy(
                    update={
                        "players": tuple(
                            relocate_player(p, here) for p in match.players
                        )
                    }
                )
                for match in new
            ]
            run = f"{job.name}-300s-{digest([amended.identity, sorted(m.key for m in new)])[:12]}"
            amended_tournament = tournament.model_copy(update={"environment": amended})
            print(f"{run}: scoring {len(new)} deals", flush=True)
            with evaluating(
                amended_tournament,
                experiment=EXPERIMENT,
                matches=new,
                directory=track,
                run=run,
                resume=True,
                lines=state.lines,
            ) as active:
                # The importable callbacks also work in Etude worker children.
                from score_endpoint import play_fdn, play_tla

                active.play_batch(
                    play_fdn if stage == "fdn" else play_tla, workers=workers
                )
    with statsdb(EXPERIMENT, storage) as db:
        final = endpoint_deliveries(matches, db, sources)
    missing = sum(deal.score is None for _, deal in final.values())
    print(
        f"{stage}: {len(matches) - missing}/{len(matches)} unique four-leg deals scored "
        f"({legacy.identity} / {amended.identity}); {missing} unscored",
        flush=True,
    )
    return missing


def main() -> None:
    from read_comparison import read_training

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", required=True, type=Path)
    parser.add_argument("--training-source", default="r2://manabot/jobs")
    parser.add_argument("--stage", choices=STAGES, action="append")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--probe-timeout", action="store_true")
    args = parser.parse_args()
    if managym.world_identity()["card_digest"] != WRITER_CARDS:
        raise SystemExit("Use the engine and catalog from training writer 4a110290c2.")
    track = args.track.resolve()
    checkpoint_dir = track.parent / "scoring-inputs"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    state = read_training(args.training_source)
    jobs = {
        job.name.removeprefix(study.STUDY + "-"): job
        for job in study.eval_jobs(state, scoring_files=LEGACY_FILES)
    }
    files = scorer_files()
    print(f"Amended scoring fingerprint {files}", flush=True)
    missing = 0
    for stage in ("equal-time",) if args.probe_timeout else args.stage or STAGES:
        missing += score_stage(
            jobs[stage],
            state,
            track,
            checkpoint_dir,
            files,
            workers=1 if args.probe_timeout else args.workers,
            probe=args.probe_timeout,
        )
    if missing:
        raise SystemExit(
            f"{missing} unique stage deals have no score. See read_comparison.py."
        )


if __name__ == "__main__":
    main()
