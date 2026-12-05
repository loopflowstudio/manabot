"""Read the frozen Scene grid from Etude training and local scoring deliveries."""

import argparse
from collections import Counter
from collections.abc import Sequence
from functools import cache
import hashlib
import json
from math import isfinite
from pathlib import Path
from statistics import fmean, median
from typing import TypedDict

from etude.eval.query import statsdb
from etude.eval.records import Match, assemble
from etude.experiment import state_of
from etude.jobs import ExperimentState, TrainingRunSummary
from etude.run import RunListing
from etude.storage import storage_from_uri
from etude.train.read import read_all
import numpy as np
from numpy.typing import NDArray

from experiments import tla_scene_encoder_2x2 as study
from experiments.tla_scene_throughput import read_deal_games
from manabot.eval.results import RateInterval, bootstrap_mean_interval
from manabot.eval.tla_control import read_endpoint_deals
from manabot.eval.tla_trophy_deals import Deal
from manabot.infra.artifacts import fetch_etude_checkpoint, verify_file
from manabot.policy.checkpoint import read_metadata
from manabot.scene.checkpoint import SceneVocabulary
from manabot.scene.input import program_vocabulary

EXPERIMENT = "tla_scene_encoder_2x2"
REJECTED = "numerical/rejected_steps"
NONFINITE = "numerical/nonfinite_count"
LOG_RATIO = "numerical/behavior_log_ratio_selected_abs_max"
GUARDS = (REJECTED, NONFINITE, LOG_RATIO)
PERF = (
    "time/collection",
    "time/learning",
    "time/collection/environment_step_and_encoding",
    "time/collection/observation_preparation",
    "time/collection/policy_inference_and_action_selection",
)
ROWS = "coordinates/learner_transitions"
METRICS = frozenset(
    (*GUARDS, *PERF, ROWS, "coordinates/rss_bytes", "coordinates/vram_peak_bytes")
)


class Health(TypedDict):
    passed: bool
    warm_ms_per_row: float | None


def read_training(source: str) -> ExperimentState:
    storage = storage_from_uri(source)
    listing = RunListing.read(storage, experiments=(EXPERIMENT,))
    declarations = [
        run for run in listing.declarations if run.file.job_name in study.COHORT_JOBS
    ]
    runs = read_all(listing, EXPERIMENT, declarations=declarations, metrics=METRICS)
    return state_of(runs, EXPERIMENT, retained=())


def training_evidence(run: TrainingRunSummary) -> tuple[Health, dict[str, object]]:
    assert run.stored is not None
    with run.stored._reading_blocks():
        metrics = {
            key: {int(x): float(y) for x, y in zip(series.x, series.y, strict=True)}
            for key in sorted(METRICS)
            if (series := run.stored.points(key, clock="updates")) is not None
        }
    updates = range(1, study.ENDPOINT + 1)
    bad_guards = {
        key: [
            update
            for update in updates
            if not isfinite(metrics.get(key, {}).get(update, float("nan")))
        ]
        for key in GUARDS
    }
    maxima = {
        key: max((value for value in values.values() if isfinite(value)), default=None)
        for key, values in metrics.items()
    }
    rows = metrics.get(ROWS, {})
    collection, learning = (metrics.get(key, {}) for key in PERF[:2])
    warm = [
        update
        for update in sorted(collection.keys() & learning.keys() & rows.keys())
        if update >= 3 and update - 1 in rows and rows[update] > rows[update - 1]
    ]
    seconds = [collection[update] + learning[update] for update in warm]
    costs = [
        1000 * value / (rows[update] - rows[update - 1])
        for update, value in zip(warm, seconds, strict=True)
    ]
    attempts: Counter[str] = Counter()
    ledgers = {}
    if run.ended:
        for member in run.out.matching("game-attempts/*.jsonl"):
            base, key = member.uri.rsplit("/", 1)
            body = storage_from_uri(base).get_range(key, 0, member.size_bytes)
            if (len(body), hashlib.sha256(body).hexdigest()) != (
                member.size_bytes,
                member.sha256,
            ):
                raise ValueError(f"{run.name} ledger changed: {member.path}")
            attempts.update(
                json.loads(line)["attempt"]["outcome"] for line in body.splitlines()
            )
            ledgers[member.path] = member.sha256
    settled = attempts.total() - attempts["deadline"] - attempts["abandoned"]
    unreadable = attempts["unreadable"] / settled if settled else None
    ratio = maxima.get(LOG_RATIO)
    health: Health = {
        "passed": (
            run.state == "finished"
            and not any(bad_guards.values())
            and maxima.get(REJECTED) == 0
            and maxima.get(NONFINITE) == 0
            and ratio is not None
            and ratio < 0.2
            and unreadable is not None
            and unreadable < 0.01
        ),
        "warm_ms_per_row": median(costs) if costs else None,
    }
    return health, {
        **health,
        "state": run.state,
        "update": run.stored.reached.get("updates"),
        "guard_maxima": {key: maxima.get(key) for key in GUARDS},
        "guard_missing_or_nonfinite_updates": bad_guards,
        "peak_bytes": {
            key: maxima.get(key) for key in METRICS if key.endswith("_bytes")
        },
        "warm_s_per_update": median(seconds) if seconds else None,
        "warm_phase_seconds": {
            key: median(points)
            for key in PERF
            if (
                points := [
                    metrics.get(key, {})[u] for u in warm if u in metrics.get(key, {})
                ]
            )
        },
        "game_attempts": attempts,
        "unreadable_rate": unreadable,
        "ledgers": ledgers,
        "checkpoints": [
            {"at": record.at, "sha256": record.artifact.sha256}
            for record in run.checkpoints
        ],
    }


@cache
def resamples(deals: int) -> NDArray[np.int64]:
    return np.random.default_rng(73792001).integers(deals, size=(2000, deals))


def pooled(
    seeds: Sequence[Sequence[float]], *, promotion: bool = False
) -> RateInterval:
    blocks = np.asarray(seeds, dtype=np.float64).mean(axis=0)
    indices = resamples(len(blocks))
    if not promotion:
        return bootstrap_mean_interval(blocks, indices)
    tail = 0.05 / (2 * (len(study.ARM_NAMES) - 1))
    lower, upper = np.quantile(blocks[indices].mean(axis=1), [tail, 1 - tail])
    return RateInterval(
        mean=float(blocks.mean()), lower=float(lower), upper=float(upper)
    )


type Cell = tuple[str, str, str, int]


def evidence_scores(
    state: ExperimentState,
    track: Path,
) -> tuple[dict[Cell, list[float]], dict[str, object]]:
    scores: dict[Cell, list[float]] = {}
    issues: dict[str, object] = {}
    storage = storage_from_uri(track)
    with statsdb(EXPERIMENT, storage) as db:
        for job in study.eval_jobs(state):
            tournament = job.tournament
            stage = tournament.name.removeprefix(study.STUDY + "-")
            recorded = job.recorded().bind(state.lines, experiment=state.experiment)
            schedule = assemble([recorded]).schedule()
            by_tag: dict[str, list[Match]] = {}
            for call in schedule:
                by_tag.setdefault(call.tags[0], []).append(call.match)
            matches = {match.key: match for group in by_tag.values() for match in group}
            deliveries = {
                deal.match.key: deal
                for deal in read_endpoint_deals(
                    list(matches.values()), db=db, environment=tournament.environment
                )
            }
            invalid = read_deal_games(
                db,
                storage,
                [deal for deal in deliveries.values() if deal.score is None],
            )
            bad_legs = {}
            if invalid and any(
                row == ("plays",) for row in db.execute("show tables").fetchall()
            ):
                invalid_runs = [deliveries[key].run for key in invalid]
                rows = db.execute(
                    """
                    select p.match, p.game, p.valid, p.score
                    from plays p join (
                        select unnest(?::varchar[]) as run, unnest(?::varchar[]) as match
                    ) held using (run, match)
                    where p.seat = 0 and p.game between 0 and 3
                    """,
                    [invalid_runs, list(invalid)],
                ).fetchall()
                for key, leg, valid, score in rows:
                    bad_legs.setdefault(key, {}).setdefault(leg, []).append(
                        bool(valid) and score in (0.0, 0.5, 1.0)
                    )
            failures = dict(
                db.execute(
                    """
                select m.match, m.error from matches m join runs r using (run)
                where r.environment = ? and m.state = 'failed'
                  and m.match in (select unnest(?::varchar[]))
                qualify row_number() over (partition by m.match order by m.wall_ms desc, m.run desc) = 1
                """,
                    [tournament.environment.identity, list(matches)],
                ).fetchall()
            )
            for first, second in study.COMPARISONS[stage]:
                for seed in study.SEEDS:
                    tag = study.comparison_tag(stage, first, second, seed)
                    if tag not in by_tag:
                        continue
                    cell_scores = []
                    for match in by_tag[tag]:
                        deal = deliveries[match.key]
                        if deal.score is not None:
                            cell_scores.append(deal.score)
                            continue
                        seed_id = Deal.model_validate(match.config).seed
                        receipt = invalid.get(match.key)
                        legs = bad_legs.get(match.key, {})
                        issues[f"{tag}-deal-{seed_id}"] = {
                            "match": match.key,
                            "run": deal.run,
                            "status": (
                                "invalid"
                                if deal.run
                                else "failed"
                                if match.key in failures
                                else "missing"
                            ),
                            "error": failures.get(match.key),
                            "missing_legs": sorted(set(range(4)) - legs.keys()),
                            "invalid_legs": sorted(
                                leg for leg, valid in legs.items() if valid != [True]
                            ),
                            "missing_replay_legs": sorted(
                                set(range(4)) - receipt.receipts.keys()
                            )
                            if receipt
                            else [],
                            "failed_replay_legs": sorted(
                                leg
                                for leg, game in receipt.receipts.items()
                                if not game.replayed
                            )
                            if receipt
                            else [],
                        }
                    if len(cell_scores) == len(by_tag[tag]):
                        scores[stage, first, second, seed] = cell_scores
    return scores, issues


def summaries(scores: dict[Cell, list[float]]) -> dict[str, object]:
    result = {}
    for stage, pairs in study.COMPARISONS.items():
        for first, second in pairs:
            cells = [scores.get((stage, first, second, seed)) for seed in study.SEEDS]
            blocks = [cell for cell in cells if cell is not None]
            result[f"{stage}-{first}-vs-{second}"] = {
                "by_seed": {
                    seed: pooled([cell]).model_dump() if cell else None
                    for seed, cell in zip(study.SEEDS, cells, strict=True)
                },
                "pooled": pooled(blocks).model_dump()
                if len(blocks) == len(study.SEEDS)
                else None,
            }
    interaction = {}
    for seed in study.SEEDS:
        cells = [
            scores.get(("equal-update", arm, study.NATIVE, seed))
            for arm in study.ARM_NAMES
        ]
        if all(cell is not None for cell in cells):
            base_gru, frames_gru, base_tf, frames_tf = [
                cell for cell in cells if cell is not None
            ]
            interaction[seed] = [
                d - c - b + a
                for a, b, c, d in zip(
                    base_gru, frames_gru, base_tf, frames_tf, strict=True
                )
            ]
    result["frames-interaction"] = {
        "by_seed": {
            seed: pooled([cell]).model_dump() for seed, cell in interaction.items()
        },
        "pooled": pooled(list(interaction.values())).model_dump()
        if len(interaction) == len(study.SEEDS)
        else None,
    }
    return result


def promotion(
    scores: dict[Cell, list[float]], health: dict[tuple[str, int], Health]
) -> dict[str, object] | None:
    incumbent, *challengers = study.ARM_NAMES
    cells = [
        ("fdn", arm, study.NATIVE, seed)
        for arm in study.ARM_NAMES
        for seed in study.SEEDS
    ] + [
        ("equal-time", arm, incumbent, seed)
        for arm in challengers
        for seed in study.SEEDS
    ]
    if any(cell not in scores for cell in cells) or any(
        (arm, seed) not in health for arm in study.ARM_NAMES for seed in study.SEEDS
    ):
        return None
    fdn = {
        arm: fmean(
            fmean(scores["fdn", arm, study.NATIVE, seed]) for seed in study.SEEDS
        )
        for arm in study.ARM_NAMES
    }
    eligible: dict[str, tuple[RateInterval, float]] = {}
    decisions = {}
    for arm in challengers:
        blocks = [scores["equal-time", arm, incumbent, seed] for seed in study.SEEDS]
        means = [fmean(block) for block in blocks]
        interval = pooled(blocks, promotion=True)
        measured = [health[arm, seed] for seed in study.SEEDS]
        delta = fdn[arm] - fdn[incumbent]
        costs = [
            cost for entry in measured if (cost := entry["warm_ms_per_row"]) is not None
        ]
        qualifies = (
            min(means) > 0.5
            and interval.lower > 0.5
            and delta >= -0.03
            and all(entry["passed"] for entry in measured)
        )
        if qualifies:
            if len(costs) != len(study.SEEDS):
                return None
            eligible[arm] = interval, fmean(costs)
        decisions[arm] = {
            "qualified": qualifies,
            "fdn_delta": delta,
            "interval": interval.model_dump(),
            "by_seed": dict(zip(study.SEEDS, means, strict=True)),
        }
    chosen = incumbent
    if eligible:
        best, _ = max(eligible.values(), key=lambda entry: entry[0].mean)
        overlap = [
            arm
            for arm, (interval, _) in eligible.items()
            if interval.upper >= best.lower
        ]
        chosen = min(
            overlap, key=lambda arm: (eligible[arm][1], -eligible[arm][0].mean, arm)
        )
    return {"chosen": chosen, "challengers": decisions}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-source", default="r2://manabot/jobs")
    parser.add_argument("--track", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.track.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    state = read_training(args.training_source)
    health = {}
    training = {}
    for run in state.runs:
        assert run.seed is not None
        guard, training[run.name] = training_evidence(run)
        if run.ended:
            health[study.COHORT_JOBS[run.launch], run.seed] = guard
    timed = {}
    rebound = {}
    for seed in study.SEEDS:
        lines = study.seed_checkpoints(state, seed)
        endpoints = study.at_update(lines, study.ENDPOINT)
        if candidates := study.equal_time(lines, endpoints):
            budget = min(record.at["training_seconds"] for record in endpoints.values())
            timed[seed] = {
                arm: {
                    **record.at,
                    "unused_seconds": budget - record.at["training_seconds"],
                }
                for arm, record in candidates.items()
            }
        for arm, record in endpoints.items():
            path = (
                args.output.parent
                / "checkpoints"
                / f"{record.artifact.sha256}.safetensors"
            )
            path.parent.mkdir(exist_ok=True)
            if path.is_file():
                verify_file(path, record.artifact.sha256, record.artifact.size_bytes)
            else:
                path = fetch_etude_checkpoint(record.artifact, path)
            saved = SceneVocabulary.model_validate(
                read_metadata(path)["writer_catalog"]
            )
            current = program_vocabulary().catalog.words
            rebound[f"{arm}@{seed}"] = len(current.keys() - set(saved.words))
    scores, issues = evidence_scores(state, args.track)
    args.output.write_text(
        json.dumps(
            {
                "training": training,
                "equal_time_checkpoints": timed,
                "fdn_rebound_words": rebound,
                "panels": summaries(scores),
                "unscored_deals": issues,
                "promotion": promotion(scores, health),
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
