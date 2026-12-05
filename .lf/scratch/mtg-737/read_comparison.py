"""Read the frozen Scene grid from Etude training and local scoring deliveries."""

import argparse
from collections import Counter
from collections.abc import Sequence
from functools import cache
import hashlib
import json
from math import isfinite
from pathlib import Path
from statistics import median
from typing import TypedDict

from etude.eval.query import statsdb
from etude.experiment import state_of
from etude.jobs import ExperimentState, TrainingRunSummary
from etude.run import RunListing
from etude.storage import storage_from_uri
from etude.train.read import read_all
import numpy as np
from numpy.typing import NDArray
from score_endpoint import (
    EXPERIMENT,
    LEGACY_FILES,
    WRITER_CARDS,
    endpoint_deliveries,
    environments,
    frozen_panel,
    scheduled,
    scorer_files,
)

from experiments import tla_scene_encoder_2x2 as study
from experiments.tla_scene_throughput import read_deal_games
from manabot.eval.results import RateInterval, bootstrap_mean_interval
from manabot.eval.tla_trophy_deals import Deal
from manabot.infra.artifacts import fetch_etude_checkpoint, verify_file
from manabot.policy.checkpoint import read_metadata
from manabot.scene.checkpoint import SceneVocabulary
from manabot.scene.input import program_vocabulary
import managym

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
STAGE_TITLES = {
    "early": "TLA at update 200",
    "equal-time": "TLA at equal training time",
    "equal-update": "TLA at update 300",
    "fdn": "FDN zero-shot at update 300",
    "own-u50": "TLA at update 300 vs own update 50",
}


type Cell = tuple[str, str, str, int]
type DealScores = dict[int, float]
type Interval = dict[str, float]


class PanelSummary(TypedDict):
    by_seed: dict[int, Interval | None]
    pooled: Interval | None


class HistoricalComparison(TypedDict):
    equal_time_98_33: Interval | None
    fdn_delta: Interval | None


class ScoreDelivery(TypedDict):
    environment: str
    run: str


def read_training(source: str) -> ExperimentState:
    storage = storage_from_uri(source)
    listing = RunListing.read(storage, experiments=(EXPERIMENT,))
    declarations = [
        run for run in listing.declarations if run.file.job_name in study.COHORT_JOBS
    ]
    runs = read_all(listing, EXPERIMENT, declarations=declarations, metrics=METRICS)
    return state_of(runs, EXPERIMENT, retained=())


def training_evidence(run: TrainingRunSummary) -> dict[str, object]:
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
    return {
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


def common_deals(cells: Sequence[DealScores]) -> list[int]:
    deals = cells[0].keys()
    if any(cell.keys() != deals for cell in cells[1:]):
        raise ValueError("paired scores must cover the same deal seeds")
    return sorted(deals)


def pooled(seeds: Sequence[DealScores], *, tail: float | None = None) -> RateInterval:
    deals = common_deals(seeds)
    blocks = np.asarray([[cell[deal] for deal in deals] for cell in seeds]).mean(axis=0)
    indices = resamples(len(blocks))
    if tail is None:
        return bootstrap_mean_interval(blocks, indices)
    lower, upper = np.quantile(blocks[indices].mean(axis=1), [tail, 1 - tail])
    return RateInterval(
        mean=float(blocks.mean()), lower=float(lower), upper=float(upper)
    )


def evidence_scores(
    state: ExperimentState,
    track: Path,
    *,
    files: str | None = None,
    legacy_files: str | None = None,
) -> tuple[dict[Cell, DealScores], dict[str, object], dict[str, ScoreDelivery]]:
    scores: dict[Cell, DealScores] = {}
    issues: dict[str, object] = {}
    provenance: dict[str, ScoreDelivery] = {}
    storage = storage_from_uri(track)
    with statsdb(EXPERIMENT, storage) as db:
        jobs = (
            study.eval_jobs(state)
            if legacy_files is None
            else study.eval_jobs(state, scoring_files=legacy_files)
        )
        for job in jobs:
            tournament = job.tournament
            stage = tournament.name.removeprefix(study.STUDY + "-")
            by_tag = scheduled(job, state)
            if legacy_files is not None:
                frozen_panel(stage, by_tag)
            matches = {match.key: match for group in by_tag.values() for match in group}
            sources = environments(tournament.environment, stage, files)
            deliveries = endpoint_deliveries(list(matches.values()), db, sources)
            invalid = read_deal_games(
                db,
                storage,
                [deal for _, deal in deliveries.values() if deal.score is None],
            )
            bad_legs: dict[str, dict[int, list[bool]]] = {}
            leg_failures: dict[str, dict[int, str]] = {}
            if invalid and any(
                row == ("plays",) for row in db.execute("show tables").fetchall()
            ):
                invalid_runs = [deliveries[key][1].run for key in invalid]
                rows = db.execute(
                    """
                    select p.match, p.game, p.valid, p.score, to_json(p)->>'failure'
                    from plays p join (
                        select unnest(?::varchar[]) as run, unnest(?::varchar[]) as match
                    ) held using (run, match)
                    where p.seat = 0 and p.game between 0 and 3
                    """,
                    [invalid_runs, list(invalid)],
                ).fetchall()
                for key, leg, valid, score, failure in rows:
                    bad_legs.setdefault(key, {}).setdefault(leg, []).append(
                        bool(valid) and score in (0.0, 0.5, 1.0)
                    )
                    if failure:
                        leg_failures.setdefault(key, {})[leg] = failure
            failures = dict(
                db.execute(
                    """
                select m.match, m.error from matches m join runs r using (run)
                where r.environment = ? and m.state = 'failed'
                  and m.match in (select unnest(?::varchar[]))
                qualify row_number() over (partition by m.match order by m.wall_ms desc, m.run desc) = 1
                    """,
                    [sources[-1].identity, list(matches)],
                ).fetchall()
            )
            for first, second in study.COMPARISONS[stage]:
                for seed in study.SEEDS:
                    tag = study.comparison_tag(stage, first, second, seed)
                    if tag not in by_tag:
                        continue
                    cell_scores = {}
                    for match in by_tag[tag]:
                        environment, deal = deliveries[match.key]
                        seed_id = Deal.model_validate(match.config).seed
                        entry = f"{tag}-deal-{seed_id}"
                        # The scorer's valid play rows already require a passed Command replay.
                        if deal.score is not None:
                            assert deal.run is not None
                            cell_scores[seed_id] = deal.score
                            provenance[entry] = {
                                "environment": environment.identity,
                                "run": deal.run,
                            }
                            continue
                        receipt = invalid.get(match.key)
                        legs = bad_legs.get(match.key, {})
                        issues[entry] = {
                            "match": match.key,
                            "environment": environment.identity,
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
                            "leg_failures": leg_failures.get(match.key, {}),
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
    return scores, issues, provenance


def summarize_seeds(cells: dict[int, DealScores]) -> PanelSummary:
    return {
        "by_seed": {
            seed: pooled([cells[seed]]).model_dump() if seed in cells else None
            for seed in study.SEEDS
        },
        "pooled": pooled(list(cells.values())).model_dump()
        if len(cells) == len(study.SEEDS)
        else None,
    }


def native_contrast(
    scores: dict[Cell, DealScores], stage: str, weights: dict[str, int]
) -> PanelSummary:
    contrasts = {}
    for seed in study.SEEDS:
        cells = [scores.get((stage, arm, study.NATIVE, seed)) for arm in weights]
        blocks = [cell for cell in cells if cell is not None]
        if len(blocks) == len(weights):
            contrasts[seed] = {
                deal: sum(
                    weight * cell[deal]
                    for weight, cell in zip(weights.values(), blocks, strict=True)
                )
                for deal in common_deals(blocks)
            }
    return summarize_seeds(contrasts)


def summaries(scores: dict[Cell, DealScores]) -> dict[str, PanelSummary]:
    result = {}
    for stage, pairs in study.COMPARISONS.items():
        for first, second in pairs:
            result[f"{stage}-{first}-vs-{second}"] = summarize_seeds(
                {
                    seed: cell
                    for seed in study.SEEDS
                    if (cell := scores.get((stage, first, second, seed))) is not None
                }
            )
    base_gru, frames_gru, base_tf, frames_tf = study.ARM_NAMES
    for base, frames in ((base_gru, frames_gru), (base_tf, frames_tf)):
        result[f"early-{frames}-delta"] = native_contrast(
            scores, "early", {frames: 1, base: -1}
        )
    for gru, tf in ((base_gru, base_tf), (frames_gru, frames_tf)):
        result[f"equal-time-{tf}-delta"] = native_contrast(
            scores, "equal-time", {tf: 1, gru: -1}
        )
        result[f"fdn-{tf}-delta"] = native_contrast(scores, "fdn", {tf: 1, gru: -1})
    result["frames-interaction"] = native_contrast(
        scores, "equal-update", {base_gru: 1, frames_gru: -1, base_tf: -1, frames_tf: 1}
    )
    return result


def historical_comparisons(
    scores: dict[Cell, DealScores],
) -> dict[str, HistoricalComparison]:
    """Report the preregistration's measurements without applying a switch rule."""
    incumbent, *challengers = study.ARM_NAMES
    comparisons: dict[str, HistoricalComparison] = {}
    tail = 0.05 / (2 * len(challengers))
    for arm in challengers:
        blocks = [
            cell
            for seed in study.SEEDS
            if (cell := scores.get(("equal-time", arm, incumbent, seed))) is not None
        ]
        comparisons[arm] = {
            "equal_time_98_33": pooled(blocks, tail=tail).model_dump()
            if len(blocks) == len(study.SEEDS)
            else None,
            "fdn_delta": native_contrast(scores, "fdn", {arm: 1, incumbent: -1})[
                "pooled"
            ],
        }
    return comparisons


def format_interval(interval: Interval | None, *, delta: bool = False) -> str:
    if interval is None:
        return "Unavailable"
    mean, lower, upper = (100 * interval[key] for key in ("mean", "lower", "upper"))
    sign = "+" if delta else ""
    return f"{mean:{sign}.2f} [{lower:.2f}, {upper:.2f}]".replace("-", "−")


def score_tables(
    panels: dict[str, PanelSummary],
    historical: dict[str, HistoricalComparison],
    issues: dict[str, object],
    provenance: dict[str, ScoreDelivery],
) -> str:
    rows = [
        "| Panel | Scored / scheduled entries | Supplying environment (entry count) |",
        "| --- | ---: | --- |",
    ]
    scored = Counter(entry.rsplit("-deal-", 1)[0] for entry in provenance)
    excluded = Counter(entry.rsplit("-deal-", 1)[0] for entry in issues)
    for stage, title in STAGE_TITLES.items():
        sources = Counter(
            source["environment"]
            for entry, source in provenance.items()
            if entry.startswith(f"{stage}-")
        )
        complete = sources.total()
        scheduled = complete + sum(
            count for tag, count in excluded.items() if tag.startswith(f"{stage}-")
        )
        source_text = "<br>".join(
            f"`{environment}` ({count:,})"
            for environment, count in sorted(sources.items())
        )
        rows.append(f"| {title} | {complete:,}/{scheduled:,} | {source_text or '—'} |")

    contrasts = {
        "equal-time": {
            "equal-time-tf-base-delta": "Transformer − GRU vs native-v4, frames off",
            "equal-time-tf-frames-delta": "Transformer − GRU vs native-v4, frames on",
        },
        "equal-update": {"frames-interaction": "Frames × Transformer vs native-v4"},
        "fdn": {
            "fdn-tf-base-delta": "Transformer − GRU vs native-v4, frames off",
            "fdn-tf-frames-delta": "Transformer − GRU vs native-v4, frames on",
        },
    }
    for stage, title in STAGE_TITLES.items():
        if stage == "early":
            continue
        rows += [
            "",
            f"### {title}",
            "",
            "| Comparison | Seed 73701 | Seed 73702 | Pooled |",
            "| --- | ---: | ---: | ---: |",
        ]
        for first, second in study.COMPARISONS[stage]:
            panel = panels[f"{stage}-{first}-vs-{second}"]
            label = f"`{first}` vs `{second}`" if stage != "own-u50" else f"`{first}`"
            cells = [label]
            for seed in study.SEEDS:
                tag = study.comparison_tag(stage, first, second, seed)
                shown = format_interval(panel["by_seed"][seed])
                if excluded[tag]:
                    shown += f" ({scored[tag]}/{scored[tag] + excluded[tag]})"
                cells.append(shown)
            cells.append(format_interval(panel["pooled"]))
            rows.append("| " + " | ".join(cells) + " |")
        for key, label in contrasts.get(stage, {}).items():
            panel = panels[key]
            values = [*panel["by_seed"].values(), panel["pooled"]]
            cells = [
                f"{label} (pp)",
                *(format_interval(value, delta=True) for value in values),
            ]
            rows.append("| " + " | ".join(cells) + " |")

    rows += [
        "",
        "### Historical comparison against GRU with frames off",
        "",
        "| Arm | Pooled TLA equal-time duel (98.33% interval) | FDN delta vs native-v4 (pp) |",
        "| --- | ---: | ---: |",
    ]
    for arm, comparison in historical.items():
        duel = format_interval(comparison["equal_time_98_33"])
        delta = format_interval(comparison["fdn_delta"], delta=True)
        rows.append(f"| `{arm}` | {duel} | {delta} |")
    return "\n".join(rows) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-source", default="r2://manabot/jobs")
    parser.add_argument("--track", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--tables", type=Path, help="Write the complete-deal Markdown tables."
    )
    args = parser.parse_args()
    if managym.world_identity()["card_digest"] != WRITER_CARDS:
        raise SystemExit("Use the engine and catalog from training writer 4a110290c2.")
    args.track.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    state = read_training(args.training_source)
    training = {run.name: training_evidence(run) for run in state.runs}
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
    files = scorer_files()
    scores, issues, provenance = evidence_scores(
        state, args.track, files=files, legacy_files=LEGACY_FILES
    )
    panels = summaries(scores)
    historical = historical_comparisons(scores)
    args.output.write_text(
        json.dumps(
            {
                "training": training,
                "equal_time_checkpoints": timed,
                "fdn_rebound_words": rebound,
                "panels": panels,
                "scorer_files": files,
                "score_deliveries": provenance,
                "unscored_deals": issues,
                "historical_comparisons": historical,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    if args.tables is not None:
        args.tables.write_text(score_tables(panels, historical, issues, provenance))


if __name__ == "__main__":
    main()
