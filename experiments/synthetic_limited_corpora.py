"""Synthesize and validate frozen 40-card Limited corpora for zero-17Lands sets.

Builds deterministic train/held-out `PoolCorpus` files for FIN, MSH, SPM, TMT,
and HOB (4,000 pools each: 3,600 train / 400 held-out), calibrates the
synthesizer against the frozen 17Lands TLA trophy corpus, verifies deck quality
and local sequential CPU `native-v4` heuristic games ($0 GPU spend), and
publishes the frozen corpora to R2 + `experiments/data.manifest.json`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from etude.report import Report, markdown_file

from manabot.data import fetch_data, load_manifest, publish_data
from manabot.infra.files import atomic_json
from manabot.pools import PoolCorpus
from manabot.recipes.limited_pools import (
    CORPORA,
    DEAL_SEEDS,
    SYNTHETIC_POPULATIONS,
    SyntheticPopulation,
)
from manabot.recipes.limited_synthesis import (
    DeckQualityReport,
    GameSmokeSummary,
    SynthesisConfig,
    evaluate_corpus_quality,
    run_heuristic_smoke,
    synthesize_corpus,
)
from manabot.recipes.tla_trophy_pools import POOLS as TLA_POOLS, ROOT

TARGET_SETS: tuple[SyntheticPopulation, ...] = SYNTHETIC_POPULATIONS
COUNT = 4000
HELD_OUT_COUNT = 400
SYNTHESIS_SEEDS: dict[str, int] = {
    "FIN": 79100,
    "MSH": 79200,
    "SPM": 79300,
    "TMT": 79400,
    "HOB": 79500,
    "TLA": 79000,
}
SMOKE_DEALS = 32
REPLAY_SAMPLE = 8
DEFAULT_VALIDATION_OUT = ROOT / "out" / "synthetic_limited_corpora" / "validation.json"


def synthesis_config(
    set_code: str, *, count: int = COUNT, held_out_count: int = HELD_OUT_COUNT
) -> SynthesisConfig:
    code = set_code.upper()
    return SynthesisConfig(
        set_code=code.lower(),
        seed=SYNTHESIS_SEEDS[code],
        count=count,
        held_out_count=held_out_count,
    )


def generate_corpora(
    sets: tuple[SyntheticPopulation, ...] = TARGET_SETS,
    *,
    count: int = COUNT,
    held_out_count: int = HELD_OUT_COUNT,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Generate deterministic frozen `PoolCorpus` files for the target sets."""
    written: dict[str, Path] = {}
    for pop in sets:
        out_path = ROOT / CORPORA[pop]
        if out_path.exists() and not overwrite:
            existing = PoolCorpus.read(out_path)
            print(
                f"{pop}: already exists at {CORPORA[pop]} "
                f"({len(existing.pools)} pools, digest={existing.digest[:12]})"
            )
            written[pop] = out_path
            continue
        cfg = synthesis_config(pop, count=count, held_out_count=held_out_count)
        corpus = synthesize_corpus(cfg)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(out_path, corpus.model_dump(mode="json"))
        print(
            f"{pop}: wrote {len(corpus.pools)} pools "
            f"({corpus.provenance.held_out_count} held-out) to {CORPORA[pop]} "
            f"digest={corpus.digest[:12]}"
        )
        written[pop] = out_path
    return written


def _load_real_tla_corpus() -> PoolCorpus:
    tla_path = ROOT / TLA_POOLS
    if not tla_path.exists():
        fetch_data([TLA_POOLS])
    return PoolCorpus.read(tla_path)


def _check_quality_gates(
    quality: DeckQualityReport, smoke: GameSmokeSummary
) -> list[str]:
    failures: list[str] = []
    if quality.legality_issues != 0:
        failures.append(
            f"{quality.set_code}: {quality.legality_issues} legality issues"
        )
    if quality.unsupported_pools != 0:
        failures.append(
            f"{quality.set_code}: {quality.unsupported_pools} unsupported pools"
        )
    if quality.exact_40_rate < 1.0:
        failures.append(
            f"{quality.set_code}: exact_40_rate={quality.exact_40_rate:.4f}"
        )
    if quality.in_16_18_land_rate < 1.0:
        failures.append(
            f"{quality.set_code}: in_16_18_land_rate={quality.in_16_18_land_rate:.4f}"
        )
    if quality.uncastable_spell_decks != 0:
        failures.append(
            f"{quality.set_code}: {quality.uncastable_spell_decks} uncastable decks"
        )
    if quality.min_guild_train < 1 or quality.min_guild_held_out < 1:
        failures.append(
            f"{quality.set_code}: missing guild coverage "
            f"(min train={quality.min_guild_train}, held_out={quality.min_guild_held_out})"
        )
    if quality.main_coverage_rate < 0.95:
        failures.append(
            f"{quality.set_code}: low main coverage {quality.main_coverage_rate:.3f}"
        )
    if smoke.engine_errors != 0:
        failures.append(f"{smoke.set_code}: {smoke.engine_errors} engine errors")
    if smoke.truncations != 0:
        failures.append(f"{smoke.set_code}: {smoke.truncations} truncations")
    if smoke.completed != smoke.games:
        failures.append(
            f"{smoke.set_code}: completed {smoke.completed}/{smoke.games} games"
        )
    if smoke.replay_passed != smoke.replay_checked:
        failures.append(
            f"{smoke.set_code}: replay passed {smoke.replay_passed}/{smoke.replay_checked}"
        )
    return failures


def validate_corpora(
    sets: tuple[SyntheticPopulation, ...] = TARGET_SETS,
    *,
    deals: int = SMOKE_DEALS,
    replay_sample: int = REPLAY_SAMPLE,
    include_tla_calibration: bool = True,
    out_path: Path = DEFAULT_VALIDATION_OUT,
) -> dict[str, Any]:
    """Validate deck quality and run sequential CPU `native-v4` heuristic smoke games."""
    results: dict[str, Any] = {"sets": {}, "calibration": {}, "gate_failures": []}
    for pop in sets:
        corpus = PoolCorpus.read(ROOT / CORPORA[pop])
        quality = evaluate_corpus_quality(corpus, pop)
        smoke = run_heuristic_smoke(
            corpus,
            pop,
            deals=deals,
            seed=DEAL_SEEDS[pop],
            replay_sample=replay_sample,
        )
        failures = _check_quality_gates(quality, smoke)
        results["gate_failures"].extend(failures)
        results["sets"][pop] = {
            "corpus_path": CORPORA[pop],
            "corpus_digest": corpus.digest,
            "quality": asdict(quality),
            "smoke": asdict(smoke),
        }
        print(
            f"{pop}: cov={quality.covered_main_cards}/{quality.playable_set_nonbasics} "
            f"({quality.main_coverage_rate:.1%}) lands={quality.mean_lands:.2f} "
            f"creat={quality.mean_creatures:.1f} mv={quality.mean_mv:.2f} "
            f"guilds_min={quality.min_guild_train}/{quality.min_guild_held_out} | "
            f"smoke {smoke.completed}/{smoke.games} err={smoke.engine_errors} "
            f"trunc={smoke.truncations} turns={smoke.mean_turns:.1f} "
            f"(p50={smoke.p50_turns:.0f}) play_wr={smoke.on_play_win_rate:.3f} "
            f"replay={smoke.replay_passed}/{smoke.replay_checked}"
        )

    if include_tla_calibration:
        tla_synth = synthesize_corpus(synthesis_config("TLA"))
        tla_real = _load_real_tla_corpus()
        for label, corpus in (("tla_synthetic", tla_synth), ("tla_17lands", tla_real)):
            quality = evaluate_corpus_quality(corpus, "TLA")
            smoke = run_heuristic_smoke(
                corpus,
                "TLA",
                deals=deals,
                seed=DEAL_SEEDS["TLA"],
                replay_sample=replay_sample,
            )
            results["calibration"][label] = {
                "corpus_digest": corpus.digest,
                "quality": asdict(quality),
                "smoke": asdict(smoke),
            }
            print(
                f"{label}: cov={quality.covered_main_cards}/{quality.playable_set_nonbasics} "
                f"({quality.main_coverage_rate:.1%}) lands={quality.mean_lands:.2f} "
                f"creat={quality.mean_creatures:.1f} mv={quality.mean_mv:.2f} | "
                f"smoke {smoke.completed}/{smoke.games} err={smoke.engine_errors} "
                f"turns={smoke.mean_turns:.1f} (p50={smoke.p50_turns:.0f}) "
                f"play_wr={smoke.on_play_win_rate:.3f}"
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(out_path, results)
    print(f"wrote validation summary to {out_path}")
    return results


def publish_corpora(sets: tuple[SyntheticPopulation, ...] = TARGET_SETS) -> list[str]:
    """Upload the frozen synthetic corpora to R2 and record them in `data.manifest.json`."""
    paths = [CORPORA[pop] for pop in sets]
    changed = publish_data(paths)
    manifest = load_manifest()
    for pop in sets:
        entry = manifest.files[CORPORA[pop]]
        print(
            f"{pop}: manifest {CORPORA[pop]} sha256={entry.sha256[:12]} bytes={entry.bytes}"
        )
    return changed


def report() -> Report:
    return Report(
        title="Frozen 40-card Limited deck corpora for zero-17Lands sets (FIN, MSH, SPM, TMT, HOB)",
        summary=(
            "Zero-17Lands Limited deck synthesizer calibrated against frozen 17Lands TLA "
            "trophy decks and validated across FIN, MSH, SPM, TMT, and HOB (4,000 pools "
            "each, 3,600 train / 400 held-out) with local sequential CPU native-v4 smoke games."
        ),
        tier="experiment",
        verdict="open",
        tags=(
            "limited",
            "deck-synthesis",
            "curriculum",
            "fin",
            "msh",
            "spm",
            "tmt",
            "hob",
        ),
        revisit=(
            "Revisit once real 17Lands trophy dumps or a trained zero-shot deck generator "
            "(E0/MTG-792) closes more than 60% of the gap to target-native deck likelihood.",
        ),
        evals=(),
        perf=(),
        ml=(),
        body=markdown_file("reports/synthetic_limited_corpora.md"),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="Generate frozen corpora for target sets")
    gen.add_argument("--overwrite", action="store_true")

    val = sub.add_parser(
        "validate", help="Validate deck quality and run CPU heuristic smoke"
    )
    val.add_argument("--deals", type=int, default=SMOKE_DEALS)
    val.add_argument("--replay-sample", type=int, default=REPLAY_SAMPLE)
    val.add_argument("--no-tla-calibration", action="store_true")
    val.add_argument("--out", type=Path, default=DEFAULT_VALIDATION_OUT)

    sub.add_parser(
        "publish", help="Upload frozen corpora to R2 and update data.manifest.json"
    )

    run_all = sub.add_parser("all", help="Generate, validate, and optionally publish")
    run_all.add_argument("--overwrite", action="store_true")
    run_all.add_argument("--deals", type=int, default=SMOKE_DEALS)
    run_all.add_argument("--replay-sample", type=int, default=REPLAY_SAMPLE)
    run_all.add_argument("--publish", action="store_true")
    run_all.add_argument("--out", type=Path, default=DEFAULT_VALIDATION_OUT)

    args = parser.parse_args(argv)
    if args.command == "generate":
        generate_corpora(overwrite=args.overwrite)
    elif args.command == "validate":
        summary = validate_corpora(
            deals=args.deals,
            replay_sample=args.replay_sample,
            include_tla_calibration=not args.no_tla_calibration,
            out_path=args.out,
        )
        if summary["gate_failures"]:
            print("GATE FAILURES:", json.dumps(summary["gate_failures"], indent=2))
            return 1
    elif args.command == "publish":
        publish_corpora()
    elif args.command == "all":
        generate_corpora(overwrite=args.overwrite)
        summary = validate_corpora(
            deals=args.deals,
            replay_sample=args.replay_sample,
            out_path=args.out,
        )
        if summary["gate_failures"]:
            print("GATE FAILURES:", json.dumps(summary["gate_failures"], indent=2))
            return 1
        if args.publish:
            publish_corpora()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
