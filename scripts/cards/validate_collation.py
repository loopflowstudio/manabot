#!/usr/bin/env python3
"""Check opened Play Booster packs against 17Lands unopened Arena packs.

17Lands publishes every Premier Draft pick with the cards in the pack
(`pack_card_<name>` columns). The unopened packs (pick 0) are real Arena
boosters, so their rarity mix, land count and color spread test a collation.

    uv run python -m scripts.cards.validate_collation --refresh  # rewrite the fixture
    uv run python -m scripts.cards.validate_collation --table    # Markdown comparison

`--refresh` caches `draft_data_public.<SET>.<event>.csv.gz` under
.cache/17lands/ and writes aggregates only (histograms, per-card counts) to
tests/fixtures/collation/17lands_p1p1_sample.json. The data is CC BY 4.0.
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import gzip
import json
import math
from pathlib import Path
import subprocess
import sys

if __package__:
    from .limited_sheets import bonus_cards, collated_sets, load_collation
    from .seventeen_lands import CARD_NAMES
else:
    from limited_sheets import bonus_cards, collated_sets, load_collation
    from seventeen_lands import CARD_NAMES

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache/17lands"
FIXTURE = ROOT / "tests/fixtures/collation/17lands_p1p1_sample.json"
URL = (
    "https://data.17landscapes.com/analysis_data/draft_data/"
    "draft_data_public.{}.{}.csv.gz"
)
# Through the Omenpaths had no Premier Draft.
EVENTS = {"spm": "PickTwoDraft"}
PACKS = 10_000
OPENED_PACKS = 100_000
SETS = collated_sets()
METRICS = ["common", "uncommon", "rare", "mythic", "rare_or_mythic", "basic", "land"]

# ECL's, TLA's and TMT's files start Pack 1 at pick 1 (13 cards); Packs 2 and 3 start
# at pick 0 with whole 14-card packs.
FILTERS = {
    "ecl": {"pack_numbers": [1, 2], "pick_number": 0},
    "tla": {"pack_numbers": [1, 2], "pick_number": 0},
    "tmt": {"pack_numbers": [1, 2], "pick_number": 0},
}
DEFAULT_FILTER = {"pack_numbers": [0], "pick_number": 0}


def pack_filter(code: str) -> dict:
    return FILTERS.get(code, DEFAULT_FILTER)


def source_url(code: str) -> str:
    arena_set = load_collation(code).get("arena_set", code)
    return URL.format(arena_set.upper(), EVENTS.get(code, "PremierDraft"))


def canonical_names(collation: dict) -> dict[str, str]:
    """17Lands column name to collation card name, where they differ."""
    return CARD_NAMES | {
        card["arena_name"]: card["name"]
        for card in collation["cards"]
        if "arena_name" in card
    }


def cards_by_name(collation: dict) -> dict[str, dict]:
    return {card["name"]: card for card in collation["cards"]}


def mythic_rate_counts(summary: dict) -> tuple[int, int]:
    mythics = sum(int(k) * v for k, v in summary["histograms"]["mythic"].items())
    rares_and_mythics = sum(
        int(k) * v for k, v in summary["histograms"]["rare_or_mythic"].items()
    )
    return mythics, rares_and_mythics


def proportion_z(k_a: int, n_a: int, k_b: int, n_b: int) -> float:
    """Two-sample z for copies per pack.

    Above one copy per pack (a guaranteed bonus slot) the whole copies are
    certain, so only the fractional part varies.
    """
    if not n_a or not n_b:
        return 0.0
    p_a, p_b = k_a / n_a, k_b / n_b
    pooled = (k_a + k_b) / (n_a + n_b)
    spread = (pooled % 1) * (1 - pooled % 1)
    se = math.sqrt(spread * (1 / n_a + 1 / n_b))
    return (p_a - p_b) / se if se else 0.0


def pack_metrics(counts: dict[str, int], cards: dict[str, dict]) -> dict:
    """Rarity mix, lands, and whether the commons cover all five colors."""
    metrics = Counter()
    colors = set()
    for name, copies in counts.items():
        card = cards[name.split(" // ")[0]]
        metrics[card["rarity"]] += copies
        if card["rarity"] in ("rare", "mythic"):
            metrics["rare_or_mythic"] += copies
        if card["is_basic"]:
            metrics["basic"] += copies
        if card["is_land"]:
            metrics["land"] += copies
        if card["rarity"] == "common":
            colors.update(card["colors"])
    metrics["five_color_commons"] = int(len(colors) == 5)
    return metrics


def summarize(packs: list[dict[str, int]], cards: dict[str, dict]) -> dict:
    """Aggregates over packs: per-metric histograms, copies per card."""
    histograms = {metric: Counter() for metric in METRICS}
    five_color = 0
    appearances: Counter = Counter()
    for pack in packs:
        metrics = pack_metrics(pack, cards)
        for metric in METRICS:
            histograms[metric][metrics[metric]] += 1
        five_color += metrics["five_color_commons"]
        for name, copies in pack.items():
            appearances[name.split(" // ")[0]] += copies
    return {
        "packs": len(packs),
        "histograms": {
            metric: {str(k): v for k, v in sorted(hist.items())}
            for metric, hist in histograms.items()
        },
        "five_color_commons": five_color,
        "cards": dict(sorted(appearances.items())),
    }


def histogram_mean_var(histogram: dict[str, int]) -> tuple[float, float]:
    n = sum(histogram.values())
    mean = sum(int(k) * v for k, v in histogram.items()) / n
    var = sum(v * (int(k) - mean) ** 2 for k, v in histogram.items()) / n
    return mean, var


def fetch(code: str) -> Path:
    url = source_url(code)
    path = CACHE / url.rsplit("/", 1)[1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # curl: framework Python lacks a CA bundle (managym/cards/AGENTS.md).
        subprocess.run(["curl", "-sfL", "-o", str(path), url], check=True)
    return path


def source_headers(code: str) -> dict:
    url = source_url(code)
    out = subprocess.run(
        ["curl", "-sfI", url],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    headers = {}
    for line in out.splitlines():
        key, _, value = line.partition(":")
        headers[key.strip().lower()] = value.strip()
    return {
        "url": url,
        "last_modified": headers.get("last-modified"),
        "content_length": int(headers["content-length"]),
    }


def read_unopened_packs(code: str, limit: int = PACKS) -> list[dict[str, int]]:
    spec = pack_filter(code)
    names = canonical_names(load_collation(code))
    packs = []
    with gzip.open(fetch(code), "rt", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        pack_at, pick_at = header.index("pack_number"), header.index("pick_number")
        columns = [
            (i, name.removeprefix("pack_card_"))
            for i, name in enumerate(header)
            if name.startswith("pack_card_")
        ]
        card_at = [(i, names.get(name, name)) for i, name in columns]
        for row in reader:
            if int(row[pick_at]) != spec["pick_number"]:
                continue
            if int(row[pack_at]) not in spec["pack_numbers"]:
                continue
            packs.append({name: int(row[i]) for i, name in card_at if row[i] != "0"})
            if len(packs) == limit:
                break
    return packs


def refresh(codes: list[str] | None = None) -> None:
    """Rewrite the fixture; ``codes`` replaces only those sets' samples."""
    sets = json.loads(FIXTURE.read_text(encoding="utf-8"))["sets"] if codes else {}
    for code in codes or SETS:
        collation = load_collation(code)
        packs = read_unopened_packs(code)
        sets[code] = {
            "source": source_headers(code),
            "filter": pack_filter(code),
            **summarize(packs, cards_by_name(collation)),
        }
        print(f"{code}: {len(packs)} packs", file=sys.stderr)
    sets = dict(sorted(sets.items()))
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "license": "CC BY 4.0, 17Lands (https://www.17lands.com/public_datasets)",
                "retrieved": datetime.now(timezone.utc).date().isoformat(),
                "sets": dict(sorted(sets.items())),
            },
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )


def opened_packs(code: str, count: int, seed: int = 1) -> list[dict[str, int]]:
    """Packs from the native sampler, including sets `of_set` still refuses."""
    from managym import _managym

    return _managym.collation_pack_names(code, True, seed, count)


def z_scores(
    opened: dict, sample: dict, bonus_names: set[str] | None = None
) -> dict[str, float]:
    """Two-sample z for each metric mean, mythic rate, bonus rate, and five-color share."""
    scores = {}
    for metric in METRICS:
        mean_a, var_a = histogram_mean_var(opened["histograms"][metric])
        mean_b, var_b = histogram_mean_var(sample["histograms"][metric])
        se = math.sqrt(var_a / opened["packs"] + var_b / sample["packs"])
        scores[metric] = (mean_a - mean_b) / se if se else 0.0
    m_a, rm_a = mythic_rate_counts(opened)
    m_b, rm_b = mythic_rate_counts(sample)
    scores["mythic_rate"] = proportion_z(m_a, rm_a, m_b, rm_b)
    scores["five_color_commons"] = proportion_z(
        opened["five_color_commons"],
        opened["packs"],
        sample["five_color_commons"],
        sample["packs"],
    )
    if bonus_names is not None:
        b_a = sum(opened["cards"].get(name, 0) for name in bonus_names)
        b_b = sum(sample["cards"].get(name, 0) for name in bonus_names)
        scores["bonus"] = proportion_z(b_a, opened["packs"], b_b, sample["packs"])
    return scores


def table(count: int, sets: list[str] | None = None) -> str:
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    columns = [
        "common",
        "uncommon",
        "rare",
        "mythic",
        "rare_or_mythic",
        "mythic_rate",
        "basic",
        "land",
        "bonus",
        "five_color_commons",
    ]
    lines = [
        "| set | source | " + " | ".join(columns) + " |",
        "|---|---|" + "---|" * len(columns),
    ]
    for code in sets or SETS:
        sample = fixture["sets"][code]
        collation = load_collation(code)
        bonus_names = set(bonus_cards(collation).values())
        opened = summarize(opened_packs(code, count), cards_by_name(collation))
        for label, data in (("opened", opened), ("17Lands", sample)):
            m, rm = mythic_rate_counts(data)
            bonus_rate = (
                sum(data["cards"].get(name, 0) for name in bonus_names) / data["packs"]
            )
            values = {
                **{
                    metric: histogram_mean_var(data["histograms"][metric])[0]
                    for metric in METRICS
                },
                "mythic_rate": m / rm if rm else 0.0,
                "bonus": bonus_rate,
                "five_color_commons": data["five_color_commons"] / data["packs"],
            }
            cells = [f"{values[col]:.3f}" for col in columns]
            lines.append(f"| {code} | {label} | " + " | ".join(cells) + " |")
        scores = z_scores(opened, sample, bonus_names)
        lines.append(
            f"| {code} | z | "
            + " | ".join(f"{scores[col]:+.1f}" for col in columns)
            + " |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--packs", type=int, default=OPENED_PACKS)
    parser.add_argument(
        "--set", type=str.lower, choices=SETS, action="append", dest="sets"
    )
    args = parser.parse_args()
    if args.refresh:
        refresh(args.sets)
    if args.table:
        print(table(args.packs, args.sets))


if __name__ == "__main__":
    main()
