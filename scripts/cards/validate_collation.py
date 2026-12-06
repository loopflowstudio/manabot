#!/usr/bin/env python3
"""Check opened Play Booster packs against 17Lands unopened Arena packs.

17Lands publishes every Premier Draft pick with the cards in the pack
(`pack_card_<name>` columns). The unopened packs (pick 0) are real Arena
boosters, so their rarity mix, land count and color spread test a collation.

    uv run python scripts/cards/validate_collation.py --refresh  # rewrite the fixture
    uv run python scripts/cards/validate_collation.py --table    # Markdown comparison

`--refresh` caches `draft_data_public.<SET>.PremierDraft.csv.gz` under
.cache/17lands/ and writes aggregates only (histograms, per-card counts) to
tests/fixtures/collation/17lands_p1p1_sample.json. The data is CC BY 4.0.
"""

import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
import gzip
import json
import math
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache/17lands"
COLLATION = ROOT / "managym/cards/src/collation"
FIXTURE = ROOT / "tests/fixtures/collation/17lands_p1p1_sample.json"
URL = (
    "https://data.17landscapes.com/analysis_data/draft_data/"
    "draft_data_public.{}.PremierDraft.csv.gz"
)
PACKS = 10_000
SETS = ["fdn", "fin", "fra", "hob", "tla", "vow"]
METRICS = ["common", "uncommon", "rare", "mythic", "rare_or_mythic", "basic", "land"]

# TLA's file starts Pack 1 at pick 1 (13 cards); Packs 2 and 3 start at pick 0
# with whole 14-card packs.
FILTERS = {"tla": {"pack_numbers": [1, 2], "pick_number": 0}}
DEFAULT_FILTER = {"pack_numbers": [0], "pick_number": 0}


def pack_filter(code: str) -> dict:
    return FILTERS.get(code, DEFAULT_FILTER)


def load_collation(code: str) -> dict:
    return json.loads((COLLATION / f"{code}.json").read_text(encoding="utf-8"))


def cards_by_name(collation: dict) -> dict[str, dict]:
    return {card["name"]: card for card in collation["cards"]}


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
    path = CACHE / f"draft_data_public.{code.upper()}.PremierDraft.csv.gz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # curl: framework Python lacks a CA bundle (managym/cards/AGENTS.md).
        subprocess.run(
            ["curl", "-sfL", "-o", str(path), URL.format(code.upper())], check=True
        )
    return path


def source_headers(code: str) -> dict:
    out = subprocess.run(
        ["curl", "-sfI", URL.format(code.upper())],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    headers = {}
    for line in out.splitlines():
        key, _, value = line.partition(":")
        headers[key.strip().lower()] = value.strip()
    return {
        "url": URL.format(code.upper()),
        "last_modified": headers.get("last-modified"),
        "content_length": int(headers["content-length"]),
    }


def read_unopened_packs(code: str, limit: int = PACKS) -> list[dict[str, int]]:
    spec = pack_filter(code)
    packs = []
    with gzip.open(fetch(code), "rt", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        pack_at, pick_at = header.index("pack_number"), header.index("pick_number")
        card_at = [
            (i, name[len("pack_card_") :])
            for i, name in enumerate(header)
            if name.startswith("pack_card_")
        ]
        for row in reader:
            if int(row[pick_at]) != spec["pick_number"]:
                continue
            if int(row[pack_at]) not in spec["pack_numbers"]:
                continue
            packs.append({name: int(row[i]) for i, name in card_at if row[i] != "0"})
            if len(packs) == limit:
                break
    return packs


def refresh() -> None:
    sets = {}
    for code in SETS:
        collation = load_collation(code)
        packs = read_unopened_packs(code)
        sets[code] = {
            "source": source_headers(code),
            "filter": pack_filter(code),
            **summarize(packs, cards_by_name(collation)),
        }
        print(f"{code}: {len(packs)} packs", file=sys.stderr)
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "license": "CC BY 4.0, 17Lands (https://www.17lands.com/public_datasets)",
                "retrieved": datetime.now(timezone.utc).date().isoformat(),
                "sets": sets,
            },
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )


def draw_sheet(rng: random.Random, sheet: dict, draws: int) -> list[int]:
    entries = [list(entry) for entry in sheet["cards"]]
    chosen = []
    for _ in range(draws):
        pick = rng.choices(range(len(entries)), [w for _, w in entries])[0]
        chosen.append(entries[pick][0])
        if not sheet["allow_duplicates"]:
            entries[pick][1] = 0
    return chosen


def reference_packs(collation: dict, seed: int, count: int) -> list[dict[str, int]]:
    """Open Arena packs in Python straight from the JSON.

    Covers sets `BoosterCollation.of_set` refuses (`fin` has unadmitted cards).
    """
    booster = collation["boosters"]["arena"]
    if booster == "paper":
        booster = collation["boosters"]["paper"]
    cards = collation["cards"]
    rng = random.Random(seed)
    weights = [v["weight"] for v in booster["variants"]]
    packs = []
    for _ in range(count):
        variant = rng.choices(booster["variants"], weights)[0]
        pack: Counter = Counter()
        for name, draws in variant["draws"]:
            sheet = booster["sheets"][name]
            chosen = draw_sheet(rng, sheet, draws)
            if sheet["balance_colors"]:
                # As the native sampler: colorless draws stay, colored ones
                # redraw until they cover every color the sheet holds.
                held = {c for i, _ in sheet["cards"] for c in cards[i]["colors"]}
                for _ in range(1000):
                    colorless = [i for i in chosen if not cards[i]["colors"]]
                    if draws - len(colorless) >= len(held):
                        break
                    chosen = draw_sheet(rng, sheet, draws)
                colored = [[i, w] for i, w in sheet["cards"] if cards[i]["colors"]]
                narrowed = {**sheet, "cards": colored}
                for _ in range(1000):
                    redraw = draw_sheet(rng, narrowed, draws - len(colorless))
                    if {c for i in redraw for c in cards[i]["colors"]} >= held:
                        break
                chosen = colorless + redraw
            for i in chosen:
                pack[cards[i]["name"]] += 1
        packs.append(dict(pack))
    return packs


def opened_packs(code: str, count: int, seed: int = 1) -> list[dict[str, int]]:
    collation = load_collation(code)
    try:
        import managym
        from managym.format import BoosterCollation

        pools = BoosterCollation.of_set(code, arena=True).open_packs(seed, count)
        del managym
        return [pool.cards for pool in pools]
    except ValueError:
        return reference_packs(collation, seed, count)


def z_scores(opened: dict, sample: dict) -> dict[str, float]:
    """Two-sample z for each metric mean and the five-color share."""
    scores = {}
    for metric in METRICS:
        mean_a, var_a = histogram_mean_var(opened["histograms"][metric])
        mean_b, var_b = histogram_mean_var(sample["histograms"][metric])
        se = math.sqrt(var_a / opened["packs"] + var_b / sample["packs"])
        scores[metric] = (mean_a - mean_b) / se if se else 0.0
    p_a = opened["five_color_commons"] / opened["packs"]
    p_b = sample["five_color_commons"] / sample["packs"]
    pooled = (opened["five_color_commons"] + sample["five_color_commons"]) / (
        opened["packs"] + sample["packs"]
    )
    se = math.sqrt(pooled * (1 - pooled) * (1 / opened["packs"] + 1 / sample["packs"]))
    scores["five_color_commons"] = (p_a - p_b) / se if se else 0.0
    return scores


def table(count: int) -> str:
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    columns = METRICS + ["five_color_commons"]
    lines = [
        "| set | source | " + " | ".join(columns) + " |",
        "|---|---|" + "---|" * len(columns),
    ]
    for code in SETS:
        sample = fixture["sets"][code]
        collation = load_collation(code)
        opened = summarize(opened_packs(code, count), cards_by_name(collation))
        for label, data in (("opened", opened), ("17Lands", sample)):
            cells = []
            for metric in METRICS:
                cells.append(f"{histogram_mean_var(data['histograms'][metric])[0]:.3f}")
            cells.append(f"{data['five_color_commons'] / data['packs']:.3f}")
            lines.append(f"| {code} | {label} | " + " | ".join(cells) + " |")
        scores = z_scores(opened, sample)
        lines.append(
            f"| {code} | z | "
            + " | ".join(f"{scores[metric]:+.1f}" for metric in columns)
            + " |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--packs", type=int, default=5_000)
    args = parser.parse_args()
    if args.refresh:
        refresh()
    if args.table:
        print(table(args.packs))


if __name__ == "__main__":
    main()
