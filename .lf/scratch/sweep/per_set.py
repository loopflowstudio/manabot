"""Per-set resolved-of-rated from a full `coverage --sets all` report.

A set is every card printed in it: the key's own prefix plus its rows in
managym/cards/src/reprints.tsv (the same index `--sets` reads).
Usage: uv run --no-sync python .lf/scratch/sweep/per_set.py REPORT [SET ...]
"""
import collections, json, sys
from pathlib import Path

RATED = {"resolved", "stacked_never_resolved", "never_reached"}
report = json.loads(Path(sys.argv[1]).read_text())
wanted = sys.argv[2:]
sets = collections.defaultdict(set)
for line in Path("managym/cards/src/reprints.tsv").read_text().splitlines():
    if line.startswith("#") or not line.strip():
        continue
    key, printings = line.split("\t")
    sets[key].update(printings.split())

def tally(rows):
    counts = collections.Counter()
    for card in rows:
        for ability in card["abilities"]:
            counts[ability["status"]] += 1
    rated = sum(counts[s] for s in RATED)
    return counts, rated

def line(name, rows):
    counts, rated = tally(rows)
    pct = 100 * counts["resolved"] / rated if rated else 0
    return (f"| {name} | {len(rows)} | {counts['resolved']}/{rated} ({pct:.1f}%) | "
            f"{counts['stacked_never_resolved']} | {counts['never_reached']} | "
            f"{counts['applied']}/{counts['applied'] + counts['never_applied']} |")

cards = report["cards"]
print("| scope | definitions | resolved/rated | stacked_never_resolved | never_reached | applied |")
print("|---|---|---|---|---|---|")
print(line("all", cards))
def members(code):
    return [c for c in cards
            if c["definition"].split(".")[0] == code or code in sets.get(c["definition"], ())]
for code in wanted:
    print(line(code, members(code)))
if len(wanted) > 1:
    union = [c for c in cards if any(c in members(code) for code in wanted)]
    print(line(",".join(wanted), union))
