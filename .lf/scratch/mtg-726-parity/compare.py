"""Compare ordered offers, chosen indices and outcomes from paired native games."""

import json
import sys
from itertools import groupby, zip_longest
from pathlib import Path


def games(path):
    with Path(path).open() as file:
        for seed, group in groupby(map(json.loads, file), key=lambda row: row[0]):
            rows = list(group)
            if len(rows[-1]) != 4:
                raise ValueError(f"{path}: missing result for seed {seed}")
            yield seed, rows


def compare(reference_path, candidate_path):
    summary = dict.fromkeys(
        (
            "games",
            "differing_games",
            "candidate_decisions",
            "outcome_differences",
            "pairs_with_caps",
            "label_only_decisions",
            "named_selection_labels",
            "other_label_changes",
            "other_row_changes",
        ),
        0,
    )
    first_differences = []
    for reference, candidate in zip_longest(games(reference_path), games(candidate_path)):
        if reference is None or candidate is None or reference[0] != candidate[0]:
            raise ValueError("The two traces must contain the same seeds in order")
        seed, before = reference
        _, after = candidate
        summary["games"] += 1
        summary["candidate_decisions"] += len(after) - 1
        summary["pairs_with_caps"] += not (before[-1][2] and after[-1][2])
        summary["outcome_differences"] += before[-1][2:] != after[-1][2:]
        if before != after:
            summary["differing_games"] += 1
        for step, (old, new) in enumerate(zip_longest(before, after)):
            if old == new:
                continue
            if len(first_differences) < 3:
                first_differences.append(
                    {"seed": seed, "step": step, "before": old, "after": new}
                )
            if old is None or new is None or len(old) != 6 or old[:-1] != new[:-1]:
                summary["other_row_changes"] += 1
                continue
            summary["label_only_decisions"] += 1
            for old_label, new_label in zip(old[-1], new[-1], strict=True):
                if old_label == new_label:
                    continue
                if old_label == "SelectCard" and new_label.startswith("Select "):
                    summary["named_selection_labels"] += 1
                else:
                    summary["other_label_changes"] += 1
    print(json.dumps({**summary, "first_differences": first_differences}, indent=2))


if __name__ == "__main__":
    compare(*sys.argv[1:])
