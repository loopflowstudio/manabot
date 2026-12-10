"""Report the local CPU screen of native heuristic changes."""

from etude.report import Report, markdown_file


def report() -> Report:
    return Report(
        title="Native heuristic attack planning and timing",
        summary=(
            "Reserving mana for a reactive spell scored 49.20% on held-out TLA "
            "and 49.95% on held-out FDN against native-v4. Both intervals "
            "included parity, so native-v4 remains the default."
        ),
        tier="experiment",
        verdict="rejected",
        tags=("heuristic", "combat", "spell-timing", "tla", "fdn"),
        revisit=("Track when a reserved reactive spell repays deferred development.",),
        evals=(),
        perf=(),
        ml=(),
        body=markdown_file("reports/native_heuristic_v5.md"),
    )
