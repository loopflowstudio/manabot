"""Era milestone retrospective: From Elemental to Full-Set TLA Limited."""

from etude.report import Include, Report, markdown_file


def report() -> Report:
    return Report(
        title="From Elemental to Full-Set TLA: Teaching Manabot Real Draft Magic",
        summary=(
            "Between late October and early December 2026, Manabot grew from a ten-deck Elemental "
            "sandbox into a self-play agent trained on 7,859 real human-drafted Avatar: The Last "
            "Airbender (TLA) Limited trophy decks. Along the way we moved onto Etude, scaled the "
            "standing recipe from w64 -> w160l8 (tla-v1) -> aligned BF16 (tla-v2) -> stabilized "
            "w384l8 (tla-v3), built a 4.37 µs native-v4 heuristic, and cut training costs down to "
            "49.5k games/$ on packed L40S and 118.8k games/hr on Blackwell."
        ),
        tier="milestone",
        verdict="promoted",
        tags=("milestone", "elemental", "tla", "training", "retrospective"),
        sources=(
            "elemental",
            "digest_tla_training_recipe",
            "digest_throughput_and_infra",
            "digest_belief_modeling",
        ),
        revisit=(
            "fresh tla-v3 (w384l8) control cohorts complete on packed L40S/Blackwell",
            "multi-set training across FDN, VOW, FRA, and TLA is evaluated against a balanced 4-set simultaneous baseline",
        ),
        include=(
            Include(experiment="elemental"),
            Include(experiment="tla_aligned_bf16"),
        ),
        evals=(),
        body=markdown_file("reports/milestone_elemental_to_tla.md"),
    )
