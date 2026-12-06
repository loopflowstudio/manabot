"""Synthesis digest for the TLA trophy training recipe and curriculum batch."""

from etude.report import Curve, Include, Matches, Report, Score, markdown_file


def report() -> Report:
    return Report(
        title="TLA Trophy Training Recipe & Curriculum Digest",
        summary=(
            "Starting from packed w64 self-play on 7,859 real Avatar: The Last Airbender (TLA) "
            "trophy pools, we iterated through thirteen recipe, stabilizer, credit-assignment, and "
            "multi-set curriculum experiments to build standing recipe tla-v3 (w384l8, 8-aligned "
            "BF16, QK-RMSNorm, logit z-loss, fused Adam, 256-row minibatches, 2× tau, 1 epoch). "
            "Scale, alignment, and numerical stability carried almost all the durable strength gains; "
            "heavy replay (PLR/Vine-RLOO), extra epochs at w384, higher LR, and keeping weak "
            "advantage rows all lost at equal wall time."
        ),
        tier="digest",
        verdict="promoted",
        tags=("tla", "training", "recipe", "curriculum", "digest"),
        sources=(
            "tla_trophies",
            "tla_trophies_floor",
            "tla_trophies_colab",
            "tla_trophies_kickstart",
            "tla_learning_utilization",
            "tla_frontier_snapshots",
            "tla_aligned_bf16",
            "fdn_vs_fdn_tla",
            "tla_fdn_epoch_bracket",
            "tla_turn_lambda",
            "credit_assignment_forks",
            "state_reinjection",
            "fra_vow_curriculum",
        ),
        revisit=(
            "fresh tla-v3 (w384l8) MEDIUM/LARGE control cohort finishes on packed L40S/Blackwell to lock in full guard readings",
            "multi-set curriculum (FDN/VOW/FRA/TLA) is tested against a balanced simultaneous 4-set control with equal exposure per format",
            "value-lens critic calibration unlocks turn-level credit assignment or state re-injection gains at longer horizons",
        ),
        score=Score(
            table="plays", value="score", reference=0.5, range=(0.0, 1.0), unit="games"
        ),
        clock="updates",
        include=(
            Include(experiment="tla_aligned_bf16"),
            Include(experiment="tla_trophies_colab"),
        ),
        lead=Curve(
            title="Aligned BF16 screen vs native-v4 (1 epoch vs 2 epochs)",
            caption=(
                "Moving from w64 -> w160l8 (tla-v1) -> aligned BF16 5×32 (tla-v2, 54.69% vs v1 in "
                "less time) -> stabilized w384l8 (tla-v3) drove steady held-out gains."
            ),
            matches=(
                Matches(tournament="tla-bf16-held-out-32-screen-ep1"),
                Matches(tag="tla-bf16-held-out-extra-128-screen-ep1"),
                Matches(tournament="tla-bf16-held-out-32-screen-ep2"),
                Matches(tag="tla-bf16-held-out-extra-128-screen-ep2"),
            ),
        ),
        evals=(
            Curve(
                title="Aligned BF16 held-out score vs native-v4",
                matches=(
                    Matches(tournament="tla-bf16-held-out-32-screen-ep1"),
                    Matches(tag="tla-bf16-held-out-extra-128-screen-ep1"),
                    Matches(tournament="tla-bf16-held-out-32-screen-ep2"),
                    Matches(tag="tla-bf16-held-out-extra-128-screen-ep2"),
                ),
            ),
        ),
        body=markdown_file("reports/digest_tla_training_recipe.md"),
    )
