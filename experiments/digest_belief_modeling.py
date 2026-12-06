"""Synthesis digest for the closed-decklist deck and hand belief batch."""

from etude.report import Include, Report, markdown_file


def report() -> Report:
    return Report(
        title="Closed-Decklist Deck & Hand Belief Digest",
        summary=(
            "Opponent deck-completion and conditional hand-belief models trained purely from live "
            "self-play beat full-corpus EM by 0.0754 NLL across all 21 reveal-by-surface cells "
            "(deck_belief), cut hidden-hand NLL by 0.2367 nats/card vs physical priors after turn 6 "
            "(hand_belief), and showed how zero-shot cross-set format × archetype generalization "
            "behaves across FDN, VOW, FRA, and TLA (cross_set_deck_belief)."
        ),
        tier="digest",
        verdict="kept",
        tags=("belief", "tla", "fdn", "vow", "fra", "digest"),
        sources=(
            "deck_belief",
            "hand_belief",
            "cross_set_deck_belief",
        ),
        revisit=(
            "closed-decklist belief models are wired into live flat mirror search to test real playing-strength gains over uniform determinizations",
            "Scene program-encoder representations replace card-ID features for zero-shot cross-set deck belief",
        ),
        include=(Include(experiment="cross_set_deck_belief"),),
        evals=(),
        body=markdown_file("reports/digest_belief_modeling.md"),
    )
