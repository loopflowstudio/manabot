One opponent deck hypothesizer now works across FDN, VOW, FRA, and TLA on a shared card axis. E0 tests whether learned archetype readouts improve deck completion on a set the union model did not train on.

- Named formats own their legal card masks and empirical priors. Unseen members use the semantic prior and no card ID residuals, including on shared basics.
- E0 compares a per-set prior control with a color-only readout, 16 learned prototypes (B1), and a color profile plus eight macro prototypes (B2). Auxiliary-only, residual-only, and feedback-off controls separate supervision from feedback. All arms use paired reveals and sampled orders.
- Checkpoints preserve member order and bind card tensors by key. Existing single-format checkpoints retain their behavior and bytes. The new interfaces are internal, and live self-play still uses the single-format path.

The [pre-run report](experiments/reports/cross_set_deck_belief.md) defines the frozen folds, paired scoring, and the two Etude jobs. Both GPU jobs and the frozen held-out scoring are pending. Before launching after merge, quote against a running G4 with a free slot and enough lease time. The jobs' USD 3.00 combined cap is a ceiling, not evidence that full fits and scoring will finish within it.

### Verification

- The CPU smoke reproduced the previous synthetic scoring output exactly. Those scores do not measure cross-set transfer on the frozen corpora.
- Etude validated both declarations, and all 64 experiment-discovery and declaration tests passed.
- The focused check passed 74 tests, including the belief and package-import tests and the public API snapshot. One native export check failed against the pre-sync local engine binary. The synced Rust source already registers that export privately, and this PR has no Rust changes.
