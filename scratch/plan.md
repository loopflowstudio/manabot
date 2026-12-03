# Focus-scoring learning test under default QK normalization

The learning test should pass on macOS arm64 and Linux x86_64 with the default
`attention_qk_norm=True` and fail when `focus_film` is disabled. The old
worst-board probability threshold was sensitive to weight draws. Adding
cards or observation columns changes parameter shapes, so the same seed
can draw different weights for later layers.

## Implementation

Completed in `001ffc66d`. `tests/model/test_focus_scoring.py` compares mean
negative log-likelihood on 100 attack boards (“attack iff power is at least
3”) after 60 full-batch Adam updates at `lr=3e-4`. Across three seeds, the
summed loss must be under 0.8
of the additive baseline with `focus_film` and under 0.65 with both
`focus_film` and `stream_norm`. The matching paragraph is in
`docs/observation-and-model.md#scoring-an-offer-on-its-focus`.

## Evidence

On macOS arm64 with Torch 2.15.0 and one CPU thread, the 60-seed sweep took
349.2 s. Ratios to the additive model are per-seed mean ± sample standard
deviation. Bootstrap counts enumerate all 216,000 ordered draws of three
paired seeds with replacement and test both cutoffs on the sums.

| Updates | Focus ratio | Focus max | Focus + stream norm ratio | Focus + stream norm max | Draws that failed either cutoff |
|---|---|---|---|---|---|
| 50 | 0.7405 ± 0.0544 | 0.8531 | 0.6069 ± 0.0467 | 0.7390 | 15,718 (7.27685%) |
| 60 | 0.5767 ± 0.0430 | 0.7094 | 0.4567 ± 0.0401 | 0.5858 | 0 (0%) |
| 70 | 0.6167 ± 0.0922 | 0.8450 | 0.4279 ± 0.0890 | 0.6804 | 32 (0.01481%) |

The 60-update budget has the lowest maximum ratio in both comparisons.
Raw per-seed losses and ratios are in the checkout's
`scratch/focus-scoring-confirmation.json`.

The negative control completed in 16.484 s. Forcing `focus_film=False` in
the focused arm gave summed losses of 1.292752594 in both arms, so its ratio
of 1.000 failed the 0.8 threshold. The ordinary run passed all five
focus-scoring tests in 17.38 s. Ruff lint, Ruff format and `git diff --check`
passed.

The diff verifier from pass base `fdb970189` built the development extension
and passed all five focused tests in 90.933 s total. Its receipt is in
`.cache/verify-plan.json`.

## Review targets

Met by `001ffc66d`. The concept review (`scratch/concept-review.html`,
written before implementation) asked for loss after a fixed budget instead
of steps to a worst-board threshold, a docstring giving the effect and its
spread rather than one draw's sums, `lr=3e-4` and three seeds kept, plus a
60-seed confirmation and the negative control. All five hold, as the
Evidence section shows.

## Deferred findings

None.

## Remaining delivery

Review and publish through the Graph. Require green Linux CI
`Integration (ubuntu-latest, model)`, land on `main`, then note the landed
fix on PR #707 so it can rerun.
