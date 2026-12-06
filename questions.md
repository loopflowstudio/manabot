# MTG-787 open questions and assumptions

## Settled direction (2026-12-05)

- Vision B is the target ([explore.page.html](explore.page.html)).
- Build both B1 and B2 in `E0`, hoping B2 works as well as B1.
- Archetype factoring first (closed-decklist predictor, offline or from RL); a
  simple fixed schedule before any automated learning-progress gating.

## Verified by kickoff probes (2026-12-05)

- Four-set union `Limited.of_boosters(["fdn", "vow", "fra", "tla"])` builds
  cleanly (`1,180` cards, `0` missing catalog programs); all 4 member formats
  are strict subsets (`outside_union=0`).
- All `41,720` train + held-out trophy decks across `FDN`, `VOW`, `FRA`, `TLA`
  fit their respective `Limited.of_boosters([set])` with `0` off-booster cards
  and `0` format issues.
- `managym.card_definitions_json()` exposes `mana_cost` (`cost`, `mana_value`,
  `hybrid`, `monocolored_hybrid`, `x`) and `types.types` directly indexed by
  `cards.columns` (`len == 2062 == cards.width`).
- Pooled macro variance is `0.00486` (`land` std `0.012` vs `mv_2` std `0.088`)
  compared to `0.876 nats` color pip KL vs uniform.

## Assumptions taken headless at design & kickoff (reversible)

1. **Archetype code is a deterministic soft bottleneck, not a marginalized
   latent.** Keeps Rao-Blackwell loss and IWAE bound exact and cost flat.
2. **Generalize `OpponentDeckHypothesizer` in place** using `MemberFormat` as
   the single constructor and metadata type (`member_format(name, fmt)` helper)
   so `load_deck_hypothesizer(path, fmt)` restores multi-member models with zero
   extra arguments while keeping single-format models bit-identical to `main`.
3. **Standardized macro MSE (`MACRO_SCALES`) with `stats_weight=0.25` default.**
   Fixed reference scales `(0.015, 0.06, 0.06, 0.075×5)` prevent `color_loss`
   and `deck_loss` from drowning out macro-strategy supervision by 180–750× and
   put B1 and B2 on the exact same auxiliary objective.
4. **Direct prototype-to-summary readout (`stats_head(weights)` /
   `macro_stats_head(m)`) + zero-init `*_to_trunk` projection.** Avoids the
   step-0 saddle point of reading through a zero-initialized embedding while
   preserving exact zero-init trunk perturbation and strict gradient isolation
   in B2.
5. **Bundled `colab-g4-s8` Etude jobs (`e0-tla` + `e0-rotate`) and balanced set
   sampling (`balance_members=True`) in `E0`.** 1-slot tuck-in (`threads=1`,
   `workers=1`) avoids 28× `managym` compile overhead (~7 min/VM) to fit
   comfortably under the USD 3.00 cap, and prevents `FDN` (14,899 decks) from
   outweighing `FRA` (5,158 decks) 3:1.
6. **Leave `DeckBeliefTraining` untouched in this PR.** Multi-format live
   co-training is Slice 6; offline `E0` passes `members`/`archetypes` to
   `create_deck_hypothesis_trainer` directly.
7. **No new `docs/curriculum-and-archetypes.md`.** Add a concise cross-set
   section to `docs/belief-and-memory.md` after `E0` lands.
8. **No preset acceptance threshold for B2 vs B1.** Decide from the `E0` table.

## Open threads (downstream of E0)

1. **Seat pairing default for multi-set self-play** (`b3846c`): assumed
   matched-format (`same_group_prob = 1.0`). `uniform-4set@40902` is the
   independent-draw reference at `u400`.
2. **`E2` target set:** assumed `TLA`; `FDN` is the simpler alternative.
3. **Card-role columns in `DeckStats`** (removal, tricks, card draw, ramp):
   only if B2 trails B1 and the catalog can supply them soundly.
4. **Compute for `E0–E3`** (answered by H100 scheduler
   `session_fbc7465573144668badf89cd5aa442f9`): target `--rent colab-g4-s8`
   (`workers=1`, `threads=1`, `max_hours <= remaining lease`; avoid
   `colab-g4-s4` and sparse G4 rentals; score RL evals at 0 CU on
   `--pool mini-r2`). This PR stays software-only (local CPU unit tests +
   `--smoke` + local `etude train` smoke, no remote GPU launch); `E0` is
   green-lit to queue directly onto `colab-g4-s8` as a 1-slot tuck-in as soon
   as this PR merges and `mini-heart` returns online. Coordinate multi-slot
   `E1` (`u400–u600` first screen behind `MTG-785`), `E2`, and `E3` launches
   before queuing so G4s stay packed 8/8 within the 750 CU floor.

## Concept review (2026-12-05, plan review before code)

Applied to `plan.md` (all reversible, internal modules):

- Archetype arms are judged against `format`, not `flat`. Derived from
  `card_tables` (pooled `seen_total_copies`), not measured; the Pass 1 smoke
  reads `flat` vs `Uniform` at `K = 0` to confirm.
- `ArchetypeSettings` is `color: bool` + `prototypes: int`; no `kind`, no
  `M = 1` special value. It is written into checkpoint headers, so the shape is
  cheap to change only until the first `E0` checkpoint is published.
- A complete deck's color/macro profile is `summarize(...)`, not a model
  output; `infer_archetype` takes a partial deck.

Left open:

5. **How a multi-set model is played against.** `LearnedDeckBelief` requires
   `model.keys == format_cards(fmt).keys`, so a union-axis model cannot back a
   `TLA` game today, and `DeckHypothesisModel` has no `member`. Slice 6 picks
   between threading `member` through the protocol and a member-bound view on
   the member's own card axis. Assumed for this PR: keyword `member` on the
   Torch class only, protocol untouched.
6. **Prior and format vector are confounded in `format`.** One arm changes
   both. Assumed acceptable for `E0` (stated in the report's limits); an
   ablation arm is the follow-up only if `format → native` stays wide.
7. **`member=None` default on multi-member models (surfaced in `write-docs`).**
   Defaulting `member=None → 0` when `len(members) > 1` risks silently masking
   a deck under member `0` (`fdn`) if a caller forgets `member=`; requiring
   explicit `member` (and/or accepting member name `str` like `"tla"`) avoids
   silent mis-indexing. Kept `plan.md`'s `int | None = None` (`None → 0`) as
   the reversible default for Pass 2 unless changed.

## Sync onto main

- Kept the MTG-787 plan, questions, and review pages in this checkout as
  ignored local files. The merge adopts main's removal of tracked scratch notes.

## Implement pass 1

- Smoke uses 48 synthetic train decks and 16 held-out decks per set, one fit
  seed, two order permutations, and eight EM iterations. It checks the scoring
  path, not the frozen-corpus effect size. Full mode uses four seeds and eight
  permutations.
- Reuse the trajectory buffer for offline draws by giving each row identical
  seat decks and no roots. Record each deck's empirical counts only once to
  keep smoothing strength independent of the two-seat buffer representation.
- Advance the cosine scheduler immediately after each optimizer step, rather
  than changing the rate between blocks.
- The later implementation steer settles the earlier `member=None` question.
  Require an integer for multi-member models. Follow the review targets in
  `plan.md` for macro supervision, causal controls and holdout protection.
- Pass start `b2c13c8be4325ab2fc3990676d0b68b29a20773a`. Commit
  `4aa280ba7e` passed `verify_plan.py run --base` at that start (294 tests,
  103.631 s including native rebuild). Focused belief and import checks passed
  (14 tests, 37.41 s), public API check passed (2.46 s wall), and the rebuilt
  CPU smoke took 10.27 s wall with 661 MB maximum RSS. No frozen corpora
  scored and no remote jobs launched.

## Implement pass 2

- Pass start `345eb6d75fc01ea3c9d712eba0f163bd23cea0b0`. Commit
  `b64877b28d` adds the format control. Group mixed replay by member in the
  loss, using one set of semantic tables and one draw-weighted denominator.
  This avoids per-row card-feature tables and keeps inference's scalar member
  contract. Frequency supervision still trains the semantic head on seen
  members during dropout. Only prediction inputs are dropped.
- Defer `ArchetypeSettings` and its header field to Pass 3 where the reader
  can actually restore the heads. No multi-member changes to the live config.
- The post-sync identity, all eight next-card probabilities, and the legacy
  checkpoint SHA-256 matched exactly, including save → load → save.
  Focused tests passed (7 in 5.71 s). The bounded synthetic smoke took 19.50 s
  with 715 MB maximum RSS. Pass 1's flat result and paired CI reproduced.
  No frozen corpora scored and no remote jobs launched.
- `uv run --no-sync python scripts/verify_plan.py run --base
  345eb6d75fc01ea3c9d712eba0f163bd23cea0b0` verified 247 tests in 82.688 s
  including native rebuild. Package boundaries and offline inputs passed
  (59 tests in 28.12 s). The public API check and changed-file Ruff checks
  passed.

## Implement pass 3

- Pass start `b64877b28d6a1570513357e70204441cd8c253ae`. Commit `d98ed26d02`
  fits B1, B2 and their causal controls without changing live co-training
  settings. Both residual-only fits turn off prototype balance as well as
  profile supervision. Feedback-off scoring is target-only and reuses the
  fitted checkpoint, shuffles and order seed.
- Center macro targets on equal-weight source-set train means to match balanced
  replay. The revealed-only baseline shrinks toward the same source profile
  with eight pseudo-reveals. The cross-set correlation compares soft-weighted
  true profile centroids after removing the across-prototype mean per column.
  The explicit color code is distinct from the pip prediction decoded from
  B1 prototypes or auxiliary-only trunk features.
- The focused checks passed (98 tests in 55.50 s), public API and Ruff passed,
  and the historical legacy identity, probabilities and saved bytes matched.
  `uv run --no-sync python scripts/verify_plan.py run --base
  b64877b28d6a1570513357e70204441cd8c253ae` passed 247 tests in 21.158 s
  including native rebuild.
- The CPU smoke ran in 36.56 s with 962 MB peak RSS. Pass 2's `format − flat`
  result reproduced at TLA K=0 (−1.365 nats/draw, 95% CI −1.382 to −1.347).
  Across reveal counts on 16 synthetic target pools, `b1` was 5.381,
  `b2` 5.380, and `format` 5.381 nats/draw. At K=8 the B2 marginal and
  row entropies both rounded to 2.076 nats, close to uniform, and its pip
  R² (−0.04) trailed the shrunk prefix (+0.60). These diagnose the short
  smoke, not the quality of a 4,000-step fit. No frozen corpora were scored
  and no remote jobs were launched.

### Pass 4 measurement defaults
- Reserve the existing hashed 10% of source train for validation and a separate
  salted 900-pool TLA-train slice for dev. Keep TLA native off that slice, too,
  so its step-2000 dev comparison is out of sample. Exact EM is final-only
  and still fits the original target train split.
- Guilds use the top two positive pips with stable WUBRG ties. The pre-run
  -0.01 nats/nonbasic expectation is a point prediction, not a gate.
- Local Etude always stages production job inputs even with a CPU smoke
  config overlay. The offline fixture uses an ephemeral declaration derived
  from the real jobs, swapping in their smoke configs and omitting corpus
  inputs. Use a temporary ETUDE_HOME as well as ETUDE_TRACK_DIR to avoid the
  shared mini-heart server. Inspect real declarations separately.
- The manifest-validated inputs are monolithic JSON. Admission reads those bytes as a unit, but only training rows become DeckExamples until the fold's final scoring phase.
- Pass start: `d98ed26d021e1383c9a23104134e4b589e9fb8ff`. Standalone smoke: 80.89 s wall, 1.10 GiB peak RSS on this host. Local Etude: TLA in 57.78 s and FDN rotation in 27.55 s. The report smoke passed. All 90 learned score matrices reconciled the basic, nonbasic and order KL terms, and 26 checkpoint records carried the expected step-10/20 tags. TLA smoke dev/final IDs were disjoint. No frozen scores or rentals.
- Final receipt for `42f28fe944`: `uv run --no-sync python scripts/verify_plan.py run --base d98ed26d021e1383c9a23104134e4b589e9fb8ff` passed 251 tests, 236.036 s elapsed (25.654 s on the earlier pre-commit scope). `uv run --no-sync python scripts/public_api.py check` matched the snapshot.
- Directed legacy order-NLL and checkpoint round-trip tests plus `tests/test_package_boundaries.py`: 54 passed in 226.36 s.

## Concept review (built, `42f28fe944`)

- Decision: advance. All review targets met; findings are in `plan.md` under
  `## Deferred findings`.
- Assumed the five-field `ArchetypeSettings` header may ship if ship-review has
  no room for the reduction; a later reader defaults the extra fields.
- Assumed a USD 1.50 timeout is an acceptable way to learn `e0-tla` run time.

## Compress
- Treat readout shape as checkpoint architecture and auxiliary objective weights as fit inputs. Keep fixed E0 weights and preserve previously written readout headers on load. Use the existing synthetic CPU fold to compare the scoring and training paths.
- Commit `26f2e9f6e9`. All 16 distinct focused cases passed, including the legacy single-format round trip, old readout headers, loss gradients, order splits, paired bootstrap and declared jobs. The synthetic CPU fold reproduced all 199 output lines. All 18 archived and fresh milestone pairs had identical tensor arrays and matching identities under the current loader. The final nine arm declarations matched the retained architecture and objective settings.

## QA (2026-12-05)

- Held-out loss keys are now `eval/held_out_nats/<target>/<arm>`, one report
  chart per target. Changed before any paid run logged the old keys.
- `etude limit set` and the real launch were not run; only `--quote`.
- E0 job caps are left as declared although no GPU timing exists. `e0-tla` has
  144,000 steps in 2.0 h (under 50 ms each, before scoring); `e0-rotate`
  192,000 in 2.5 h (under 47 ms). Scoring is all-or-nothing, one attempt.
- With no free slot on a running G4, the launch rents a new 8-slot machine for
  `e0-tla` alone. Quote first and confirm it names a running host.

## Review and publish

- Treat the G4 quote as admission evidence only. Publish the offline software
  and pre-run protocol without assuming the scoring fits the rental windows
  or counting the target-native control as zero-shot.
- Registered both E0 jobs in the repository-wide discovery tests and marked
  the experiment as offline. Before the fix, discovery found an extra file
  and the self-play report check looked for nonexistent combat metrics.
- Final verification: 64 experiment tests passed, and the synthetic E0
  smoke reproduced all 199 output lines. The focused belief/package/API run
  passed 74 tests, including every belief test and the API snapshot. Its one
  failure was the stale local engine binary exporting
  `_restore_observation_batch`. Synced main already uses `setattr` for that
  function, and this branch has no native changes. Leave the native rebuild
  to PR CI rather than competing with another checkout's Cargo build.
