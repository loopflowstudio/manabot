# MTG-558 (PR 1 of 4): Minimal Viewer-Safe Public Fact Log

- Completed the minimalism pass (f1–f5, 2a, 3b) in `e571a11ad`. The six group families use one commit board per fact, seven public choices, live receipt-based roles, and an explicit cursor with one tail flag.

## Next pass: drop what PR 2 would code against (concept review `bb4bd37a8`, choice 1a + 2a)

Fresh Neon review on the minimized branch: the model is right (fact = one public
commitment or pass with one board; group = fact + following passes on that board;
read = group suffix ending on the current board). Headless run took the review's
recommended 1a (f1–f3 now, skip f4) and 2a (keep `tail_closed`); marked for
ship-review. Jack Heart: "Let's get to the simplest, the most minimal model and then I'll take a look."

1. **f1 read shape** (`public_facts/groups.rs`, `python/observation_batch.rs`):
   delete `board_ids`, `current_checkpoint` and the `since` echo; `boards` is always
   the slice's commit boards then the live board (one duplicate row when read right
   after a fact). Export the group header as named columns (`kind`, `actor`,
   `passers`, `first_step`, `last_step`, `turn`, `choice`, `amount`, `amount2`,
   `definition`, `first_fact`, `last_fact`, `board`) folding `group_positions` in,
   instead of the 10-tuple. Update `tests/belief/test_public_facts.py` and
   `scratch/public_fact_census.py` (stored boards = `max(board)+1` on a full read).
2. **f2 role cap**: delete the 32-role read limit on ragged `group_roles` and the
   test pinning it; add a test that a wide declaration (>32 roles) reads.
3. **f3 storage**: replace `Journal<T>` (chunked Arc list, `public_facts.rs:26-80`)
   with `Vec<PublicFact>` / `Vec<Arc<PublicBoard>>` and derived `Clone`; delete
   `fork_with_public_facts`; `rollback_snapshot` clones the log inline.
4. **Docs**: `docs/belief-and-memory.md` contract drops the board-ID sentences and
   the role cap.

Checks: focused debug Rust tests in `public_facts/tests.rs`, rebuilt cp313 wheel,
`scripts/public_api.py check`, the three focused Python files, one census run.

Review choices for ship-review: **f4 skipped** (give each `PublicChoice` its own
fields, fold `PublicGroupKind` into `PublicFactKind`; line-neutral, renames only) —
alternative 1b. **`tail_closed` kept** (sound because turn only grows; a
board-position rule could not be proven sound) — alternative 2b cut until PR 3.

## Verification (before this pass, `e571a11ad`)

- All 27 focused debug Rust tests passed. The rebuilt CPython 3.13 wheel
  passed the public API snapshot check and the three focused Python files
  (23 passed, two optional MLX tests skipped). The six review-target files
  match the base, as do `flow/event.rs` and `flow/mana.rs`.
- The release census finished all 64 TLA frontier games within 2,000 steps.
  The paired action traces and terminal digests matched with capture on and
  off, including the curated seed-14 run capped at 600 steps. All exported
  roles joined a live row.

| Metric | Frontier median | p90 | p99 | Maximum | Curated seed 14 |
|---|---:|---:|---:|---:|---:|
| Groups | 229 | 331.70 | 469.56 | 525 | 502 |
| Stored boards | 189.5 | 281.20 | 410.64 | 456 | 430 |
| Exported boards | 190.5 | 282.20 | 411.64 | 457 | 431 |
| Facts | 796 | 1,048.30 | 1,416.38 | 1,526 | 1,546 |
| Capture off, µs/step | 25.2 | 30.4 | 52.6 | 58.1 | 52.7 |
| Capture on, µs/step | 47.9 | 57.8 | 80.6 | 89.3 | 58.3 |
| Export, µs per played step | 16.2 | 18.8 | 24.6 | 29.3 | 15.6 |
| Capture and export overhead, µs/step | 39.0 | 47.0 | 56.2 | 61.8 | 21.2 |

The previous census (`36763fa52`) measured 231.5 median groups,
219 stored boards and 1,089.5 facts. Median packed board bytes fell from
1,051,864 to 912,510. The longest group stream was again deal 21591008,
leg 0. Timings above are local scalar Python readings from paired runs.
Engine Budget remains a CI check.

Reproduce from the checkout with
`PYTHONPATH=. uv run --no-sync python scratch/public_fact_census.py` on the
rebuilt release extension.

## Deferred Findings (Unchanged — Do Not Build in PR 1)

- **PR 2:** Typed Python dataclass wrapper over `_public_groups` + offline `none` vs. `delta` vs. `full → K` hand predictor on strong `w160l8` self-play journals (judged on decisive tactical slices + global NLL).
- **PR 3:** Revision-counter fast-path for `record_public_pass` and read-time `current` capture + `VectorEnv` batching + `SlotGRU` `latent_plus_delta` + search-root cache + MLX parity.
- **PR 4 / `0.(Y+1).0`:** Detached `Z` in `ActorCritic` (append with `-4` bias vs. head-only readout) + legacy `DecisionLog` / `MemoryStore` / `policy_history` deletion.
- **Academy `presentation_passed` dispatch-dependent pass line:** separate bug Task.
- **f4 naming (review `bb4bd37a8`):** per-choice fields (`Scried { looked, bottomed }`, `Kept { mulligans }`, `Revealed { definition }`, `CostPaid { mana }`) and one kind enum; line-neutral, fold into PR 2 if its wrapper wants it.
- **`PublicBoard::contains` vs `public_card_zone`:** may reduce to the rule check for payment roles; unproven for every cost — compress-pass item.
- **Capture enabled after reset loses keep/mulligan facts:** setup flag belongs with PR 3 `VectorEnv` batching.
- **`GameEnded` fact:** only when a standalone stored-log reader without a live `Game` exists.
