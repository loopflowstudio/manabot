# MTG-558 (PR 1 of 4): Minimal Viewer-Safe Public Fact Log

- `e571a11ad` reduced the log to six group families with commit boards, seven public choices, live receipt-based roles, and a fact cursor with one tail flag.
- `bcf316790` completed the read and storage pass (f1–f3) with named group columns, commit boards followed by the live board, complete ragged roles, and vector storage cloned by rollback.
- `acb2f6e59` completed f5 with named `roles` and `passes` columns in the Python export and migrated the test, census reader and docs.

The review at `fcd8f15f1` has no in-scope work left. PR 1 needs no further
implementation and goes to ship-review. Its open choice is whether to file the
lands-played Task (2a recommended, under deferred findings).

The headless pass kept `tail_closed` so readers can close a group when the
turn advances without appending a fact. Per-choice fields and kind
consolidation are deferred for consideration in PR 2. See
`scratch/questions.md`.
Jack Heart: "Let's get to the simplest, the most minimal model and then I'll take a look."

## Verification (`813066ae3`)

The reader walks consecutive facts on each commit board. A two-card hand
reveal shares one stored board across two groups, and the following pass
extends the second group. All 28 tests selected by
`cargo test --manifest-path managym/Cargo.toml -p managym-engine --lib public_facts`
passed in the debug test profile.

## Verification (`acb2f6e59`)

The rebuilt CPython 3.13 wheel passed the API snapshot check. Across
`tests/belief/test_public_facts.py`, `tests/belief/test_deck_hypothesis.py` and
`tests/test_public_api_contract.py`, 22 tests passed on the first run and the
public fact test passed after correcting its open-tail assertion. Two
optional MLX tests skipped. The earlier census measures the same engine
behavior, and its reader now uses the named columns.

## Verification (`bcf316790`)

- All 27 focused debug Rust tests passed, including the 34 roles from a
  17-attacker declaration. The rebuilt CPython 3.13 wheel passed the public
  API snapshot check and the three focused Python files (23 passed, two
  optional MLX tests skipped).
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
| Capture off, µs/step | 77.8 | 123.0 | 263.4 | 299.8 | 181.0 |
| Capture on, µs/step | 154.5 | 240.0 | 580.8 | 702.7 | 275.7 |
| Export, µs per played step | 48.4 | 78.4 | 271.1 | 419.7 | 44.2 |
| Capture and export overhead, µs/step | 125.8 | 241.4 | 547.1 | 658.0 | 139.0 |

Counts and median packed board size (912,510 bytes) matched the
`e571a11ad` census. The longest group stream was again deal 21591008,
leg 0. Capture-off median rose from 25.2 to 77.8 µs/step across runs.
Use the local timings for the paired arms within this run. CI compares
release engine performance against its baseline on one runner.

Reproduce from the checkout with
`PYTHONPATH=. uv run --no-sync python scratch/public_fact_census.py` on the
rebuilt release extension.

## Deferred Findings (Unchanged — Do Not Build in PR 1)

- **PR 2:** Typed Python dataclass wrapper over `_public_groups` + offline `none` vs. `delta` vs. `full → K` hand predictor on strong `w160l8` self-play journals (judged on decisive tactical slices + global NLL).
- **PR 3:** Revision-counter fast-path for `record_public_pass` and read-time `current` capture + `VectorEnv` batching + `SlotGRU` `latent_plus_delta` + search-root cache + MLX parity.
- **PR 4 / `0.(Y+1).0`:** Detached `Z` in `ActorCritic` (append with `-4` bias vs. head-only readout) + legacy `DecisionLog` / `MemoryStore` / `policy_history` deletion.
- **Academy `presentation_passed` dispatch-dependent pass line:** separate bug Task.
- **f4 naming (review `bb4bd37a8`):** per-choice fields (`Scried { looked, bottomed }`, `Kept { mulligans }`, `Revealed { definition }`, `CostPaid { mana }`) and one kind enum; line-neutral, fold into PR 2 if its wrapper wants it.
- **Capture enabled after reset loses keep/mulligan facts:** setup flag belongs with PR 3 `VectorEnv` batching.
- **Lands played this turn in v11 (review `fcd8f15f1` f2):** append `lands_played` to `TurnData` and the v11 turn columns with LLM text, tokens and the observability guard, via the pinned-pilot record; then the log stores `Observation` directly and `PublicBoard` plus the `lands_played` side list go. Its own Task (recommended 2a; not filed headless). Does not block PR 1 or PR 2.
- **`GameEnded` fact:** only when a standalone stored-log reader without a live `Game` exists.
