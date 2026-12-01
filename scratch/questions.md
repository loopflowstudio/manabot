# Decisions locked with Jack Heart (2026-12-01)

- Focus regime: `latent_plus_delta` collapsing history into a fixed-size compressed memory space `Z_t: [B, K, D]` (strictly $O(1)$ downstream in game length; `none`, `delta`, and `full → K` as controls/ceilings on the same stream).
- Split across 3 PRs:
  - PR 1 (`MTG-558`): Viewer-safe consolidated public step stream in Rust + invariance tests + TLA census + sibling `PublicEventLog` pass-leak fix + Track 2 doc update.
  - PR 2: Compressed `Z: [B, K, D]` in `OpponentHandPredictor` (Torch & MLX, whole-game BPTT; checkpoint digest architecture informed by parallel Astra/Fable review).
  - PR 3: Detached `Z` into `ActorCritic`, evaluating **both** readouts (appending `Z` into `GameObjectAttention` self-attention AND head-only cross-attention) + PUCT search leaf carry.
- Two hard conditions for consolidated step entries:
  1. Always represent the public board state at the time of the **FIRST** (potentially trivial/skipped) decision represented by the consolidated action.
  2. Direct exhaustive mapping so **no actions** (trivial or not) get dropped — everything consolidates into the current/next `ConsolidatedStep` (including trivial/auto-skipped passes in `PassRun`, so missed land drops and ending turn with open mana are naturally covered without synthetic special cases).
- Legacy `DecisionLog` / `MemoryStore` / `policy_history` remain untouched on `0.Y.x` to keep `tests/public_api.json` patch-clean, and delete together at `0.(Y+1).0`.

# Open questions / parallel review items (do not block PR 1)

- Parallel Astra (`scratch/review-rmt-astra.md`) and Fable (`scratch/review-rmt-fable.md`) reviews are evaluating:
  - How to bind `ConsolidatedPublicAction` (tapped lands, targets, spell) to `board_before` so *"cast/passed with two mana up"* is maximally legible to the encoder.
  - RMT (`GameObjectAttention([Z_{t-1}; board_before; action]) + GRUCell`) vs. Factored (`ObjectEncoder → GRU`) vs. $O(N)$ `Action → RawBoard` cross-attention vs. lightweight `PublicTimeline`, judged against per-update RL lift, <4× training slowdown, hand-predictor quality, and future scalability.
- Census check in PR 1 Pass 2: measure exact `ConsolidatedStep` counts (especially `PassRun` splits per turn) and Rust `PublicObservation` snapshot overhead on TLA games — if full `Observation` snapshots at every `PassRun` are heavier than expected, the census will tell us immediately.
- Verify whether `PublicObservation` needs a lightweight public-board equality fingerprint (for deciding when `PassRun` splits vs. consolidates) without doing a full observation encode on every trivial pass!

# Concept review answers taken headless (2026-12-01) — for ship-review

- Q1 1a (facts at rules boundary) and Q2 2a (facts stored, groups read) taken as recommended. Hard to undo once PR 2 trains on the fact vocabulary.
- Q3: kept the locked "DecisionLog untouched" instead of review's 3a (stop opponent-pass capture + pinned-pilot break). Reopen if the Task title's "fix decision_memory leak" must land in PR 1.
- Q4: Academy dispatch-dependent "passed" line deferred to its own bug Task (review recommended fixing here).
- Q5: grouping reader in Rust export helper.
- The board-fingerprint question above is dropped: boards cut only after a non-pass fact.
