# Decisions locked with Jack Heart (2026-12-01)

- Focus regime: `latent_plus_delta` collapsing history into a fixed-size compressed memory space `Z_t: [B, K, D]` (strictly $O(1)$ downstream; `none`, `delta`, and `full → K` as controls/ceilings on the same stream).
- Split cleanly across PRs (PR 1 = native public fact log + commit-time snapshots + `step_roles` + invariance tests + TLA census + `PublicEventLog` fix; PR 2 = offline `none`/`delta`/`full→K` hand predictor on strong `w160l8` self-play journals comparing 4-query raw-object writer vs. Factored `w64l2` `ObjectEncoder` judged on decisive tactical slices; PR 3 = `SlotGRU` `latent_plus_delta` + search roots; PR 4 = detached frozen `Z` in `ActorCritic` comparing append-with-`-4`-bias vs. head-only readout + full-loop timing).
- Post-Astra/Fable PR 1 locks:
  - Immutable `PublicFact` log from rules sites (all 20 `Action` variants + 0-action outcomes like Shared Roots); groups are a Rust reading; cursor = `fact.id`.
  - Allowlisted absolute-seat `Observation::public(game)` (never stripped `for_player`).
  - Commit-time public board + ragged `step_roles` (`Subject`, `Target`, `Paid`, `Attacker`, `Blocker`, `Blocked`, `CostRemoved`) + `step_header`, so *"tapped Blue instead of Red"* is directly legible and pre-payment mana (`untapped_after ∪ Paid`) is recoverable.
  - Both passers share one `PassRun` entry (bitmask + ordered `(step, actor)` descriptors), splitting only on explicit public state changes or turn boundary.
- Legacy `DecisionLog` / `MemoryStore` / `policy_history` remain untouched on `0.Y.x` to keep `tests/public_api.json` patch-clean, and delete together at `0.(Y+1).0`.
- Note on evaluating PR 2 & PR 4: a tell that matters on 1% of decisions (~1–2 times per Magic game) can swing win rate far more than 1%, so judge PR 2 on decisive tactical slices (open-mana responses, suspicious combat, missed land drops, explaining-away) in addition to global NLL, and run Track 3's oracle-hand Elo probe to measure the true win-rate ceiling in TLA.

# Open questions for later PRs

- PR 2: compare 4 action-conditioned queries over raw object embeddings (0.83 ms on M4 Max) vs. Factored `w64l2` `ObjectEncoder` with role-tag scatter-add (1.58 ms) on the four tactical slices; only test RMT (5.16 ms, ~14× slower supervised training) if Factored misses a token-level memory-conditioned board parse.
- PR 4: measure true full-loop wall time including `hand_prediction_fit.step_from_games` (currently excluded from `training_seconds` in `self_play.py`), and compare append (zero-init + `-4` attention bias) vs. head-only cross-attention on equal updates and equal wall time.

# PR 1 implementation notes

- Start with native priority passes, spell commits and library searches. These
  rules transitions exercise the public projection, staging and grouping.
- Use immutable roster printings for open decklists. Current unseen and
  remaining sideboard counts are absent from the public board. Closed
  decklists omit both rosters.
- A mana receipt can name a source tapped before the announcement. Use its
  mana origins for attribution and the payment's actual tap transitions for
  reconstructing availability at the start of the payment. An object removed
  as a cost also needs its pre-removal public state for that reconstruction.

- The packed reader uses the v11 encoder's configured one-based object
  coordinates. CostRemoved joins the pre-payment board and has a parallel
  definition key. Raw facts retain absolute seat order.
- Ambient rules consequences retain cursors and board references in the
  raw stream. The six-family reader creates groups for public commitments
  and pass runs. Board cuts compare material state across steps, and each
  fact retains the step when it occurred.
- The planned 32-role limit is an export capacity. It raises a capacity
  error on a wider declaration, while the native journal keeps all roles.
  Include the maximum role count in the TLA census.
- A tap while an optional resolution payment is still uncommitted can float
  mana and be followed by a decline. Scope resolution payment roles from
  acceptance or the first committed component; retain earlier mana as
  receipt attribution.
- The face-down move marker covers the interval before a play grant exists.
  An intervening life event in that interval captured a hidden printing
  through the grant lookup alone. Track concealment by exact exile appearance.
- The census uses seeded uniform legal choices on each frozen frontier deal
  and both seatings. Counts describe that workload. The curated seed-14
  game retains the fixture's legacy capture setting in both timing arms.
- A fixed public modal menu uses its rules ordinal. A declared card name uses
  its one-based row in the installed naming vocabulary. Dynamic menus are
  read through the public effects that commit their selections.
- Frontier replay reached a departure checkpoint before continuous-effect
  cleanup. Public effect memberships require current stack or battlefield
  joins. Last-known information can explain a departure but cannot supply a
  live join on the commit board.

# Built-stream concept review (`cdc5c33c0`), answered headless with recommendations

- Q1 pass joins the commitment group carrying its board (vs raising the budget to 340/666); reads the "both passers share one PassRun entry" lock as still met.
- Q2 cut boards only at commitments and passes, in this PR; test removing the two guards.
- Q3 separate choice + second amount columns; `ResolveChoice` → `Choice`; `TriggerPlaced` to the stack family.
- Q4 public reveal is a `Choice` group.
- Q5 rename to `PublicFactLog` / `group_*`.
- Q6 assumed: latent consumes closed groups, open tail is the delta; export a `closed` flag. PR 3 confirms.

- A later group or turn-start fact closes the tail. A reader that wants to
  extend the tail starts again at its first fact. A later cursor reads only
  the passes and commitments since that cursor.
- Stack placement uses one family for casts, activations and triggers. The
  group header stores a revealed printing as a one-based definition key,
  since a revealed card can still have no object row.

# Present-and-end review (`587fed994`), answered headless with recommendations

- Q1 1a: a read appends/exports the current public board as "now"; a finished game closes its tail group.
- Q2 2a: `TriggerPlaced` becomes its own fact kind before PR 2 reads the ids.
- Q3 still open for PR 3 (delta = open tail group vs. everything since the viewer last acted); `last_decision_cursor` stays until then.
- The `now` row reuses a checkpoint only on exact public-board equality.
  Pass grouping can combine positions across steps, while `now` needs the
  current step. Rows appended for a read have no journal identity. The v11
  layout omits outcome flags, so the read supplies `game_over` and `won`.

# Read-to-now review (`9f19ad3fb`), answered headless with recommendations

- Q1 1a: no `GameEnded` fact in this PR; the read takes the outcome from the
  live game. Alternative 1b (record at the four finishing sites now) passed
  over because every reader through PR 4 holds a live game.
- Q2 still open for PR 3.

- Compression assumes the private Python dict and raw fact serialization are
  already consumed. Module boundaries, checkpoint lookup and payment-role
  construction can change behind those formats.

## Minimal public fact log

- An empty cursor slice reports `tail_closed=false` because it has no group.
  `game_over` still describes the live position in that slice.

# Review bb4bd37a8 choices taken headless (2026-12-02)

- Took 1a (f1 read shape, f2 role cap, f3 `Journal<T>` → `Vec`), skipped f4 naming. Alternative: 1b all four.
- Kept `tail_closed` (2a). Alternative: 2b cut until PR 3 confirms the latent/delta reading.
- Capture starts with an empty log. The reader already supplies the live board
  before any facts, so storing a board at enable time would leave an unreferenced
  row when the first commitment changes the position.

# Review fcd8f15f1 choices taken headless (2026-12-02)

- Took 1a: name `group_roles` and `passes` columns in this PR. Alternative 1b: leave tuples for PR 2's wrapper.
- 2 (file a Task for lands played in v11 policy input): recommended 2a, recorded under the plan's deferred findings rather than filed from a headless step; ship-review decides.

## Compression decision

Payment roles still require a row on the captured board. The zone predicate
accepts the command zone, while the public projection visits its emblems.
Testing membership on the board keeps both checks aligned as costs evolve.

## QA at `9cd1d87a7` (2026-12-02, headless)

- Pre-existing rules bug, not filed: with no attackers declared, the engine
  still gives priority in the declare blockers and combat damage steps (CR
  508.8 skips both). Reproduced on the merge base `08818c023`. The public
  log records those passes faithfully. File it as its own bug Task.
- Every turn records `DeclareAttackers` and `DeclareBlockers` groups, even
  when they are empty. In seed 11, combat declaration groups were 56 of 269
  groups. PR 2's wrapper can drop them or keep them as signal.

## Publication scope

- GitHub's `main` and the checked-out local `main` differ in the Experiments
  Wave files. Keep the Wave on local `main` and omit it from PR 1's diff.


# MTG-659 (PR 2) Kickoff Assumptions (2026-12-02, headless)

- **Keyframes in `keyframes_plus_log`:** Use strictly viewer's own decision observations `O_1..O_t` (zero extra `ObjectEncoder` calls), paired with O(1) NumPy-extracted `board_scalars` + `lands_played` + role definitions + pairwise `(Blocker, Blocked)` / `(Attacker, Target)` messages from `_public_groups`. Alternative passed over: adding ~15–20 public `TurnEnd` `ObjectEncoder` calls per game.
- **Shared temporal aggregator:** Use a 2-layer causal Transformer + `K=4` learned readout queries (`full -> K` ceiling) across `own_decisions`, `keyframes_plus_log`, `per_step_boards_query`, and `per_step_boards_factored` so PR 2 compares input representations apples-to-apples before PR 3 tests `SlotGRU`. Alternative passed over: GRU in PR 2.
- **Strong self-play producer:** Use pinned `LARGE_40902.player(2000)` (`tla_trophies_colab_500k_v2/w160l8@40902` u2000, verified cached locally and loading cleanly via `load_checkpoint` on HEAD). Alternative passed over: `V2_MEDIUM_40901 u400`.
- **Execution device & MPS constraint:** Probed on M4 Max: `live_tokens=True` crashes on MPS (`NestedTensorImpl` unsupported on `mps:0`), so MPS uses `live_tokens=False, bucketed_shapes=True` while CUDA/CPU use `live_tokens=True`. Full scored benchmark targets an Etude CUDA L4 (`--max-usd 10`, ~$1.50–$2.50 actual) with local CLI (`cpu`/`mps`/`cuda`) for smokes and fallback.
- **Zero-leakage cursor slicing:** Store one end-of-game `PublicGroupSlice` per seat per game (~1.5 GB RAM across 1,200 games) and truncate the at-most-one boundary group (`first_fact < cursor_d <= last_fact`) at `fact_id < cursor_d`, verified bit-for-bit against live `_public_groups` in unit tests.
