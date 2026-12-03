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


# MTG-659 (PR 2) choices taken headless (2026-12-02)

- Concept review of `660786725` answered with its recommendations: 1a per-decision
  `since=` delta reads (PR 2 measures "everything since the viewer last acted";
  Q3 stays open for PR 3), 2a factored board writer only without pairwise
  messages, 3a `heuristic` as smoke only.
- OPEN for ship review: 2a revisits the 2026-12-01 lock that PR 2 compares the
  4-query raw-object writer against factored `w64l2`. The plan keeps the
  comparison conditional (run it if boards beat the log). Alternative 2b: both
  writers and pairwise messages regardless.
- Kept from kickoff: shared causal Transformer aggregator (not GRU); producer
  `LARGE_40902.player(2000)`.

## MTG-659 pass 1 evidence

- Started from `42e4d5b33a5a225f4904a8eb88bd7c42d783a37d`. The prior
  work supplied probe measurements and planning docs. The first end-to-end
  benchmark is `46125537e`.
- Chose 600 training games for the first strong gate, at the lower end of
  the planned range, with 128 held-out games and 2,000 updates per arm.
  The job cap is USD 8 with a four-hour limit under the USD 10 experiment
  cap. Use the quote to check startup and rental admission together.
- The 24 + 8 heuristic CPU smoke completed in 1,233.69 seconds. It admitted
  371 training roots and 122 held-out roots, with zero capacity overflows.
  Exact likelihoods covered 400 hidden cards across the three gate arms,
  and every slice had coverage. Scores are at `/tmp/mtg659-smoke/scores.json`.
  The smoke exercised the pipeline. The strong-policy gate is pending.
- Journal reuse with `--arms keyframes_plus_log` reproduced every common
  score and interval in the two-game held-out probe in 47.73 seconds.
- Scoped `uv run --no-sync python scripts/verify_plan.py run --base 42e4d5b33`
  passed in 747.551 seconds, with 235 tests passed and six skipped. The focused package
  boundary, suffix invariance, likelihood and hand loss checks passed
  with 56 tests and two skips in 141.64 seconds. Ruff and the public API
  check passed. The public API snapshot was unchanged.

## MTG-659 pass 2 admission

- Started from `3dabd3f66e760d7f6646e77cb5b4953420e99818`. The heuristic
  smoke receipt still showed 122 exact held-out roots and zero capacity
  overflows. `etude check` accepted the pinned job with 600 training games,
  128 held-out games, 2,000 updates per arm and a four-hour limit.
- The selected SSH scheduler needed R2 and RunPod credentials in its own
  environment. Injected them from Doppler for the individual scheduler
  requests, with no persistent scheduler configuration changes. RunPod
  then returned HTTP 429 for its daily rate limit.
- Chose the existing `colab-l4` on-demand because it keeps the L4 and the
  frozen run config. Its quote left the rate pending assignment. The
  allocation was refused for launch `d8eb6461ea94`, with the two shared
  Colab L4 machines already at their full slot counts. Etude recorded no run
  and USD 0.00 committed. The next pass can retry admission on available L4
  capacity, then fetch `scores.json`, `train/games.jsonl` and
  `held_out/games.jsonl` for `offline_hand_belief/offline_hand_belief@0`.
- The scoped verifier selected a native rebuild for the report edit. Stopped
  that build and deferred the selected checks to CI for this prose-only pass.
  `git diff --check` passed.

## MTG-659 diagnostics pass

- Started at `c3e5e74d3`. The Vast gate wrote exact scores for 2,003 held-out
  roots and delivered 600/128 journals before Etude rejected the unclocked
  table. The report uses the delivered table and records the launcher cost.
  Both follow-up jobs preserve the original gate run and its source.
- Chose one planted tell to make this control interpretable. When Quench is
  held, preserve two untapped basics including an Island, foregoing other
  mana spends. Leave elective combat tells for a separate manipulation.
- Compare semantic actions on one native constrained redraw per held-out
  decision. Count valid interventions, actual hand changes, choice changes
  when both offers stay legal and agreement with the logged action. Attach
  benchmark slices to each tagged root's last opposing decision.
- The `l4_depth_stabilizers/w384l8-qk@40902` raw u200 checkpoint is its newest
  stored export. Verified the pinned bytes and ran the checkpoint on a real
  held-out decision with MPS. The scored run uses CUDA.
- The scoped verifier against `c3e5e74d3` passed 222 tests in 212.336 seconds.
  The targeted diagnostic tests passed in 23.84 seconds. Package boundaries
  passed 51 tests with one skip, and the public API check passed without a
  snapshot change. Both Etude job declarations passed offline admission.
- The local Etude smoke worker could not deliver its unused teacher input.
  A direct tracker smoke successfully logged the table at update 1.
- The 24/8 CPU controls matched all starting decks and seeds. The four-step
  plain run scored 122 roots and took 421.04 seconds. The planted run scored
  123 roots and took 294.01 seconds. Full smoke outputs are
  `/tmp/mtg659-plain-control/scores.json` and `/tmp/mtg659-quench-control/scores.json`.
  These runs establish the end-to-end path and the intervention coverage.
  A larger control run is needed for the positive-control prediction.
- Etude fetch accepts paths relative to `out/`. The first follow-up
  `w160l8-diagnostics@0` used that spelling for an Input and was stopped.
  The stored keys include `out/`. Verified the corrected paths, URIs and
  digests against the frozen run's output membership. The verification
  scope against `18f94451e` passed 218 tests in 27.631 seconds.
- Etude rejected the cheaper Vast on-demand quote above its price ceiling,
  and Lium returned an invalid availability reply. Queued `offline_hand_belief/w384l8-qk@0`
  on `mtg213-vast5090-097` with a USD 4 reservation. Queued
  `offline_hand_belief/w160l8-journal-diagnostics@0` on the same on-demand
  with a USD 2.20 reservation, covering the USD 1.97 quote. The experiment
  cap stays USD 10. Check both through Etude and read their delivered
  `scores.json`. The original scored run's journals are already verified at
  `/tmp/mtg659-vast/{train,held_out}/games.jsonl`.

### QK deck evidence and retry

- The delivered QK training journal reproduces the failure at seed 54,
  decision 58. The original Ran and Shaw is in the graveyard when Watery
  Grasp shuffles its token copy into the library. Deck evidence reads the
  known rank before the shuffle forgets it and observes two copies. The
  token ceases to exist before the next decision, but the lower bound
  remains. Filtering the physical kind at the library evidence read keeps
  the temporary rank facts available to the game.
- Etude refused a resume with the original single-attempt declaration.
  Retrying the original address with a second attempt keeps the frozen
  checkpoint, seed, three-hour job window, USD 4 job cap and USD 10
  experiment cap. Only QK was selected.
- Pass base `96ee03552e763fcd0c96f921948abbb1bb763bf6`. All 23 deck-evidence
  tests passed in 0.07 s after the 6m 45s test build. Rust formatting and
  the public API snapshot check passed. The first package-boundary run used
  the older local extension, which did not emit `artifact_name_rows` from
  the recently synced engine. After a 4m 03s dev rebuild, the failing
  package-boundary check passed in 4.25 s, and seed 54's original journal
  reached the failing position with one known Ran and Shaw and extracted
  16 roots with no capacity overflows. The routed verifier was interrupted
  when the job attempt declaration needed editing.
- Immediate rental admission hit a busy on-demand lock. Etude then accepted
  a QK-only resume of `offline_hand_belief/w384l8-qk@0` at `5eb0df23e`
  on `mtg213-vast5090-097` into the queue.
- The resumed run started on `mtg213-vast5090-097-e768d83fe4f5` and passed
  extraction with 9,436 training and 2,011 held-out roots and zero overflows.
  Its latest log is measuring hand sensitivity. The rental template limit
  was restored to one after allocation. Etude showed approximately USD 8.51
  committed against the USD 10 cap while the run was active.
- The restarted verifier passed in 511.314 s at `76b7cb7ae`, with 2,149
  Rust tests and 218 Python tests. The four hand-history tests passed in
  24.85 s. The public API snapshot is unchanged.

### QK comparison while scoring

- Pass base `e454cbb0d94cef04cfedbdf9067fae6ad8f35e03`. The QK retry
  completed the hand-redraw diagnostic. The report compares logged
  open-mana pass rates and choice changes among admitted redraws. The
  higher pass rate comes with fewer changes to open-mana passes. The
  final artifact is needed for rates conditional on a changed hand and
  the paired NLL contrasts. Both baseline score artifacts were available.
- The report-only verifier preview routes to the integration suite and
  a native build. Deferred that duplicate build to CI. `git diff --check`
  passed and the API snapshot has no branch diff.

### Expanded control

- QK's retry was already fitting when the full planted control was requested.
  Reuse its delivered scores without another QK launch. The existing
  `history_prefix` merges the viewer's earlier and current keyframes with
  strictly earlier opponent observations and choices for the ceiling.
- The frozen split has enough human builds with four or more main-deck
  instants and at least one 4+ mana instant for both seats without repeats.
  There are 3,141 eligible training builds and 402 eligible held-out builds,
  including 1,898 and 231 with Lost Days. Use the expensive-instant subset
  directly, preserving the original validation holdout and deal sampler.

### Instant timing

- Pass base `e9beb029c1d72bb1879a1d792c1f936e9280763c`. The initial timing
  command encountered action and outcome divergence on the current engine.
  A temporary dev build from `f1a3023a3` verified every frozen journal game
  in the four timing samples. The first QK journal and the w160l8 journal
  share this engine. The later QK retry supplies the hand model scores.
- The directed timing test passed in 5.22 s. The first routed verifier
  passed its 219 tests in 29.15 s after a 2m 47s dev build. The experiment
  README changed while it ran, so the verifier withheld the receipt. The
  rerun against the same pass base verified all 219 tests in 64.621 s end
  to end and wrote the receipt.
- Public API check passed and package-boundary tests ran in 32.32 s with
  51 passes and one skip before the local environment was recreated.
  The API snapshot has no branch diff.

### Completed QK score delivery

- Etude verified `scores.json` from `offline_hand_belief/w384l8-qk@0`,
  SHA256 `38afaa00dafefc4fcefeec7de080ae8b377daf61bf0b2b41eb751a0fe5e8f0f6`.
  The retry's held-out journal agrees with w160l8 on the starting decks and
  seed at each of 128 deals. The QK table in the report matches all eight
  delivered rows. The comparison does not open the commit-board gate.
- Etude reported approximately USD 4.75 committed against the USD 10 cap
  after QK finished. Quote the full planted job against the live remaining
  budget once its direct readouts and fixture checks are ready.
- `git diff --check` and the API snapshot diff passed. The QK closeout
  changed report and scratch text. Its integration rerun is deferred to CI.

### Expanded planted control and direct readout

- Pass base `804553a2013756f4f24a58be581cce47935b3945`. Frozen source
  `b350169566f5805ffc78497ad35a86f399635b5b` includes the positive-control
  prediction and cap. Within the frozen splits, 3,141 training and 402
  held-out builds contain four or more instants and one worth four or more
  mana. Lost Days appears in 1,898 and 231 of those builds.
- The reserve checks printed colored and hybrid costs against the floating
  pool and ready printed mana sources. It uses payable costs before a
  target exists, and the native cast and target offers govern the actual
  choices. Timing uses conservative printed-card and board estimates for
  qualifying targets and blockers. Nonland mana abilities with additional
  costs, alternative payments, and payment discounts are outside that
  estimate. The benchmark compares the latest opposing pass in each root's
  delta and uses 64 seeded hand draws per root per learned arm, with exact
  probabilities for one unknown card and for the physical deal.
- Both 4/4 CPU smokes used the same seeds and decks and changed every
  recorded action trace. The plain scored 64 exact roots in 118.54 s and
  the planted scored 60 in 256.54 s, with zero overflows and all probability
  rows finite. The timing replay verified all four games per producer.
  Plain held through 0/1 eligible opponent turns and never cast at end step.
  Planted held through 8/14 and cast two instants at the opponent's end
  step. The artifacts are in `/tmp/mtg659-full-plain-smoke` and
  `/tmp/mtg659-planted-verified-smoke`.
- The scoped verifier passed 227 tests in 25.168 s. The focused timing and
  planted tests passed ten tests in 9.01 s. The public API check passed with
  no snapshot change, and package boundaries passed 51 tests with one skip.
- Etude quoted USD 3.56 for a four-hour Vast RTX 5090 window with
  approximately USD 4.75 already committed. The first launch client was
  interrupted during source preparation, and Etude expired its reservation
  before any run was admitted. Launch `282c4146a94e` admitted
  `offline_hand_belief/planted@0` from `b35016956` on
  `mtg213-vast5090-097-87563c7a5c80` with a USD 4.95 job cap.
  The last observed state was machine setup. Fetch verified evidence when
  it finishes and record Etude's settled cost in the report.
- The initial attempt verified its input and wrote 47 training journals before
  a legal non-instant cast from opposing exile reached the reserve lookup.
  `860c9ba6a` uses the visible cards of both seats. Its directed Azula
  regression passes, and the frozen schedule's seeds 47 through 50 completed
  on the laptop. The original scoped verifier passed 228 tests in 25.669 s.
  The same run address has two allowed attempts and preserves the original
  question, seed, update count, job duration, and USD 4.95 job cap.
- Retry launch `05ebbcad76fb` admitted `860c9ba6a` on
  `mtg213-vast5090-097-e96fb7f905d9`. The second attempt started from zero
  because the first produced no fitted model.

### Scored planted control

- Pass base `d23ac3ea4e5a181d36fc23e8e56636fdff162a84`. The retry succeeded
  at 2,000 updates per arm. Etude verified the score file and both journals
  by digest. The artifacts in `/tmp/mtg659-planted-scored` match the 600/128
  split, seed schedule, enriched pools, and declared arms. The journal and
  score checks plus replay of all 128 held-out games took about 162 seconds.
- `136548f85` records the full-scale results and the board decision. The
  planted game-specific gain is clearest overall. The open-mana contrast
  with keyframes remains inconclusive, and both learned log-versus-shuffle
  intervals still span zero. The plain weak-tell comparison has smoke
  coverage.
- Also checked the two frozen predictions, eight NLL rows, 15 hand-event
  rows, two new timing rows, and `git diff --check`. The scoped verifier
  selects an integration build for the report path. That build and its
  tests go to CI for this prose-only pass. The prior code pass passed 228
  scoped tests in 25.669 seconds.

# Built-branch concept review (`b18cfd5b0`), answered headless (2026-12-02)

- Q1 → 1a: drop `HandTrajectoryRoot.viewer`/`step`; join on `decision_index`
  only. Alternative 1b keeps `step: int | None` and always records `viewer`.
- Q2 → 2a: keep `LogSource` in `manabot/` for PR 3; f3 deferred. Alternative
  2b moves log sources into the experiment file.

### Concept-review cleanup verification

- Pass base `d51eb5c2222a264c9c9a36d8afeb0384ef7550bf`. The scoped
  verifier built the dev extension and passed 224 tests in 50.956 seconds.
- The focused history, planted-control and package-boundary checks passed
  67 tests in 58.62 seconds. The MLX choice-inspection test skipped because
  this environment lacks MLX. Public API and Ruff checks passed.
- A planted CPU smoke played two training and two held-out games with
  one fit step per arm, including the privileged ceiling. It scored all
  32 held-out roots exactly with zero capacity overflows and wrote finite
  scores and instant readouts in 68.15 seconds. The report uses the frozen
  scored runs.

### Compression and the privileged control

- The compression treats the frozen arm inputs and score definitions as the
  behavior to preserve. Before a new privileged run, convert focused card
  and named-card registry keys to one-based policy definition IDs and test
  the join. The first held-out game of the two-game planted smoke shows the
  mismatch at decision 2. Playing Island records 674 for a lookup expecting
  675. The report now qualifies the chosen-action signal.
- The four-arm CPU smoke regenerated both planted journals byte-for-byte
  (two train and two held-out games, seed 0). With one optimizer step per
  arm, all 32 held-out roots, training losses, slice scores, paired
  intervals and instant probabilities matched the saved smoke exactly.
  The focused Python checks passed 33 tests and skipped six.

### Publication check

- The recorded Island choice exposed a zero-based definition ID where the
  model expects one-based IDs. The regression failed before the conversion.
  The repaired ceiling scored all 60 held-out roots in a one-step replay
  smoke with zero overflows. The priced runs stay frozen and the report
  identifies the limitation on the earlier privileged scores.
- All eight printed likelihood rows for each of w160l8, QK and the planted
  control match their saved `scores.json` values at the reported precision.
  The documented heuristic smoke artifact has 371 training and 122 held-out
  roots, zero overflows and finite scores.
