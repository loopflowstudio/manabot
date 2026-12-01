# MTG-558 (PR 1 of 4): Viewer-Safe Public Fact Log, Commit-Time Snapshots, and Object-Role Bindings

> Parallel review notes (`scratch/paradigm-*.md`, `scratch/review-rmt-*.md`) are active reference documents — do not modify or delete them.

## Post-Review Architecture (Astra + Fable + Concept Review, 2026-12-01)

This plan merges the `concept-review` (`26658da3d`) fact-log architecture with the post-review findings from [review-rmt-fable.md](review-rmt-fable.md) and [review-rmt-astra.md](review-rmt-astra.md):

1. **Record immutable public rules facts, not dispatched `Action`s.** Source the log from `Game::emit` (`managym/src/flow/zones.rs:588`) plus both `on_pass` callers (`flow/action.rs:1529`, `flow/tick.rs:629`) and rules-site hooks (`Activated`, `CostPaid` / tapped payment sources, `Kept`, `Mulliganed`, `NoAttack`, `NoBlock`, `ModesChosen`). Shared Roots emits one `Searched` fact whether 0 or N actions dispatched. Audit all **20** Rust `Action` variants in `managym/src/agent/action.rs` (not 18) to prove zero public outcomes are dropped and zero private substeps leave a trace.
2. **Cursor = `fact.id` (`u32`).** Facts are strictly immutable and append-only; a viewer slice is `[last_decision_cursor[v], len)`. Drops mutable `PassRun` cursor bugs and staged-cast cancel state (`rollback_snapshot()` restores log length cleanly). One `last_decision_cursor: [u32; 2]` on `Game` (no `last_exchange_cursor` on `Game`; any exchange window is derived in the reader).
3. **True allowlisted `Observation::public(game)` in absolute seats (NEVER stripped `Observation::for_player`).** `for_player` carries `known_hand`, library-top knowledge, viewer face-down identities, `hidden_card_alias`, closed deck/sideboard counts, and prompt continuations. `Observation::public(game)` builds an explicit allowlist of strictly common-knowledge state in absolute seats (both hands empty with sizes kept, libraries hidden with sizes kept, face-down permanents showing public face to everyone including controller, zero `ActionSpace`/focus/prompts/continuation, zero `recent_events`/`policy_history`/`decision_memory`, zero closed `decklists` rows). Rebase to viewer perspective only at export/admission time. Store packed live rows only (never full ~482-slot padded frontier slots).
4. **Commit-time snapshots + `step_roles` + `step_header` in the Rust grouping reader.**
   - Store cut `PublicObservation` boards in `Arc`-chunked `boards` (cutting a new board when public state changes, never per pass on an unchanged board).
   - The Rust grouping reader derives the 6 consolidated group families (`PlayLand`, `CastOrActivate`, `DeclareAttackers`, `DeclareBlockers`, `ResolveChoice`, `PassRun`) over `[since, len)` so Torch and MLX read one identical grouping.
   - **Commit-time board for actions:** each non-pass group attaches the **commit-time `PublicObservation`** (after the action/costs commit, before resolution — e.g. CR 601.2i `SpellCast` with spell on stack, targets on stack, paying lands tapped, remaining open mana visibly untapped; declarations complete with attack/block edges; land on battlefield). For `PassRun`, before and after are identical.
   - **Object-role bindings (`step_roles[R, 3]`, `R ≤ 32`):** one-based public object row joins `(object_row_ref, role, ordinal)` with roles `Subject`, `Target`, `Paid`, `Attacker`, `Blocker`, `Blocked`, `CostRemoved` (where `CostRemoved` carries a definition ref when a cost object left the board, e.g. sacrificed Treasure). With `Paid` tags on the commit board, *"tapped Blue instead of Red"* is directly legible and pre-payment mana (`untapped_after ∪ Paid`) is losslessly recoverable. Manual payment and `automatic_payment_action` producing the same public spend MUST emit identical `Paid` tags.
   - **Step header (`step_header`):** `kind(6)`, `actor_seat`, `passers_bitmask`, `first_step`, `last_step`, `turn`, `amount` (X, scry looked/bottomed, surveil gy, mulligan count), `flags`.
   - **`PassRun` grouping rule:** both passers share one `PassRun` entry (via `passers_bitmask` + ordered `(step, actor)` descriptors), splitting **only** on explicit public board/stack/combat changes or turn boundary (turn boundary closes a run so `lands_played == 0` missed land drops are guaranteed legible). Pass 2: a pass on the board a commitment group already carries joins that group (review finding 1). Never use private/internal `Revisions` counters as split keys.
5. **Keep legacy `DecisionLog` / `MemoryStore` / `policy_history` untouched on `0.Y.x`.** Keeps `tests/public_api.json` and `managym/__init__.pyi` 100% patch-clean; all new hooks stay internal via `setattr` on `managym._managym`. Legacy deletion happens together at `0.(Y+1).0`.

## Native Design (PR 1)

```rust
pub struct PublicFact {
    pub id: u32,              // monotonic cursor unit, never reused
    pub board_before: u32,    // index into boards before this fact
    pub board_after: u32,     // index into boards at commit (reuses board_before for passes)
    pub kind: PublicFactKind, // exhaustive over GameEvent + Passed, Activated,
                              // CostPaid, Kept, Mulliganed, NoAttack, NoBlock, ModesChosen
}

pub struct PublicStepLog {
    facts: Arc-chunked Vec<PublicFact>,
    boards: Arc-chunked Vec<PublicObservation>,
}
```

- One exhaustive classifier (`managym/src/agent/public_steps.rs`) over `GameEvent`, no wildcard: each event is emitted publicly, emitted with hidden identity withheld (`CardDrawn`, hidden-zone moves as counts), or classified non-public (`emit_trigger_event` stays out).
- Facts not carried by `GameEvent` emit at their rules sites: `Passed` (both `on_pass` callers), `Activated` (`flow/decision.rs:1644`), `CostPaid` (tapped payment sources / consumed costs, identical across manual and auto-tapper), `Kept`/`Mulliganed` (`flow/opening.rs`), `NoAttack`, `NoBlock`, `ModesChosen`.
- Opt-in (`public_steps_enabled: bool`, default `false`), zero overhead when off (`bench_steps` and Engine Budget digests must not move).
- `rollback_snapshot()` restores `facts` / `boards` lengths and `last_decision_cursor` (a cast cancelled mid-payment must equal one never started). Default `Game::clone()` disables recording; provide an explicit internal `fork_with_public_steps()` (or flag) that shares existing `Arc` chunks copy-on-write without mutating parent history.
- Pass-run boundaries compare material public positions. `clear_mana_pools`
  can change a position at a step boundary without emitting an event. An
  assertion that requires an intervening fact for every material change would
  also require a rules-site fact for mana expiry.
- Internal Python export via `setattr` on `managym._managym` only: export a `[since, len)` slice as viewer-rebased packed `ObservationBatch` boards + `step_header` + ragged `step_roles` + raw facts. Never archive packed snapshots as frozen evidence (regenerate from seed-and-action replays).

## Full 4-PR Roadmap (Context Only — PR 1 Builds Native Stream + Census + Leak Fix)

- **PR 1 (`MTG-558`, this checkout):** Native `PublicStepLog` + `Observation::public(game)` + commit-time grouping reader with `step_roles` & `step_header` + adversarial invariance & positive-control tests + TLA census + sibling `PublicEventLog` leak fix (`ee375a617`, done) + `docs/belief-and-memory.md` Track 2 update.
- **PR 2 (follow-up Task):** Offline Torch `OpponentHandPredictor` (`none` vs. `delta` vs. `full → K` on **strong `w160l8` self-play journals** + heuristic control), comparing 4 action-conditioned queries over raw public object embeddings vs. Factored `w64l2` `ObjectEncoder` (with role-tag scatter-add + action token → 4 learned queries). **Kill gate:** judged on decisive tactical slices (open-mana responses, suspicious combat, missed land drops, explaining-away) + global NLL.
- **PR 3 (follow-up Task):** `latent_plus_delta` (`SlotGRU` → `K=4` slots `Z`, seat-neutral per game, every-step both-seat BPTT) recovering `full − none` at $O(1)$ per step, plus frozen belief deployment at search roots (`Z_root` cache) and MLX parity.
- **PR 4 (follow-up Task):** Detached frozen `Z` into `ActorCritic` (A/B **append with zero-init + `-4` attention bias** vs. **head-only cross-attention**, 100% row-shuffled PPO, fixed full-loop wall timing including `hand_prediction_fit`, ≤ 1.3–1.5× s/update target), then EMA co-training. Legacy `DecisionLog` / `MemoryStore` / `policy_history` deleted together at `0.(Y+1).0`.

## Done in This Checkout

- `ee375a617` — `PublicEventLog` stops recording passes (belief regression test, Track 2 doc note).
- `d60073412`, `1819a4c9a`, `e5b4026ee`, `c5b97f5d8`, `f32a90d33` — native absolute-seat boards, opt-in journal on both pass paths, six group families, commit/payment roles, exhaustive event classification, private v11 packed export, special actions, resolution payments, positive controls; 26 focused native stream tests passed at `f32a90d33`.
- `6b13eb8a7` — census (`scratch/public_step_census.py`) and Engine Budget digests below.
- `cdc5c33c0` — concept review of the built stream (`scratch/concept-review.html`).

## Concept Review of the Built Stream (`cdc5c33c0`) — decisions taken headless

The review found the record right and the reading wrong: boards are cut at
every fact (367/game, only 216.5 read by a group), and a pass on the board of
the commitment it answers becomes its own `PassRun` (109.5 of 205.5 per
game). Each question below took the review's recommended answer; all are
reversible while the export is private. **Marked for ship-review.**

1. **Pass joins the group already carrying its board (1a).** Drop the
   `prior.kind == PassRun` condition in `groups_since`; non-pass groups fill
   `passers` and pass descriptors. Measured on the census: 340 → 230.5
   median, 665.7 → 471.6 p99 groups (max 527 vs 512 budget, one game in 64).
   This reads Jack Heart's lock "both passers share one PassRun entry"
   as still holding: passers still share one entry, which is now the
   commitment's group. Alternative passed over: raise the budget to 340/666,
   which prices every later PR for repeated boards.
2. **Cut boards only at commitments (before and at commit) and passes (2a).**
   Consequence facts keep order and content but own no board; a commitment
   captures its before board at its start (payments already do via
   `start_public_payment`; land plays and declarations must too). Then try
   removing the two guards it made necessary — the dangling-effect filter in
   `shared_effects.rs` (`f32a90d33`) and `conceals_exiled` read from
   `Observation::public` (`observation.rs:1218`). If a guard is still needed
   at a decision-boundary cut, the defect is in the viewer observation too
   and is fixed at that shared authority. The `f32a90d33` departure fixture
   asserts the fact and the next cut instead of a board at the move.
3. **Choice gets its own header column (3a).** Add a `choice` column and a
   second amount column (bottomed / milled) instead of packing them into
   `flags`; family `ResolveChoice` → `Choice`; `TriggerPlaced` moves to the
   stack family (cast/activate/trigger placement), where its roles match.
4. **Public reveal becomes a `Choice` (`Revealed`) group (4a)** with the
   definition in the existing definition column, so "revealed a Lesson and
   took it" reaches the packed reading. Other consequences show on the next
   board.
5. **Rename before PR 2 reads keys (5a).** `PublicSteps` → `PublicFactLog`,
   module `public_steps.rs` → `public_facts.rs`, `step_header/roles/positions`
   → `group_header/roles/positions`, `PublicStepSlice` → `PublicGroupSlice`,
   hooks `_enable_public_facts` / `_public_groups`; census and tests follow.
6. **Export which groups are closed (assumed rule).** Grouping depends on
   where a slice ends; for `latent_plus_delta` the latent consumes only
   groups a later fact has closed and the open tail is the delta. Export a
   per-group `closed` flag. Open for PR 3 to confirm.

Kept as built: `Observation::public` reusing viewer builders with
`viewer: None` (review: drop).

## Next Pass (pass 2) — reading matches positions

Deliver findings 1–6 in one pass over `public_steps.rs` (renamed), the
export in `python/observation_batch.rs`, `tests/belief/test_public_steps.py`
and the native stream tests; then rerun the census. Done when: the 26+
native stream tests pass in debug, the two guards are removed or justified at
the viewer authority, capture-off `bench_steps`/`bench_search` digests still
match baseline, and the census reports groups/boards per game. It will teach
whether 230/472 holds once boards are cut only at commitments, and what
capture-on cost per step drops to.

## PR 1 Verification

The [census](public_step_census.py) replayed all 16 frozen `tla_frontier`
deals with two seeded uniform legal-action runs in each deck seating and
open decklists. All 64 games finished within the 2,000-step cap. Action
traces and final native state digests matched with capture on and off, in
all 64 games and in the seed-14 fixture. The release build packed every
referenced board. Every exported step role had a nonzero join.

**The group-count budget failed.** The 64 frontier games produced 340
median and 665.7 p99 groups, against targets of 250 and 512. Pass runs
accounted for 205.5 median groups. The 600-step curated fixture separately
reached 723 groups. Carry the measured sequence lengths into review before
using the original context-size assumptions for the offline predictor.

| Export metric | Frontier median | p90 | p99 | Maximum | Curated seed 14 |
|---|---:|---:|---:|---:|---:|
| External steps | 186 | 317.9 | 423.9 | 434 | 600 |
| Raw facts | 1,089.5 | 1,510.1 | 1,955.9 | 1,988 | 2,263 |
| Distinct board IDs | 367 | 566.6 | 787.8 | 813 | 958 |
| Total groups | 340 | 481 | 665.7 | 735 | 723 |
| PlayLand | 17 | 25 | 28.5 | 31 | 24 |
| CastOrActivate | 37 | 70.7 | 126.1 | 162 | 106 |
| DeclareAttackers | 27 | 35 | 42 | 42 | 44 |
| DeclareBlockers | 27 | 35 | 42 | 42 | 44 |
| ResolveChoice | 22 | 36.7 | 47.9 | 51 | 97 |
| PassRun | 205.5 | 282.7 | 391.2 | 424 | 408 |
| Pass descriptors | 656 | 870.1 | 1,143.9 | 1,217 | 1,226 |
| Step roles | 235 | 367.6 | 524.2 | 528 | 614 |
| Widest role group | 8 | 10 | 12.7 | 14 | 6 |
| Packed board bytes/game | 1,848,034 | 3,337,034 | 5,550,200 | 6,269,298 | 5,957,898 |
| Packed board bytes/step | 9,721 | 11,167 | 13,073 | 14,445 | 9,930 |
| Capture off, µs/step | 323.2 | 1,195.6 | 1,870.7 | 2,106.9 | 1,166.0 |
| Capture on, µs/step | 1,208.5 | 1,934.5 | 3,011.8 | 3,460.1 | 1,350.7 |
| Full export, µs per played step | 374.1 | 1,397.7 | 2,127.9 | 2,336.1 | 914.6 |
| Capture plus export overhead, µs/step | 1,436.6 | 2,873.4 | 3,936.3 | 5,301.7 | 1,099.2 |

Packed sizes include live board table values and offsets. Timings are local
scalar Python calls on a shared M4 Max. Full export includes grouping,
rebasing, packing and building the raw fact payload. The overhead row uses
the paired elapsed-time difference plus export time, divided by the number
of played steps. The curated run retained legacy decision memory in both arms.

The stock 512-game `bench_steps` workload on `c5b97f5d8` finished 119,453
steps in both release runs on an Apple M4 Max. Capture off took 3.324 s
(35,939 steps/s). Capture on took 7.749 s (15,415 steps/s), about 37 µs more
per step. Both digests matched `managym/perf/baseline.json` at
`9897414478134187774`. The capture-on arm used a temporary fixture hook
after reset. These are local timings, with the CI performance comparison
left to Engine Budget.
The three capture-off `bench_search` digests on `c5b97f5d8` also matched
the baseline
(seeds 1–3: `16432375288198849020`, `12945150739141146268`,
`200128212830785895`).

### Native Action audit

| Native action | Public outcome or private substep |
|---|---|
| `ChooseTrigger` | `AbilityTriggered` yields a `TriggerPlaced` group with stack subject and targets. |
| `PlayLand` | The tagged land's arrival binds the one land play after entry replacements. Uncharted Haven's chosen color and tapped state are present on its commit board. |
| `CastSpell` | `SpellCast` binds the stack spell, targets and cost after payment. |
| `ActivateAbility` | Stack activation carries the source and targets. Priority mana choice records completed production, including the selected pool. A sacrificed priority source uses a `CostRemoved` join to the before board. |
| `ActivateCardAbility` | Stack activation and publicly visible costs. Cycling exposes its discarded source; an activation whose source stays in hand exposes none of the source coordinates or catalog metadata. |
| `Foretell` | Commits exile count and payment roles; two hidden cards produce identical raw facts and packed rows. |
| `TurnFaceUp` | One special-action group binds the now-visible permanent and payment roles. |
| `PassPriority` | Both engine paths call the shared pass rules hook. |
| `DeclareAttacker` | Complete attack/defender pairs, including an empty declaration. |
| `DeclareBlocker` | Complete blocker/blocked pairs, including an empty declaration. |
| `ChooseTarget` | Cast, activation or trigger placement owns announcement targets. Resolution retargets bind final targets at publication. |
| `ScryCard` | A completed scry gives counts. Ordering and selections are private. |
| `LearnTakeLesson` | Public reveal gives the printing. The sideboard offer set is private. |
| `LearnDiscard` | Committed discard and draw carry their respective visibility. |
| `SelectCard` | Search and surveil have operation facts. Revealed selections emit a public reveal or move; combat, counters, temporary effects and payments carry their committed outcomes. Private selection, bottoming and reordering carry no card identity. |
| `Decline` | Public outcomes come from the enclosing rule, including empty search and combat. A declinable private offer carries no independent fact. |
| `PayCost` | Announced spends bind through the operation. Resolution payments bind their receipt and scoped taps; previously floated mana remains attribution. |
| `ChooseMode` | Opening choices and selected spell/trigger modes are public. Fixed public resolution menus record the rules ordinal. Naming records only the final vocabulary row. Dynamic menus use the committed effects, and entry choices use the arriving permanent's row. |
| `WaterbendTap` | Announced and resolution payments bind actual tap transitions. |
| `TapForMana` | Fixed and modal priority production commit after output. Announced payment taps join the operation. |

## Contract Checks

- All 26 focused public-stream tests passed in the debug profile (at `f32a90d33`; rerun after pass 2).
- The rebuilt CPython 3.13 extension matched the public API snapshot.
  The packed export, belief, public API and pinned pilot tests had 24
  passes across the run and the API subprocess retry. Two MLX checks
  skipped because `mlx.core` was unavailable. The first API test subprocess
  received SIGTERM after the direct API check passed. Its isolated retry passed.

## Deferred Findings

- **Typed Python reader** for the packed groups (named columns, one dataclass per slice; today a dict of positional tuples) — PR 2's first slice. It also meets: enabling capture after reset silently starts mid-game with no marker; no vector path (PR 3's).
- **PR message wording:** the title's "fix decision_memory viewer-safety leak" is documented and bypassed, not fixed, per the patch-clean lock.
- **`land_play` duplicates `PresentationSink.land_play`**; one tag on the move could serve both. Not required here.

- **Academy pass line is dispatch-dependent** (`presentation_passed` fires only on dispatched `PassPriority`) — separate bug Task.
- **Decision-memory pass leak** stays untouched on `0.Y.x` per patch-clean lock; deleted at `0.(Y+1).0`.
- **Readers onto the fact log** (`policy_history`, `PresentationSink`, `PublicEventLog`, `DecisionLog` deletion) — one Task per reader after PR 2 settles the vocabulary.
