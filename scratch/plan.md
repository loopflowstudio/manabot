# MTG-558 (PR 1 of 4): Viewer-Safe Public Fact Log, Commit-Time Snapshots, and Object-Role Bindings

> Parallel review notes (`scratch/paradigm-*.md`, `scratch/review-rmt-*.md`) are active reference documents — do not modify or delete them.

## Post-Review Architecture (Astra + Fable + Concept Review, 2026-12-01)

This plan merges the `concept-review` (`26658da3d`) fact-log architecture with the post-review findings from [review-rmt-fable.md](review-rmt-fable.md) and [review-rmt-astra.md](review-rmt-astra.md):

1. **Record immutable public rules facts, not dispatched `Action`s.** Source the log from `Game::emit` (`managym/src/flow/zones.rs:588`) plus both `on_pass` callers (`flow/action.rs:1529`, `flow/tick.rs:629`) and rules-site hooks (`Activated`, `CostPaid` / tapped payment sources, `Kept`, `Mulliganed`, `NoAttack`, `NoBlock`, `ModesChosen`). Shared Roots emits one `Searched` fact whether 0 or N actions dispatched. Audit all **20** Rust `Action` variants in `managym/src/agent/action.rs` (not 18) to prove zero public outcomes are dropped and zero private substeps leave a trace.
2. **Cursor = `fact.id` (`u32`).** Facts are strictly immutable and append-only; a viewer slice is `[last_decision_cursor[v], len)`. Drops mutable `PassRun` cursor bugs and staged-cast cancel state (`rollback_snapshot()` restores log length cleanly). One `last_decision_cursor: [u32; 2]` on `Game` (no `last_exchange_cursor` on `Game`; any exchange window is derived in the reader).
3. **True allowlisted `Observation::public(game)` in absolute seats (NEVER stripped `Observation::for_player`).** `for_player` carries `known_hand`, library-top knowledge, viewer face-down identities, `hidden_card_alias`, closed deck/sideboard counts, and prompt continuations. `Observation::public(game)` builds an explicit allowlist of strictly common-knowledge state in absolute seats (both hands empty with sizes kept, libraries hidden with sizes kept, face-down permanents showing public face to everyone including controller, zero `ActionSpace`/focus/prompts/continuation, zero `recent_events`/`policy_history`/`decision_memory`, zero closed `decklists` rows). Rebase to viewer perspective only at export/admission time. Store packed live rows only (never full ~482-slot padded frontier slots).
4. **Commit-time snapshots + `group_roles` + `group_header` in the Rust grouping reader.**
   - Store `PublicBoard` checkpoints in `Arc`-chunked `boards`. Capture before and at commitments and on priority passes. Reuse the latest board when material public state matches.
   - The Rust grouping reader derives the 6 consolidated group families (`PlayLand`, `Stack`, `DeclareAttackers`, `DeclareBlockers`, `Choice`, `PassRun`) over `[since, len)` so Torch and MLX read one identical grouping.
   - **Commit-time board for actions:** each non-pass group attaches the **commit-time `PublicObservation`** (after the action/costs commit, before resolution — e.g. CR 601.2i `SpellCast` with spell on stack, targets on stack, paying lands tapped, remaining open mana visibly untapped; declarations complete with attack/block edges; land on battlefield). For `PassRun`, before and after are identical.
   - **Object-role bindings (`group_roles[R, 3]`, `R ≤ 32`):** one-based public object row joins `(object_row_ref, role, ordinal)` with roles `Subject`, `Target`, `Paid`, `Attacker`, `Blocker`, `Blocked`, `CostRemoved` (where `CostRemoved` carries a definition ref when a cost object left the board, e.g. sacrificed Treasure). With `Paid` tags on the commit board, *"tapped Blue instead of Red"* is directly legible and pre-payment mana (`untapped_after ∪ Paid`) is losslessly recoverable. Manual payment and `automatic_payment_action` producing the same public spend MUST emit identical `Paid` tags.
   - **Group header (`group_header`):** `kind(6)`, `actor_seat`, `passers_bitmask`, `first_step`, `last_step`, `turn`, `choice`, `amount`, `amount2`, `definition`, `closed`.
   - **`PassRun` grouping rule:** passes join the preceding open group on the same board, including a commitment group. The bitmask and ordered `(step, actor)` descriptors preserve both passers. A different board starts a pass run. A turn boundary closes the tail so `lands_played == 0` remains legible.
5. **Keep legacy `DecisionLog` / `MemoryStore` / `policy_history` untouched on `0.Y.x`.** Keeps `tests/public_api.json` and `managym/__init__.pyi` 100% patch-clean; all new hooks stay internal via `setattr` on `managym._managym`. Legacy deletion happens together at `0.(Y+1).0`.

## Native Design (PR 1)

```rust
pub struct PublicFact {
    pub id: u32,              // monotonic cursor unit, never reused
    pub boards: Option<PublicFactBoards>, // before and commit IDs for grouped facts
    pub kind: PublicFactKind, // exhaustive over GameEvent + Passed, Activated,
                              // CostPaid, Kept, Mulliganed, NoAttack, NoBlock, ModesChosen
}

pub struct PublicFactLog {
    facts: Journal<PublicFact>,
    boards: Journal<Arc<PublicBoard>>,
}
```

- One exhaustive classifier (`managym/src/agent/public_facts.rs`) over `GameEvent`, no wildcard: each event is emitted publicly, emitted with hidden identity withheld (`CardDrawn`, hidden-zone moves as counts), or classified non-public (`emit_trigger_event` stays out).
- Facts not carried by `GameEvent` emit at their rules sites: `Passed` (both `on_pass` callers), `Activated` (`flow/decision.rs:1644`), `CostPaid` (tapped payment sources / consumed costs, identical across manual and auto-tapper), `Kept`/`Mulliganed` (`flow/opening.rs`), `NoAttack`, `NoBlock`, `ModesChosen`.
- Opt-in (`Option<Box<PublicFactLog>>`, default `None`), zero overhead when off (`bench_steps` and Engine Budget digests must not move).
- `rollback_snapshot()` restores `facts` / `boards` lengths and `last_decision_cursor` (a cast cancelled mid-payment must equal one never started). Default `Game::clone()` disables recording. Internal `fork_with_public_facts()` shares existing `Arc` chunks copy-on-write.
- Pass-run boundaries compare material public positions. `clear_mana_pools`
  can change a position at a step boundary without emitting an event. An
  assertion that requires an intervening fact for every material change would
  also require a rules-site fact for mana expiry.
- Internal Python export via `setattr` on `managym._managym` only: export a `[since, len)` slice as viewer-rebased packed `ObservationBatch` boards + `group_header` + ragged `group_roles` + raw facts. Never archive packed snapshots as frozen evidence (regenerate from seed-and-action replays).

## Full 4-PR Roadmap (Context Only — PR 1 Builds Native Stream + Census + Leak Fix)

- **PR 1 (`MTG-558`, this checkout):** Native `PublicFactLog` + `Observation::public(game)` + commit-time grouping reader with `group_roles` & `group_header` + adversarial invariance & positive-control tests + TLA census + sibling `PublicEventLog` leak fix (`ee375a617`, done) + `docs/belief-and-memory.md` Track 2 update.
- **PR 2 (follow-up Task):** Offline Torch `OpponentHandPredictor` (`none` vs. `delta` vs. `full → K` on **strong `w160l8` self-play journals** + heuristic control), comparing 4 action-conditioned queries over raw public object embeddings vs. Factored `w64l2` `ObjectEncoder` (with role-tag scatter-add + action token → 4 learned queries). **Kill gate:** judged on decisive tactical slices (open-mana responses, suspicious combat, missed land drops, explaining-away) + global NLL.
- **PR 3 (follow-up Task):** `latent_plus_delta` (`SlotGRU` → `K=4` slots `Z`, seat-neutral per game, every-step both-seat BPTT) recovering `full − none` at $O(1)$ per step, plus frozen belief deployment at search roots (`Z_root` cache) and MLX parity.
- **PR 4 (follow-up Task):** Detached frozen `Z` into `ActorCritic` (A/B **append with zero-init + `-4` attention bias** vs. **head-only cross-attention**, 100% row-shuffled PPO, fixed full-loop wall timing including `hand_prediction_fit`, ≤ 1.3–1.5× s/update target), then EMA co-training. Legacy `DecisionLog` / `MemoryStore` / `policy_history` deleted together at `0.(Y+1).0`.

## Done in This Checkout

- `ee375a617` — `PublicEventLog` stops recording passes (belief regression test, Track 2 doc note).
- `d60073412`, `1819a4c9a`, `e5b4026ee`, `c5b97f5d8`, `f32a90d33` — native absolute-seat boards, opt-in journal on both pass paths, six group families, commit/payment roles, exhaustive event classification, private v11 packed export, special actions, resolution payments, positive controls; 26 focused native stream tests passed at `f32a90d33`.
- `6b13eb8a7` — census (`scratch/public_step_census.py`) and Engine Budget digests below.
- `cdc5c33c0` — concept review of the built stream (`scratch/concept-review.html`).
- `bc1fb85e2` — commitment boards, shared pass groups, explicit choice columns, reveal groups, and group closure.

## Concept reviews

- `cdc5c33c0` review: all five recommendations built in `bc1fb85e2` (pass
  joins its commitment's group; boards cut only before/at commitments and at
  passes, both mid-resolution guards removed; `choice` + `amount2` columns;
  reveal is a `Choice` group; `PublicFactLog`/`group_*` names). Marked for
  ship-review: the reading of the lock "both passers share one PassRun entry"
  as satisfied by the commitment's group carrying the passers (alternative
  passed over: raise the budget to 340/666).
- `587fed994` review (fresh): the past lines up; the **present** does not.
  Because consequences cut no board, a read after a resolution ends on a
  board with the spell still on the stack, and a finished game never shows its
  final position: on three seeded games played to lethal, the last board was
  the blockers' commit board, the tail `DeclareBlockers` group stayed
  `closed=False`, and `PublicBoard.winner` / exported `won` can never be set.
  Decisions taken headless (reversible while the export is private; **marked
  for ship-review**):
  1. **1a — a read ends on "now".** `_public_groups` builds the current
     `Observation::public(game)`, appends it to the log only when
     `same_pass_position` differs from the last cut board, and exports its
     row under a separate key (no `board_ids` entry or a sentinel, so two
     reads cannot be joined on it). A finished game marks its tail group
     closed. Passed over: a game-end fact (fixes only the end), cutting a
     board at every published decision (forced decisions and trigger
     placement are exceptions), deleting `winner` (a seat-neutral reader has
     no viewer observation to fall back on).
  2. **2a — `PublicFactKind::TriggerPlaced { actor, ability }`** beside
     `SpellCast`/`Activated`; `TriggerPlaced` leaves `PublicChoice`; the stack
     family follows the fact kind; the `choice` column is zero on every stack
     group. `Revealed` stays as is.
  3. Question 3 (delta = open tail vs. "since I last acted") stays open for
     PR 3; `last_decision_cursor` kept until then. Five in-flight markers on
     `PublicFactLog`: no change.

## Next pass (pass 3): the present and trigger placement

Deliver in one pass, in `managym/src/agent/public_facts.rs`, the Python
hook in `managym/src/python/observation_batch.rs`, `tests/belief/test_public_facts.py`
and the census script:

- "now" board on every read and closed tail at game over (1a above).
- Test: a lethal combat read (whole game, `since=0`) ends on a board with the
  game over and the right `won` for each viewer, and the tail group is
  `closed`; a read after a resolution shows the resolved permanent, not the
  spell on the stack; capture-off digests unchanged.
- `TriggerPlaced` fact kind (2a); renumber `PublicChoice`; update the
  exported-id test and census family counts.
- Re-run the focused native/python stream tests in debug and the census
  (group counts should not move; one extra exported board per read).
- Docs: if `docs/belief-and-memory.md` Track 2 describes the slice's
  boards, add the "now" row and the closed tail.

What it teaches: whether the stream is complete enough for PR 2 to replay
whole games offline with a correct final position. After it, the remaining
work is the release check (ship-review), not another concept pass.

## PR 1 Verification

The [census](public_fact_census.py) replayed the 16 frozen
`tla_frontier` deals with two seeded uniform legal-action runs in each
deck seating and open decklists. All 64 games finished within the
2,000-step cap. Capture-on and capture-off runs matched action traces
and final native digests on all 64 games and the curated seed-14 fixture.
The release reader packed every referenced board. Every role had a live join.

The initial census at `6b13eb8a7` measured 340 median and 665.7 p99 groups.
The revised reader measured 231.5 and 472.56, meeting the 250 and 512
targets. Deal 21591008, leg 0, reached 528 groups. Median stored boards fell
from 367 to 219. The curated fixture fell from 723 to 502 groups and from
958 to 500 boards. The script reports group and board counts for each
frontier deal and leg in `frontier_counts`.

| Export metric | Frontier median | p90 | p99 | Maximum | Curated seed 14 |
|---|---:|---:|---:|---:|---:|
| External steps | 186 | 317.9 | 423.92 | 434 | 600 |
| Raw facts | 1,089.5 | 1,510.1 | 1,955.87 | 1,988 | 2,263 |
| Stored and exported boards | 219 | 334 | 483.48 | 549 | 500 |
| Total groups | 231.5 | 333.4 | 472.56 | 528 | 502 |
| PlayLand | 17 | 25 | 28.48 | 31 | 24 |
| Stack | 53 | 100.2 | 153.31 | 193 | 172 |
| DeclareAttackers | 27 | 35 | 42 | 42 | 44 |
| DeclareBlockers | 27 | 35 | 42 | 42 | 44 |
| Choice | 7 | 11 | 14.37 | 15 | 36 |
| PassRun | 96.5 | 138.6 | 197.1 | 216 | 182 |
| Pass descriptors | 656 | 870.1 | 1,143.92 | 1,217 | 1,226 |
| Group roles | 235 | 367.6 | 524.22 | 528 | 614 |
| Widest role group | 8 | 10 | 12.74 | 14 | 6 |
| Packed board bytes/game | 1,051,864 | 1,913,758 | 3,379,052 | 4,254,104 | 2,977,276 |
| Packed board bytes/step | 5,496 | 6,221 | 7,945 | 9,802 | 4,962 |
| Capture off, µs/step | 142.2 | 866.5 | 1,173.3 | 1,179.1 | 613.2 |
| Capture on, µs/step | 859.8 | 1,588.0 | 2,231.2 | 2,293.4 | 645.5 |
| Full export, µs per played step | 79.4 | 493.0 | 1,133.3 | 1,675.4 | 44.9 |
| Capture plus export overhead, µs/step | 665.0 | 1,607.8 | 2,495.6 | 2,710.8 | 77.2 |

Packed sizes include live table values and offsets. Timings are local
scalar Python calls on a shared M4 Max. Export includes grouping,
rebasing, packing, and building the raw fact payload. The overhead row
uses the paired elapsed-time difference plus export time, divided by the
number of played steps. Both curated runs retained legacy decision memory.

The stock release benchmarks on `bc1fb85e2` matched all four
capture-off digests in `managym/perf/baseline.json`. `bench_steps`
finished 512 games and 119,453 steps with digest `9897414478134187774`.
The `bench_search` digests for seeds 1–3 were `16432375288198849020`,
`12945150739141146268`, and `200128212830785895`. Engine Budget runs the
paired throughput check in CI. The earlier capture-on native step
measurement is recorded at `6b13eb8a7`.

### Native Action audit

| Native action | Public outcome or private substep |
|---|---|
| `ChooseTrigger` | `AbilityTriggered` yields a stack group tagged `TriggerPlaced`, with subject and targets. |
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

- All 29 focused debug tests passed with the grouped reader and both early-cut guards removed.
- The packed export and deck predictor pass regression passed against the rebuilt CPython 3.13 wheel. The public API matched `tests/public_api.json`.
- The preceding pass ran the packed export, belief, public API and pinned pilot checks with 24
  passes across the run and the API subprocess retry. Two MLX checks
  skipped because `mlx.core` was unavailable. The first API test subprocess
  received SIGTERM after the direct API check passed. Its isolated retry passed.

## Deferred Findings

- **Each pass builds a full board to learn nothing moved** (`record_public_pass`,
  `public_facts.rs:447`). Census: 656 pass descriptors vs 219 stored boards
  per game; capture on 859.8 vs off 142.2 µs/step. Fix: reuse the last board
  id when no `TrackedState` revision advanced, after confirming every field
  `same_pass_position` compares has a counter; re-run census timing. Due
  before PR 3 turns capture on during collection; not needed for PR 2.

- **Typed Python reader** for the packed groups (named columns, one dataclass per slice; today a dict of positional tuples) — PR 2's first slice. It also meets: enabling capture after reset silently starts mid-game with no marker; no vector path (PR 3's).
- **PR message wording:** the title's "fix decision_memory viewer-safety leak" is documented and bypassed, not fixed, per the patch-clean lock.
- **`land_play` duplicates `PresentationSink.land_play`**; one tag on the move could serve both. Not required here.

- **Academy pass line is dispatch-dependent** (`presentation_passed` fires only on dispatched `PassPriority`) — separate bug Task.
- **Decision-memory pass leak** stays untouched on `0.Y.x` per patch-clean lock; deleted at `0.(Y+1).0`.
- **Readers onto the fact log** (`policy_history`, `PresentationSink`, `PublicEventLog`, `DecisionLog` deletion) — one Task per reader after PR 2 settles the vocabulary.
