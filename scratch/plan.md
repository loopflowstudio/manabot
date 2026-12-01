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
   - **`PassRun` grouping rule:** both passers share one `PassRun` entry (via `passers_bitmask` + ordered `(step, actor)` descriptors), splitting **only** on explicit public board/stack/combat changes or turn boundary (turn boundary closes a run so `lands_played == 0` missed land drops are guaranteed legible). Never use private/internal `Revisions` counters as split keys.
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
- Debug assertion: a material public-board change inside a pass run with no intervening non-pass fact flags a missing event.
- Internal Python export via `setattr` on `managym._managym` only: export a `[since, len)` slice as viewer-rebased packed `ObservationBatch` boards + `step_header` + ragged `step_roles` + raw facts. Never archive packed snapshots as frozen evidence (regenerate from seed-and-action replays).

## Full 4-PR Roadmap (Context Only — PR 1 Builds Native Stream + Census + Leak Fix)

- **PR 1 (`MTG-558`, this checkout):** Native `PublicStepLog` + `Observation::public(game)` + commit-time grouping reader with `step_roles` & `step_header` + adversarial invariance & positive-control tests + TLA census + sibling `PublicEventLog` leak fix (`ee375a617`, done) + `docs/belief-and-memory.md` Track 2 update.
- **PR 2 (follow-up Task):** Offline Torch `OpponentHandPredictor` (`none` vs. `delta` vs. `full → K` on **strong `w160l8` self-play journals** + heuristic control), comparing 4 action-conditioned queries over raw public object embeddings vs. Factored `w64l2` `ObjectEncoder` (with role-tag scatter-add + action token → 4 learned queries). **Kill gate:** judged on decisive tactical slices (open-mana responses, suspicious combat, missed land drops, explaining-away) + global NLL.
- **PR 3 (follow-up Task):** `latent_plus_delta` (`SlotGRU` → `K=4` slots `Z`, seat-neutral per game, every-step both-seat BPTT) recovering `full − none` at $O(1)$ per step, plus frozen belief deployment at search roots (`Z_root` cache) and MLX parity.
- **PR 4 (follow-up Task):** Detached frozen `Z` into `ActorCritic` (A/B **append with zero-init + `-4` attention bias** vs. **head-only cross-attention**, 100% row-shuffled PPO, fixed full-loop wall timing including `hand_prediction_fit`, ≤ 1.3–1.5× s/update target), then EMA co-training. Legacy `DecisionLog` / `MemoryStore` / `policy_history` deleted together at `0.(Y+1).0`.

## Done in This Checkout

- `ee375a617` — `PublicEventLog` no longer records passes; regression in `tests/belief/test_deck_hypothesis.py`; Track 2 note in `docs/belief-and-memory.md`. Public API check matched.
- `d60073412` — Native absolute-seat boards and the opt-in journal capture both priority-pass paths, spell commits and Shared Roots. Five focused stream tests and three existing observation regressions passed.

## Passes Remaining for PR 1

1. **Commit bindings, exhaustive rules coverage, and packed export.**
   Extend `managym/src/agent/public_steps.rs` from the first three fact kinds to the exhaustive event classification and six group families. Wire land, activation, costs, opening, combat and public choices at their rules sites. Audit that the board before each fact names the preceding public state, including in batches, and that the after board comes from the relevant commit. Derive `step_header` and ragged `step_roles` using the observation encoder's joins. Bind paid mana sources and actual tap transitions separately where they differ (see `scratch/questions.md`). Expose the viewer-rebased packed slice through private `setattr` hooks on `managym._managym`.
   Tests in this pass:
   - Extend the native Shared Roots, hidden-hand and dispatch pairs to compare packed bytes and roles. Extend the sampled-board check to emitted steps from sampled games.
   - **Payment invariance + positive control:** manual vs. automatic payment with identical public spend produces identical `Paid` tags; tapping Blue instead of Red produces *different* `Paid` tags / commit boards.
   - **Combat & target positive controls:** changing a public target or swapping two blockers' assigned attackers changes `step_roles`.
   - **Private-choice invariance:** differing scry order, mulligan bottoming, and face-down permanent identities yield identical public outputs.
   - **20-`Action` audit test**, mid-payment rollback vs. never-started, and `PassRun` split tests for material public changes and turn boundaries.
2. **TLA census + docs + contract checks.**
   Run census on ≥40 TLA games (`tla_frontier` deck pairs) + long TLA fixture: report median/p90/p99/max facts, unique cut boards, derived groups by family (target median ≤ 250 groups/game, p99 ≤ 512), pass-run descriptor counts, packed host bytes/step, native construct+encode µs/step, and `bench_steps` disabled vs. enabled overhead. Record findings in this plan. Update Track 2 in `docs/belief-and-memory.md` to the 4-PR design and decision-memory caveat. Verify `uv run python scripts/public_api.py check`, `tests/test_public_api_contract.py`, `tests/model/test_pinned_pilot.py`, and `tests/belief/test_deck_hypothesis.py`.

## Done When

- `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --test-threads 2 public_steps` passes in debug covering all invariance, positive-control, rollback, cursor, and 20-action tests above.
- TLA census numbers (groups by kind, unique boards, packed bytes/step, µs/step, enabled vs. disabled stepping) recorded in `scratch/plan.md`.
- `uv run python scripts/public_api.py check` passes with zero public API changes.
- `uv run python -m pytest tests/belief/test_deck_hypothesis.py tests/test_public_api_contract.py tests/model/test_pinned_pilot.py -q` passes after rebuilding the extension.
- Engine Budget digests unchanged (recording off by default).

## Deferred Findings

- **Academy pass line is dispatch-dependent** (`presentation_passed` fires only on dispatched `PassPriority`) — separate bug Task.
- **Decision-memory pass leak** stays untouched on `0.Y.x` per patch-clean lock; deleted at `0.(Y+1).0`.
- **Readers onto the fact log** (`policy_history`, `PresentationSink`, `PublicEventLog`, `DecisionLog` deletion) — one Task per reader after PR 2 settles the vocabulary.
