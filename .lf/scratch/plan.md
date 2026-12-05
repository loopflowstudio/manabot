# MTG-730: Use one target announcement operation for spells and abilities

Direction: Give target announcement one ordered slot and clause representation (`TargetAnnouncement`) and one progression for offers, selection, decline, division, and completion across spells, activated abilities, and triggered abilities. Keep producer-specific inputs (cast payable-prefix rule, activation optional opposing chooser and target-cost-reduction pricing, trigger APNAP placement and impossible-trigger removal), preserve `retarget.rs` copy/stack retargeting and resolution legality checks, preserve serialized projections and exact object identity at the state digest boundary, and reduce net production engine lines.

## Outcome & demo

Spells, activated abilities, and triggered abilities all announce targets and per-clause divisions through one `TargetAnnouncement` representation and one `Game` progression operation in `managym/src/flow/targeting.rs`. Duplicate slot-prefix cursors, optional-clause skip loops, candidate-filtering loops, `ActionSpace` offer builders, and per-clause division hooks in `game.rs`, `play.rs`, `trigger.rs`, `triggers.rs`, and `action.rs` are deleted, shrinking the net production diff under `managym/src/` while preserving offered choices, ordered offers, `Command`s, `Observation` / `Scene` projections, and state/replay digests. The places where the three paths differ today, and the one accepted digest exception, are listed under `## Behaviour differences to settle`.

Headless acceptance check (run from the repo root):

```sh
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --ignore-default-filter --test-threads 2 \
  -p managym-engine --lib -E 'test(target_authority_tests)' && \
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --ignore-default-filter --test-threads 2 \
  --test n_r --test hob --test fdn --test match_state_hash_tests \
  -E 'test(diaochan) | test(gandalf_spark_starter) | test(chandra) | test(match_state_hash)' && \
CARGO_BUILD_JOBS=2 cargo run --manifest-path managym/Cargo.toml --release --locked --example bench_steps
```

The first two commands pass in debug (with all `debug_assert!` invariants active, covering v16 `PendingTrigger` / targeting serialization, divided multi-clause spells with skipped clauses, opponent-chosen activation targets, and modal triggers with impossible required clauses), and `bench_steps` reproduces `managym/perf/baseline.json`'s exact digest (`3012881727928954212`) across 512 games / 115,897 steps.

## Source of truth & affected surfaces

### Canonical representation (`managym/src/flow/targeting.rs`)

- **`TargetAnnouncement`** (replaces the 4 duplicated fields on `SpellTargeting`, `ActivatedTargeting`, and `PendingTrigger`):
  - `clause: usize` — current clause cursor (`0..requirements.len()`).
  - `chosen: Vec<Target>` — ordered chosen targets across all clauses.
  - `clauses: Vec<usize>` — 1:1 clause index per slot in `chosen`.
  - `divisions: Vec<i32>` — announced divided amounts aligned with `chosen` (empty until a divided clause assigns shares).
  - Core methods: `choose(&mut self, target)`, `advance_clause(&mut self)`, `pairs(&self)`, `clause_slots(&self, clause)`, `clause_targets(&self, clause)`, `current_count(&self)`, `compact_clauses(&self)` / `into_compact_parts(self)` (for `ActivatedTargeting` / `ActivatedAbilityOnStack` v16 compatibility where clause-0-only vectors stay empty), and `serialize_spell` / `serialize_activation`.
- **`TargetStep`** — one progression outcome shared by all three producers:
  - `Offer { chooser: PlayerId, legal_targets: Vec<Target>, can_decline: bool }`
  - `Divide { clause: usize, slots: Vec<usize>, total: i32 }`
  - `Impossible`
  - `Complete`
- **Unified `Game` operations in `managym/src/flow/targeting.rs`**:
  - `clause_candidates` — applies within-clause rules (`can_add_clause_target`), cross-clause lookahead (`relations_admit`), producer-specific payable-prefix predicate, and partner lookahead (`with_partners`).
  - `advance_target_announcement` — skips optional clauses (`min == 0`) with no legal candidates or `effective_clause_max == 0`, returns `Impossible` for a required clause with no candidate on entry, triggers `clause_division_step` when a clause finishes with `requirement.division.is_some()`, and returns `TargetStep`.
  - `select_clause_target` — validates actor == chooser and target legality (reusing cached `legal_targets` when available for spells), pushes `(target, clause)`, and advances via `advance_target_announcement`.
  - `decline_clause_target` — validates actor == chooser, `count >= min`, and `effective_max > min`, checks `clause_division_step`, then advances via `advance_target_announcement`.
  - `target_action_space` — constructs `ActionSpace { player: Some(chooser), kind: ActionSpaceKind::ChooseTarget, actions, focus }` with `Action::ChooseTarget` offers followed by `Action::Decline` iff `can_decline`.
  - `begin_division`, `advance_division`, `choose_division_amount`, `finish_division_parent` — moved from `play.rs` into `targeting.rs`; `finish_division_parent` advances `clause` and resumes each producer (`Spell`, `Activation`, `Trigger`).

### Producer-specific inputs preserved

| Producer | Requirements & raw candidates | Payable-prefix rule | Chooser | `Impossible` / `Complete` |
| --- | --- | --- | --- | --- |
| **Spell** (`SpellTargeting`, `PendingChoice::ChooseTargets`) | `spell.target_requirements_for_modes(&chosen_modes)`; `legal_spell_targets` (excludes self) | `target_leaves_cost_payable` (monotone over `cost_reduction_if_targets` / `additional_cost`) | `targeting.player` | `Err(AgentError("no legal targets"))` / `finish_casting` (`DivideAmongTargets` if legacy `spell.division > 0`, else `begin_payment`) |
| **Activation** (`ActivatedTargeting`, `PendingChoice::ActivatedTarget`) | `ability.target_requirements()`; `legal_clause_targets` | Cached per-reduction-amount `can_pay_announced_activation` when `activation_priced_by_targets && !equip_cost_waivable` | `if clause.opponent_chooses { opponent } else { player }` | Up-front `activation_targets_available` + `Err(AgentError("no legal ability targets"))` / `pay_activation` (`into_compact_parts` into `Operation::Activation`) |
| **Trigger** (`PendingTrigger`, `TriggerPlacement.placing`) | `rule.target_requirements(trigger.final_modes())`; `legal_clause_targets` | Always `true` (triggers have no cost) | `trigger.controller` | Drop trigger and `continue 'placement` in APNAP `flush_triggers` / `place_triggered_ability_on_stack` |

### Every consumer & serialization boundary

- **Serialized projections (must remain byte-identical at state-digest / v16 boundary)**:
  - `PendingTrigger::serialize` (`flow/trigger.rs`): emits `"targets"`, `"target_req_indices"`, optional `"target_divisions"`, `"requirement_index"` in existing v16 field order (locked by `target_authority_tests::pending_source_keeps_v16_field_order_and_nullable_reference`).
  - `SpellTargeting` (`flow/game.rs`): `#[serde(flatten, serialize_with = "TargetAnnouncement::serialize_spell")] pub targets: TargetAnnouncement` emits `"requirement_index"`, `"chosen"`, `"chosen_req_indices"`, optional `"target_divisions"` in existing order; `PendingChoice::ChooseTargets { #[serde(flatten)] targeting, legal_targets }` keeps its exact JSON shape.
  - `ActivatedTargeting` (`flow/game.rs`): non-generic (`<A = Box<ActivatedAbilityDefinition>>` removed); `#[serde(flatten, serialize_with = "TargetAnnouncement::serialize_activation")] pub targets: TargetAnnouncement` emits `"chosen"`, optional compact `"target_req_indices"`, optional `"target_divisions"`, optional non-zero `"requirement"` in existing order between `copiable_ability` and `x`.
  - `DivisionParent` (`flow/game.rs`): `Spell(SpellTargeting)`, `Activation(ActivatedTargeting)`, and `Trigger { player, requirement, chosen, divisions }` keep their exact serialized variants and fields.
  - `ActivatedAbilityOnStack.target_req_indices`: populated via `targets.into_compact_parts()` so clause-0-only activations keep omitting `"target_req_indices"` in `CanonicalMatchState`.
- **Internal readers updated from 4 fields to `.targets.*`**:
  - `managym/src/flow/action.rs` (`pending_choice_action_space` delegates to `spell_target_action_space` / `activation_target_action_space`; `execute_action` dispatch unchanged).
  - `managym/src/flow/interchangeable.rs` (`walk_pending_trigger`, `walk_activated_targeting`, `walk_spell_targeting`).
  - `managym/src/agent/continuation.rs` (`fill_spell_targeting`, `fill_activated_targeting`, `announcement_frame`, `trigger_placement` frame builder).
  - `managym/src/scene/choices.rs` (`spell_targeting`, `activation_targeting`, `trigger_targeting`, `trigger_placement`, `decision`).
  - `managym/src/flow/mana/preview.rs` (target-dependent cost preview for spells and activations).
  - `managym/src/benchmark_layers.rs` (`cast_targets`).
  - `managym/src/agent/observation.rs` (action-space focus — reads `SpellTargeting.object` and `ActivatedTargeting.source`, unaffected except any pattern match updates).
- **Absent / error states**:
  - Submitting `ChooseTarget` or `Decline` when no matching announcement is active, by the wrong actor (including the non-chooser on an `opponent_chooses` clause), with an illegal target, or before `min` is met returns `Err(AgentError)` and leaves `pending_choice` / `trigger_placement.placing` restored with prior progress intact.
  - `PendingTrigger` targeting runs on a `.take()`'d local trigger and restores `placement.placing` on both `Err` and `Ok` before entering `begin_division`, so `finish_division_parent` can write divisions back immediately on auto-assign.

## Behaviour differences to settle

The three existing progressions are not the same rule three times. The shared one uses the rule below; each line names who changes and what proves it inert.

1. **Payable prefix applies to every candidate.** Today a spell filters by `target_leaves_cost_payable` only on entering a clause (`advance_target_selection`); `choose_target_action` re-offers the same clause unfiltered. Activations filter every candidate. `clause_candidates` filters every candidate for all producers. Spells get stricter from a clause's second target. Prove inert: list catalog spells with `cost_reduction_if_targets` or an `additional_cost` branch and a clause with `max > 1`; for any found, compare ordered offers before and after and record the result. An offer that changes is kept only with its CR 601.2h justification written in the PR.
2. **`Impossible` is returned only on entering a clause.** When a clause runs out of candidates after a selection, every producer does `debug_assert!(count >= min)` and finishes the clause. This replaces the spell/activation silent under-minimum finish, the trigger's drop after a partial choice, and the activation path that leaves a later required clause pending with nothing to offer (`next_activation_clause`, `min > 0 ||`). Never return `Err` for an action the engine offered. If the assertion fires in the suite, fix the candidate lookahead.
3. **Trigger cursor during division is a digest change.** With per-clause division `PendingTrigger.targets.clause` serializes as the divided clause (`0` for `hob.gandalf_spark_starter`), where today `requirement_index` is `1`. This is the one exception to byte-identical state: pin the new value in `target_authority_tests`, and confirm no retained replay or snapshot fixture stops at a trigger `DivideAmount`.
4. **One availability check.** `clause_has_targets` (spell), `activation_targets_available` and the per-clause closure in `trigger_mode_selection` all ask whether an empty announcement can fill each required clause. Route all three through `clause_candidates` on an empty `TargetAnnouncement` with a streaming `nth(min - 1)` consumer. Where a check would gain a lookahead it lacks today (spells: partners, own-relation clauses; trigger modes: relations, partners) and a cast, activation or mode offer would change, keep today's answer as a named producer input and list the card that needs it.
5. **Printed requirements, evaluated at use.** Delete the normalised copy made by `trigger_requirements`; pass printed requirements with `x` and `kicked`, and evaluate `min_for` / `effective_clause_max` in the progression. Check `relations_admit` (`later.min > 0`) and `with_partners` (`clause.min`) against the evaluated minimum triggers gave them.
6. **The spell's cached `legal_targets` is a memo of the shared read**, stored because it is serialized. It is filled only from the function the other producers call.

## Review targets

- Each of items 1–5 above has a directed test or a recorded catalog scan showing the stated outcome.
- No path returns `Err` from a `ChooseTarget` or `Decline` the current action space contains.
- `trigger_mode_selection`, `clause_has_targets` and `activation_targets_available` contain no candidate filtering of their own.
- The state serialization tests name the Gandalf cursor exception and nothing else differs.

## Deferred findings

- `DivisionParent::Trigger { chosen, divisions }` duplicates the placing trigger's announcement. Removing it changes the serialized `PendingChoice` for every division decision; merge at the next deliberate state schema break (about 40 lines).
- Spell offers are stored in state while activation and trigger offers are derived. Same reason to wait.

## Boundaries & security

- **Inline footprint ceilings** (`managym/src/flow/game.rs:1372-1384`): `TargetAnnouncement` holds the exact same `usize` + 3 `Vec` fields (80 bytes) as the 4 fields it replaces on `SpellTargeting`, `ActivatedTargeting`, and `PendingTrigger`. Zero growth to `Object`, `Permanent`, `GameState`, `TrackedState`, `Game`, or `DerivedCache`.
- **Performance / Engine Budget** (`managym/perf/baseline.json`, 10% tolerance):
  - `PendingChoice::ChooseTargets` retains `legal_targets: Vec<Target>` so `pending_choice_action_space` does not rescan spell targets.
  - `activation_targets_available` passes a streaming `nth(min - 1).is_some()` consumer to `clause_candidates` (zero `Vec` allocation when `!clause.needs_partner()`), and `activation_clause_candidates` keeps the per-reduction-amount `BTreeMap<u8, bool>` cache.
  - `bench_steps` and `bench_search` digests must match `managym/perf/baseline.json` (no unrequested change in offered actions or order).
- **Security**: Pure internal rules-engine refactor inside `managym/src/flow/`; no auth, secrets, network, file I/O, or untrusted wire schema changes. `lf security-review` is not needed.

## What goes

Deleted in the same change:
- `managym/src/flow/game.rs`:
  - Per-struct cursor/slot fields (`requirement_index`, `chosen`, `chosen_req_indices`, `target_divisions` on `SpellTargeting`; `chosen`, `target_req_indices`, `target_divisions`, `requirement` on `ActivatedTargeting`).
  - Generic `<A = Box<ActivatedAbilityDefinition>>` parameter and `Borrow` bound on `ActivatedTargeting`.
  - Duplicate slot methods: `SpellTargeting::{choose, clause_slots, clause_targets}`, `ActivatedTargeting::{choose, clause_indices, clause_slots, clause_targets}`.
- `managym/src/flow/trigger.rs`:
  - Per-struct cursor/slot fields (`targets`, `target_req_indices`, `target_divisions`, `requirement_index`) and `PendingTrigger::clause_targets`.
- `managym/src/flow/play.rs`:
  - Duplicate progression & division paths: `finish_spell_clause`, `advance_target_selection`, `remaining_legal_targets`, `with_activation_targets`, `pending_activated_target`, `take_activated_target`, `finish_activation_clause`, `next_activation_clause`.
  - Moved to `targeting.rs`: `announcement_division_total`, `effective_clause_max`, `begin_division`, `advance_division`, `choose_division_amount`, `finish_division_parent`, `with_partners`, and spell/activation targeting entry points.
- `managym/src/flow/triggers.rs`:
  - Duplicate trigger targeting & division paths: `trigger_requirements`, `trigger_division_total`, `next_trigger_division`, `trigger_relations_admit`, the inline targeting `while` loop and post-loop division block in `flush_triggers`, and the duplicate target-decline logic in `decline_trigger_target`.
  - Moved to `targeting.rs`: `can_add_clause_target`, `relation_admits`, `relations_admit`, `target_attached_to`, `target_last_known_controller`, `target_mana_value`, `choose_trigger_target`.
- `managym/src/flow/action.rs`:
  - Duplicate `ActionSpace` assembly for `PendingChoice::ActivatedTarget` and `PendingChoice::ChooseTargets` in `pending_choice_action_space`.

Explicitly excluded (preserved untouched):
- `managym/src/flow/retarget.rs` (changing an existing spell/ability or copy's target follows CR 115.7e whole-assignment rules).
- Resolution legality checking in `managym/src/flow/resolution.rs`.
- Legacy `PrintedCharacteristics.division: u8` / `PendingChoice::DivideAmongTargets` / `target_shares: Vec<u8>` (`rna.biogenic_upgrade`), which has its own offer contract (`"target_shares"` stage, asks even for 1 target) and serialized fields.
- Public Python/PyO3 API (`scripts/public_api.py`), `protocol/*.schema.json`, and `managym/state/src/stack_object.rs` field layouts.

## Passes

### Pass 1: Unified `TargetAnnouncement` & progression across spells, activations, and triggers

Create `managym/src/flow/targeting.rs` (mark with `git add -N`), mount in `managym/src/flow/mod.rs`, embed `TargetAnnouncement` in `SpellTargeting`, `ActivatedTargeting` (dropping `<A>`), and `PendingTrigger`, and route spells, activations, and triggers (including per-clause division) through the single progression engine while deleting all replaced cursor/slot/progression/division code across `game.rs`, `play.rs`, `trigger.rs`, `triggers.rs`, and `action.rs`. Update field readers in `interchangeable.rs`, `agent/continuation.rs`, `scene/choices.rs`, `flow/mana/preview.rs`, and `benchmark_layers.rs`.

Verify immediately (proves serialization, digest, and core rules parity):
- `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --ignore-default-filter --test-threads 2 -p managym-engine --lib -E 'test(target_authority_tests)'`
- `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --ignore-default-filter --test-threads 2 --test n_r --test hob --test fdn --test match_state_hash_tests -E 'test(diaochan) | test(gandalf_spark_starter) | test(chandra) | test(match_state_hash)'`

### Pass 2: Directed verification for the three named scenarios, serialization contracts, Commands, observations, and replay digests

Add targeted tests in `managym/src/flow/target_authority_tests.rs` exercising:
1. Exact JSON serialization contract for `SpellTargeting`, `ActivatedTargeting` (clause-0 compact vs multi-clause), `PendingTrigger`, and `DivisionParent`.
2. A divided multi-clause spell with a skipped optional clause — asserting ordered offers, `Action::Decline` / automatic skip, division shares, `Observation` (`ContinuationFrame`), `Scene` projection, semantic `DecisionFrame` / `Command` execution, and cold snapshot replay `state_digest` parity.
3. Opponent-chosen activation target (`Diaochan, Artful Beauty`) — asserting chooser seat switch in offers, `Observation`, semantic `Command` execution, compact-to-explicit `target_req_indices` transition, and cold snapshot replay `state_digest` parity.
4. Modal trigger with an impossible required clause (both mode exclusion when one mode's required clause is impossible, and APNAP drop-and-continue when a required clause is impossible after mode selection, plus divided trigger continuation frame and replay digest parity).

Verify with `cargo nextest` on `target_authority_tests` and `resolution_tests`.

### Pass 3: Full validation, benchmark digest parity, and net-diff check

1. Run `cargo fmt --manifest-path managym/Cargo.toml --all` and `cargo check --manifest-path managym/Cargo.toml -p managym --features python`.
2. Run `uv run --no-sync python scripts/verify_plan.py run` from the repo root (all selected Rust card/engine/rules debug tests, dev extension rebuild, and Python checks).
3. Run release `bench_steps` and `bench_search` (seed 1 or full) and verify digests match `managym/perf/baseline.json` (`bench_steps` digest `3012881727928954212`, `bench_search` seed 1 digest `16887867001761502607`) with no regression.
4. Check `git diff --stat main -- managym/src/` to confirm a clean net reduction in production engine lines.
