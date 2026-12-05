# MTG-601 — Audit selected-target provenance through resolution (including MTG-259)

## Outcome & demo

Every announced target slot, clause index, legal mask, and divided share preserves exact provenance from announcement through copying/retargeting and resolution — never substituting `source`, `frame.context`, positional `split_last()`, or slot 0 when a target is optional, declined, illegal, departed, divided, or multi-clause. Both retained TLA pilot `AgentError: no legal targets` failures from MTG-259 (seeds `32857` and `33434`) have explicit root-cause diagnoses, independent directed behavior witnesses, and verified shared-path coverage; a catalog-wide guard in `definitions.rs` locks target-provenance invariants across all authored cards. Academy narration (`presentation_lines.rs` / "Since your last move") stays untouched for MTG-444.

**Headless acceptance check (demo):**

```bash
CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 \
  --manifest-path managym/Cargo.toml \
  -p managym --lib -E 'test(target_authority_tests|resolution_tests)' && \
CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 \
  --manifest-path managym/Cargo.toml \
  -p managym-cards --test tla -E 'test(solstice_revelations)' && \
CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 \
  --manifest-path managym/Cargo.toml \
  -p managym-cards --test definitions
```

Acceptance requires:
1. All debug Rust unit, rules, card, and catalog-definition tests pass with debug assertions enabled (`0` failures), including the new MTG-259 (`Solstice Revelations` → `It'll Quench Ya!`), provenance-fix, and catalog-guard tests.
2. Zero `catalog_tokens`, `content_digest`, `tests/public_api.json`, or Academy narration drift: `uv run python scripts/public_api.py check` and `uv run python -m pytest tests/model/test_pinned_pilot.py tests/test_public_api_contract.py tests/test_package_boundaries.py` pass against the atomically rebuilt extension.
3. No background processes or untracked scratch artifacts left behind.

## MTG-259 retained-failure diagnosis (seeds 32857 & 33434)

Restored via `uv run --extra artifacts python -m manabot.data fetch` (`experiments/data/mtg213/gpu-v10-20261105/{summary.json,replays/attempt-1349.json,replays/attempt-2273.json,training/game-attempts.jsonl}`). Original artifacts remain untouched and gitignored.

**Both failures share one root cause at frozen source `fe83a6b068dace2187613e1bf124f9677b077ff3`:**

| Ledger line | Seed | Stream | Action | Seat / Deck | Resolving spell (cast from) | Offered exiled card |
|---:|---:|---:|---:|---|---|---|
| 1349 | 32857 | 20 | 129 | Seat 0 (`TLA:PremierDraft:7ba44bb8035c45689a4b396fc92624a7:0`) | `Solstice Revelations` (`card 32`, def 267; Flashback from Graveyard) | `It'll Quench Ya!` (`card 20`, def 162) |
| 2273 | 33434 | 85 | 211 | Seat 1 (`TLA:PremierDraft:7ba44bb8035c45689a4b396fc92624a7:0`) | `Solstice Revelations` (`card 72`, def 267; cast from Exile during Declare Blockers) | `It'll Quench Ya!` (`card 60`, def 162) |

1. `Solstice Revelations` resolved on an otherwise empty stack, exiling top-of-library cards until hitting `It'll Quench Ya!` (`TargetRequirement::one(TargetSpec::spell())`).
2. `resolution_cast_candidates` checked `can_cast_with` while `Solstice Revelations` was still on the stack (CR 608.2m), so `It'll Quench Ya!` saw `Solstice Revelations` as a legal target spell (CR 115.5 only forbids targeting itself) and `Decision::CastDuringResolution` offered `SelectCard(It'll Quench Ya!)`.
3. At `fe83a6b068:managym/src/flow/decision.rs:1868-1873`, choosing `SelectCard` called `self.run_frame(suspended.frame)` **before** `self.begin_resolution_cast(...)`. That moved `Solstice Revelations` off the stack (`Stack -> Exile` in 1349 via Flashback; `Stack -> Graveyard` in 2273) and emitted `SpellResolved` first, leaving an empty stack when `begin_resolution_cast` entered `advance_target_selection` → `AgentError("no legal targets")`.
4. **Already fixed on `main`:** Commits `662e9ce96c` (`cast_caller` saves `suspended` and runs `begin_cast` while the resolving spell stays on the stack) and `879aee0a37` (same CR 608.2g/m rule for resolving abilities) fixed the shared casting authority.
5. **Missing on `main`:** No directed witness exercises `Solstice Revelations` (both ordinary and Flashback) free-casting `It'll Quench Ya!` onto an otherwise empty stack targeting the still-resolving `Solstice Revelations`, letting `Solstice Revelations` finish leaving the stack, and verifying `It'll Quench Ya!` then fizzles cleanly on resolution (CR 608.2b, 608.2g, 608.2m).

## Audit findings & chosen mechanism

Reshape the existing shared paths in `managym/src/flow/` instead of adding parallel selectors or card-specific branches. Every target read must derive solely from `(frame.targets, slot.requirement, slot.legal, slot.division, slot.share)` plus explicit LKI rules (CR 608.2b/h).

1. **`Effect::CounterUnlessPays` fallback isolation (`decision.rs`, `resolution.rs:4116-4126`):**
   - `EffectFrame` gains `#[serde(skip_serializing_if = "std::ops::Not::not")] pub declined_targets: bool` (0 inline byte growth — packs into existing `bool` padding; serialized as omitted on every Ward trigger, mandatory targeted spell, and untargeted effect, so zero state-hash/digest churn).
   - Set `declined_targets = !requirements.is_empty() && targets.is_empty()` in `resolve_spell_object`, `resolve_activated_ability`, and `resolve_triggered_ability` (propagated through `child_scope`).
   - `Effect::CounterUnlessPays` allows the `frame.context` fallback only when `frame.targets.is_empty() && !frame.declined_targets`. Declining an optional spell target on a trigger never falls back to `frame.context`; Ward (`requirements.is_empty()`) continues to counter the triggering spell or ability unchanged, without touching `catalog_tokens` or pinned TLA checkpoints.
2. **Clause-indexed `Effect::TargetCreaturesDealPowerDamageToLastTarget` (`resolution.rs:4145-4180`):**
   - Replace `frame.targets.split_last()?` with explicit clause lookups: victim = legal slot with `slot.requirement == frame.active_requirement + 1`, attackers = legal slots with `slot.requirement == frame.active_requirement`. Eliminates positional substitution of an attacker as the victim if clause 1 were optional/absent.
3. **Per-slot `EffectValue::TargetDivision` & `Effect::DealDamage` (`resolution.rs:736-739`, `3156-3198`):**
   - `EffectValue::TargetDivision` reads `self.slot.or_else(|| frame.active_targets().next()).map_or(0, |slot| slot.division)` (matching `TargetShare`), fixing `PutCounters` and compound expressions over `ObjectSelector::Targets(_)` that previously substituted slot 0's division onto every target.
   - `Effect::DealDamage` over `ObjectSelector::Targets(_)` evaluates `self.effect_value_in(amount, frame, Some(slot), Asker::Frame(frame))` per present legal active slot, unifying `TargetDivision`, `TargetShare`, per-target `Property`, and compound expressions without a `TargetDivision`-only special case.
4. **Multi-slot & LKI consistency across resolution selectors (`resolution.rs`):**
   - `GameValueEnv::property` (`605-636`): read `target_property` (live or LKI, CR 608.2h) across legal slots for `ObjectSelector::ClauseTarget(index)`, `ObjectSelector::Targets(_)`, and `ObjectSelector::AllTargets`, matching `ObjectSelector::Target(_)`.
   - `Effect::Counter` (`3297-3312`): counter any legal present `Target::StackAbility` selected by `Target(_)`, `Targets(_)`, `ClauseTarget(_)`, or `AllTargets`, not only `Target(_)`.
   - `excluded_objects` for `Except::Target` (`4725-4727`): exclude all present objects in `frame.active_targets()`, not only `present_primary_target(frame)`.
   - `PlayerSelector::TargetOwner` (`1791-1804`): resolve owner via `object_owner` / object slot for `Target::StackSpell` (even after an earlier instruction countered/exiled it) and `Target::GraveyardCard`, still gated strictly on `frame?.primary_target()`.
5. **Announced `X` in dynamic `TargetRequirement.max_mana_value` (`resolution.rs:5032-5108`, `targeting.rs`, `retarget.rs`):**
   - Pass `x: i32` into `target_clause_filter` (`targets_for_characteristics`, `target_fits_clause`, `target_fits_pending_spell_clause`) and bind `frame.x = x` when evaluating `requirement.max_mana_value`. Previously `frame.x` was hardcoded to `0` across announcement, copying, retargeting, and resolution.
6. **Feasibility check for multi-clause `TargetRelation` availability & lookahead (`targeting.rs:262-390`, `934-971`):**
   - Today `clause_available` tests each clause independently with an empty prefix and `relations_admit` checks only 1 candidate per later clause without tracking competing targets across clauses. With 2 creatures and either 3 required `DistinctFromEarlier` clauses or `min: 2` + `min: 1 DistinctFromEarlier`, availability reports castable and announcement then fails with `AgentError("no legal targets")` (or panics on `debug_assert!(count >= min)` in debug).
   - Keep the zero-allocation fast path when `requirements` has no `relation` (almost all spells/abilities). When any clause carries a `relation`, validate full mandatory-clause satisfiability via a small bounded backtracking helper `can_complete_mandatory_clauses` (both in availability checks and when filtering candidates in `clause_candidates`), guaranteeing no cast/activation or prefix choice can ever dead-end a later mandatory clause.
7. **CR 115.7d `PermanentTargeted` on retarget (`retarget.rs:360-374`):**
   - In `publish_targets`, filter `targeted` by `!slots.contains(new)` (in addition to `new != old`) so changing clause 1's target onto a permanent already targeted by clause 0 does not re-emit `PermanentTargeted`.
8. **CR 608.2b dependent-target host illegality (`resolution.rs:1557-1561` — verified correct, lock with witnesses):**
   - Verified against official Wizards rulings for `Fiery Annihilation` (`AttachedToEarlier`) and `Witness the Future` (`OwnedByEarlier`): when the host creature/player becomes illegal (e.g. gains hexproof), the dependent Equipment/graveyard-card target also becomes illegal and the spell fizzles. Keep `host_legal` intact and add directed witnesses.
9. **Catalog-wide target-provenance definition guard (`managym/cards/tests/cards/definitions.rs`):**
   - Exhaustively check all authored `PrintedCharacteristics` (cards, back faces, meld results, tokens):
     - No `Effect::TargetClause` nested inside non-stack-boundary control flow (`If`, `ForPlayer`, `OptionalPayment`, `Repeat`, `RepeatWhile`, `ForEachTarget`, `SelectCards`, `TargetClause`, `Simultaneously`, `ChooseValue`, `OpponentChoosesRevealed`, `EachPlayerChooses`, `EachPlayerMay`).
     - No triggered ability with target requirements uses `Effect::CounterUnlessPays`, and untargeted `CounterUnlessPays` appears only on Ward (`BecomesTargeted`).
     - Every `ObjectSelector::ClauseTarget(i)` and `PlayerSelector::TargetClause(i)` has `i < requirements.len()` and never appears inside `ForEachTarget`.
     - Every `Effect::TargetCreaturesDealPowerDamageToLastTarget` has exactly 2 target requirements.
     - Multi-mode (`max > 1` / `up_to > 1`) spells and triggers never mix inferred targets across modes without `TargetClause`.
     - No untargeted spell or ability (0 target requirements) references any `Target`-family selector, condition, or value.

## Source of truth & affected surfaces

- **Canonical engine authority:**
  - `managym/src/flow/targeting.rs` (clause availability, candidate filtering, multi-clause relation feasibility, division announcement).
  - `managym/src/flow/retarget.rs` (stack copies, retarget completion, `PermanentTargeted` publication).
  - `managym/src/flow/resolution.rs` (`EffectFrame::for_stack`, `resolution_targets`, `GameValueEnv`, `players_for_selector`, `select`, `excluded_objects`, `execute_frame_effect`, `target_clause_filter`).
  - `managym/src/flow/decision.rs` (`EffectFrame.declined_targets`, `child_scope`, `next_iteration`).
- **Consumers & tests:**
  - `managym/src/flow/target_authority_tests.rs` & `managym/src/flow/resolution_tests.rs` (unit/rules provenance witnesses).
  - `managym/cards/tests/cards/tla.rs`, `fdn.rs`, `vow.rs` (card-level MTG-259 and CR 608.2b witnesses).
  - `managym/cards/tests/cards/definitions.rs` (catalog-wide static provenance guard + negative tests).
  - `managym/_managym.cpython-313-darwin.so` (atomically rebuilt Python extension).
- **Absent / error states:**
  - Declined or all-illegal active clause → `active_targets()` empty, `primary_target()` `None`, all `Target`-family selectors/conditions/values produce empty / `false` / `0` (never fall back to `source`, `context`, or another clause).
  - Unsatisfiable multi-clause relation → cast/activation not offered (`cast_with_available_targets` / `activation_targets_available` returns `None`/`false`) instead of throwing `AgentError("no legal targets")` mid-announcement.
  - Resolving `CastDuringResolution` keeps the resolving spell/ability on the stack until `begin_cast` finishes placing the cast spell, so counterspells targeting the resolving spell succeed at cast time and fizzle cleanly at resolution.
- **Unchanged surfaces:**
  - Academy narration (`managym/src/flow/presentation_lines.rs`, `academy/ui`) — owned by MTG-444.
  - `catalog_tokens`, `content_digest`, `tests/public_api.json`, frozen `experiments/data/mtg213/gpu-v10-20261105/` artifacts, and `managym/perf/baseline.json` (no hot-path overhead on unrelated clauses; `EffectFrame` inline size unchanged).

## Boundaries & security

- **Performance & inline size:** `EffectFrame` inline `size_of` must stay within existing ceilings in `managym/src/flow/game.rs`; backtracking feasibility in `targeting.rs` runs **only** when a requirement list contains at least one `TargetRelation` (bounded by clause count ≤ 3–4 and board permanent count; no heap work on single-clause or unrelated spells).
- **Memory & test limits:** All validation runs locally on small constructed fixtures well under CI's 5-minute nextest limit and laptop RAM budget (`CARGO_BUILD_JOBS=2 --test-threads 2`). No artificial load, random-game search, or paid compute.
- **Security:** `lf security-review` is **not** needed — offline deterministic rules engine changes with no auth, secrets, network I/O, or untrusted input surfaces.

## What goes

- Deletes the positional `frame.targets.split_last()` assumption in `Effect::TargetCreaturesDealPowerDamageToLastTarget`, the `TargetDivision`-only special case in `Effect::DealDamage`, and the shallow independent-clause availability check for related multi-clause requirements in `targeting.rs`.
- **Exclusions:** No Academy narration edits (MTG-444); no `Effect` schema/token changes that would break pinned TLA checkpoints; no edits to frozen MTG-213/MTG-259 evidence files or deck admission rules.

## Passes

### Pass 1 — Core target-provenance fixes & MTG-259 witnesses

Land all 7 shared-path fixes in `managym/src/flow/{decision,resolution,targeting,retarget}.rs` plus the MTG-259 witnesses (`Solstice Revelations` ordinary & Flashback hitting `It'll Quench Ya!` on an empty stack) in `managym/cards/tests/cards/tla.rs` and `managym/src/flow/target_authority_tests.rs`. Prove early that `size_of` ceilings, existing unit/rules tests, and `tla` card tests stay green in debug.

### Pass 2 — Provenance witness matrix & catalog definition guard

Add directed debug witnesses in `resolution_tests.rs`, `target_authority_tests.rs`, `fdn.rs`, and `vow.rs` covering optional/declined `CounterUnlessPays`, divided `TargetDivision`/`TargetShare` (including `PutCounters`, partial illegality, copies/retargets), clause-indexed `TargetCreaturesDealPowerDamageToLastTarget`, LKI on `ClauseTarget`/`Targets`/`AllTargets`, multi-slot `Counter`/`Except::Target`/`TargetOwner`, dynamic `max_mana_value(X)`, multi-clause `DistinctFromEarlier` availability/lookahead, CR 115.7d retarget targeting events, and CR 608.2b dependent-target host hexproof (`Fiery Annihilation`, `Witness the Future`). Add the catalog-wide target-provenance invariant guard (and negative unit tests) to `managym/cards/tests/cards/definitions.rs`, fixing any authored card defect it flags.

### Pass 3 — Extension rebuild, full debug & Python validation

Format workspace (`cargo fmt --manifest-path managym/Cargo.toml --all`), run affected debug Rust suites (`managym` lib/rules tests + `managym-cards` `definitions`, `observability`, `tla`, `fdn`, `vow`, `hob`, `rna`), rebuild `managym/_managym.cpython-313-darwin.so` atomically via `maturin build --release`, and verify `scripts/public_api.py check`, `test_pinned_pilot.py`, `test_public_api_contract.py`, `test_package_boundaries.py`, and Academy/replay tests pass with zero unintended digest drift.
