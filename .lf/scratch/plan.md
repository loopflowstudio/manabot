# MTG-601 — Audit selected-target provenance through resolution (including MTG-259)

## Outcome & demo

Every announced target slot, clause index, legal mask, and divided amount preserves exact provenance from announcement through copying/retargeting and resolution — never substituting `source`, `frame.context`, positional `split_last()`, or slot 0 when a target is optional, declined, illegal, departed, divided, or multi-clause. Both retained TLA pilot `AgentError: no legal targets` failures from MTG-259 (seeds `32857` and `33434`) have explicit root-cause diagnoses, independent directed behavior witnesses, and verified shared-path coverage; a catalog-wide guard in `definitions.rs` locks target-provenance invariants across all authored cards. Academy narration (`presentation_lines.rs` / "Since your last move") stays untouched for MTG-444.

**Headless acceptance check (demo):**

```bash
CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 \
  --manifest-path managym/Cargo.toml \
  -p managym-engine --lib -E 'test(target_authority_tests) | test(resolution_tests::counter) | test(effect_value_keeps_target_lki) | test(per_recipient_amount)' && \
CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 \
  --manifest-path managym/Cargo.toml \
  -p managym-cards --test tla -E 'test(solstice_revelations)' && \
CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 \
  --manifest-path managym/Cargo.toml \
  -p managym-cards --test catalog -E 'test(definitions::)'
```

Acceptance requires:
1. All debug Rust unit, rules, card, and catalog-definition tests pass with debug assertions enabled (`0` failures), including the new MTG-259 (`Solstice Revelations` → `It'll Quench Ya!`), provenance-fix, and catalog-guard tests.
2. Zero `tests/public_api.json`, pinned-pilot, or Academy narration drift (catalog tokens move only under fix 2's gate): `uv run python scripts/public_api.py check` and `uv run python -m pytest tests/model/test_pinned_pilot.py tests/test_public_api_contract.py tests/test_package_boundaries.py` pass against the atomically rebuilt extension.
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

Reshape the existing shared paths in `managym/src/flow/` instead of adding parallel selectors or card-specific branches. Every target read derives from `(frame.targets, slot.requirement, slot.legal, slot.division)` plus explicit LKI rules (CR 608.2b/h). Concept review (`.lf/scratch/concept-review.html`) cut the fixes no authored card reaches and replaced per-reader patches with single owners.

1. **One slot accessor (`decision.rs`, callers in `resolution.rs`):**
   - Add `EffectFrame::slots(&ObjectSelector) -> Option<impl Iterator<Item = ResolutionTarget>>`: the legal announced slots a target selector names (`Target(_)` first legal slot of the active clause, `Targets(_)` the active clause, `ClauseTarget(i)` clause `i`, `AllTargets` every legal slot); `None` for other selectors.
   - Move every reader onto it: `select` (`4492-4514`), `resolve_affected` (`1934-1950`), `GameValueEnv::property` (`605-612`, reading `target_property` live or LKI per slot), `Effect::Counter` (`3298`, any selected `Target::StackAbility`), `excluded_objects` for `Except::Target` (`4725`, every present active slot), and the per-slot amount loops in `Effect::DealDamage` and `PutCounters` (`2061`). Presence and LKI stay at the call site.
   - `Effect::DealDamage` over a target selector evaluates `effect_value_in(amount, frame, Some(slot), ...)` per slot, deleting the `TargetDivision`-only branch (`3161`). `EffectValue::TargetDivision` reads `self.slot` first.
2. **Divided amounts (CR 601.2d / 602.2b):** Preserve the two authored representations. The compatibility experiment re-authored Biogenic Upgrade with `TargetRequirement.division` and `TargetDivision` and changed the catalog fingerprint. Both representations still retain the amounts in stack-slot order. See Shared mechanisms and Deferred findings.
3. **One announcement frame (`targeting.rs:842-855`, `resolution.rs:5073`):**
   - `announcement_division_total` and `target_clause_filter` build the same frame; only the first binds X. Extract one constructor `(controller, source, x)` used by both, and pass the announced X (`TargetContext.x`; the stacked object's X at copy, retarget and resolution). No authored requirement reads X in `max_mana_value` today, so one unit test over a constructed requirement is the whole witness.
4. **CR 115.7d `PermanentTargeted` on retarget (`retarget.rs:360-374`):**
   - `publish_targets` passes the new targets absent from the old slots to `emit_permanents_targeted`, which already dedupes; changing clause 1 onto a permanent clause 0 already targets emits nothing.
5. **`PlayerSelector::TargetOwner` after departure:** No authored stack or graveyard target reaches this selector. See Deferred findings.
6. **CR 608.2b dependent-target host illegality (`resolution.rs:1557-1561` — verified correct, lock with witnesses):**
   - Keep `host_legal`; add the `Fiery Annihilation` (`AttachedToEarlier`) and `Witness the Future` (`OwnedByEarlier`) hexproof witnesses.
7. **Catalog-wide target-provenance guard (`managym/cards/tests/cards/definitions.rs`):**
   - Over all authored `PrintedCharacteristics` (cards, back faces, meld results, tokens):
     - No `Effect::TargetClause` nested inside non-stack-boundary control flow (`If`, `ForPlayer`, `OptionalPayment`, `Repeat`, `RepeatWhile`, `ForEachTarget`, `SelectCards`, `TargetClause`, `Simultaneously`, `ChooseValue`, `OpponentChoosesRevealed`, `EachPlayerChooses`, `EachPlayerMay`).
     - No triggered ability with target requirements uses `Effect::CounterUnlessPays` (its `frame.context` fallback is Ward's alone). This replaces the dropped `declined_targets` frame flag.
     - Every `ObjectSelector::ClauseTarget(i)` and `PlayerSelector::TargetClause(i)` has `i < requirements.len()` and never appears inside `ForEachTarget`.
     - Every `Effect::TargetCreaturesDealPowerDamageToLastTarget` has exactly 2 requirements, the second with `min == max == 1`. `split_last` stays: retained illegal slots keep the last slot the victim.
     - Related requirement lists stay inside what the one-clause lookahead in `relations_admit` proves: at most one mandatory later clause carries a relation, and no clause with `min > 1` precedes a mandatory `DistinctFromEarlier` clause. The card that first breaks this brings the feasibility search with it.
     - Multi-mode (`max > 1` / `up_to > 1`) spells and triggers never mix inferred targets across modes without `TargetClause`.
     - No untargeted spell or ability (0 target requirements) references any `Target`-family selector, condition, or value.

**Dropped by concept review (no authored card reaches them):** the `EffectFrame.declined_targets` flag, the clause-indexed rewrite of `TargetCreaturesDealPowerDamageToLastTarget`, and the `can_complete_mandatory_clauses` backtracking search.

## Source of truth & affected surfaces

- **Canonical engine authority:**
  - `managym/src/flow/targeting.rs` (clause availability, candidate filtering, multi-clause relation feasibility, division announcement).
  - `managym/src/flow/retarget.rs` (stack copies, retarget completion, `PermanentTargeted` publication).
  - `managym/src/flow/resolution.rs` (`EffectFrame::for_stack`, `resolution_targets`, `GameValueEnv`, `players_for_selector`, `select`, `excluded_objects`, `execute_frame_effect`, `target_clause_filter`).
  - `managym/src/flow/decision.rs` (`EffectFrame::slots`, `ResolutionTarget`).
- **Consumers & tests:**
  - `managym/src/flow/target_authority_tests.rs` & `managym/src/flow/resolution_tests.rs` (unit/rules provenance witnesses).
  - `managym/cards/tests/cards/tla.rs`, `fdn.rs`, `vow.rs` (card-level MTG-259 and CR 608.2b witnesses).
  - `managym/cards/tests/cards/definitions.rs` (catalog-wide static provenance guard + negative tests).
  - `managym/_managym.cpython-313-darwin.so` (atomically rebuilt Python extension).
- **Absent / error states:**
  - Declined or all-illegal active clause → `active_targets()` empty, `primary_target()` `None`, all `Target`-family selectors/conditions/values produce empty / `false` / `0` (never fall back to `source`, `context`, or another clause).
  - Resolving `CastDuringResolution` keeps the resolving spell/ability on the stack until `begin_cast` finishes placing the cast spell, so counterspells targeting the resolving spell succeed at cast time and fizzle cleanly at resolution.
- **Docs updated (`write-docs`):**
  - `docs/engine.md` (`## Cards as programs`, `### Targets`, `## Resolution contracts`)
  - `managym/README.md` (`## Architecture` targeting & divided-clause notes)
  - Both docs describe the retained spell-level division for Biogenic Upgrade and the clause-level representation for divided targeting.
- **Unchanged surfaces:**
  - Academy narration (`managym/src/flow/presentation_lines.rs`, `academy/ui`) — owned by MTG-444.
  - `tests/public_api.json`, authored catalog tokens and content, the pinned TLA pilot, frozen `experiments/data/mtg213/gpu-v10-20261105/` artifacts, and `managym/perf/baseline.json`.

## Boundaries & security

- **Performance & inline size:** `EffectFrame::slots` iterates the frame's own slots without an intermediate allocation.
- **Memory & test limits:** All validation runs locally on small constructed fixtures well under CI's 5-minute nextest limit and laptop RAM budget (`CARGO_BUILD_JOBS=2 --test-threads 2`). No artificial load, random-game search, or paid compute.
- **Security:** `lf security-review` is **not** needed — offline deterministic rules engine changes with no auth, secrets, network I/O, or untrusted input surfaces.

## What goes

- The per-reader selector matches in `select`, `resolve_affected`, `property`, `Counter` and `excluded_objects`, and the `TargetDivision`-only branch in `Effect::DealDamage`: all read `EffectFrame::slots`.
- The second announcement-frame construction in `target_clause_filter`.
- **Exclusions:** No Academy narration edits (MTG-444), catalog token changes, or edits to frozen MTG-213/MTG-259 evidence files or deck admission rules.

## Passes

- **Pass 1 — `bec48765f8` (started at `b58bd818a4`):** Landed shared slot reads, announced X, exact retarget events and the ordinary, Flashback and exile MTG-259 witnesses. Debug nextest passed 54 target-authority tests (58.37s build / 0.963s tests), four Solstice card tests (43.83s / 0.064s, including the non-test engine layout assertions at build), and four counter/LKI resolution tests (0.03s / 0.025s). Formatting and diff checks passed. The original-scope verifier preview selected all 17 card roots plus Rust and Python suites, so broad verification stays with CI.

- **Pass 2 — `a5d1928c68` (started at `b96f30f79d`):** Added the catalog guard and its negative fixtures, and witnessed legal-slot countering, `Except::Target`, LKI, divided counters and both linked-host hexproof cases. Ten directed debug tests passed (43.30s build / 0.165s tests), and the two guard tests passed after extending coverage to granted and replacement-triggered abilities (1.71s / 0.019s). The candidate Biogenic Upgrade re-authoring passed the pinned pilot and API checks but changed catalog identity, so the re-authoring was reverted. The verifier preview at the original base again selected all 17 card roots, rules, conformance and Python checks. No passing verifier receipt was produced. Full suites and Engine Budget are deferred to CI.

- **Pass 3 — verified `a5d1928c68`:** Atomically rebuilt the retained catalog's dev extension (8.64s build). Twenty-five directed debug tests passed (7.74s build / 0.222s tests), including the complete definitions module, all Solstice witnesses, and cold restore for Rolling Thunder and Gandalf divisions. The public API check passed (2.06s), and 76 pinned-pilot, API contract, package boundary, Academy stack-target and replay tests passed (17.03s). Formatting and diff checks passed.

- **Pass 4 — `16e4444c65` (started at `a2b59edd3d`):** Kept singular property reads on the active clause unless the recipient belongs to it. Both new witnesses reproduced 2 instead of 4 before the fix (56.98s). Four directed engine tests passed (41.31s), including 4 damage and 4 counters across clauses, 4 and 2 per recipient within one clause, and unchanged division/share reads. Both Biogenic Upgrade tests passed (42.42s). The rebuilt dev extension (50.93s) returned the same content digest. Formatting and diff checks passed. The original-base verifier preview selected all 17 card roots plus rules, conformance, vector and Python checks. No full verifier receipt was produced. Those suites and Engine Budget stay with CI.

- **Compress pass (started at `daae1947cc`).** The catalog audit borrows each placed program. Counter resolution handles ability slots in an explicit loop. The three Solstice Revelations witnesses run through the TLA card fixture, including an ordinary cast action from exile with an exact play grant. The card crate check passed. All 82 focused debug tests passed in one nextest build (55.51s build, 0.692s tests).

- **Publication review — `635d532889`:** Synced cleanly with `7ecaa35f17`, clarified the docs, and tightened the catalog guard. A counter tax now requires one mandatory stack target, and a fight victim must still be mandatory after kicker or X. The new mixed stack-or-permanent case failed before the guard fix. The original-base diff verifier passed all 17 card roots (2,610 tests), 370 rules tests, three conformance catalog tests, 40 vector unit tests, and 235 Python tests against its rebuilt dev extension. All 796 engine unit tests and 76 additional pinned-pilot, API contract, package, Academy target, and replay tests passed. The public API snapshot, catalog content digest, and complete catalog token output match the base. Engine Budget remains with CI.

## Shared mechanisms

**Announced divisions (CR 601.2d, 602.2b).** Forge attaches `DividedAsYouChoose` to Biogenic Upgrade's counter-placement instruction, copies the allocations by corresponding target, then doubles counters in a subability. XMage uses `TargetCreaturePermanentAmount(3)` and pairs `DistributeCountersEffect` with a second effect that reads each creature's current count. Both separate the announced amount from the resolution-time count. Managym keeps each amount with its announced slot, including on a copy with changed targets. `rna::biogenic_upgrade_announces_shares_and_loses_only_an_illegal_targets_share` also checks already-present counters, and `rna::biogenic_upgrade_copy_keeps_the_division_when_retargeted` checks unequal amounts after retargeting. [Forge card](https://raw.githubusercontent.com/Card-Forge/forge/master/forge-gui/res/cardsfolder/b/biogenic_upgrade.txt), [Forge copy projection](https://github.com/Card-Forge/forge/blob/master/forge-ai/src/main/java/forge/ai/simulation/SpellAbilityChoiceCopier.java), [XMage card](https://raw.githubusercontent.com/magefree/mage/master/Mage.Sets/src/mage/cards/b/BiogenicUpgrade.java).

## Deferred findings

- **Biogenic Upgrade catalog migration:** Changing only `rna.biogenic_upgrade` to clause division reduced its definition token row from 43 to 41 and changed `content_digest` from `bd2b23f54d4c4712db37860247ada4679e9f514704e1637347b3ee08f6236d85` to `690e772c3da23ca8a5e770866d5bff1460175727a8045297d658040b22f57ab0` across atomically installed dev wheels. The pinned TLA pilot and public API check passed on the candidate, so neither alone is a catalog-identity gate. The Engine Budget benchmark was not run locally. Restored `rna.rs` and its original catalog program, and did not remove the spell-level share path. Revisit when a catalog refresh can explicitly handle the persisted vocabulary and replay identities.
- **Stack or graveyard `TargetOwner`:** The sole authored use is *Clash of Elements* (`cards/src/fra.rs`). `OwnerPutsIntoLibrary` targets only a permanent, moves it to the library, then applies the two damage via `TargetOwner` only if the top placement happened. The permanent branch already uses `with_permanent_or_lki`, so no owner is lost on that path. Leave stack and graveyard ownership behavior alone until a card reaches it.
