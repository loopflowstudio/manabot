# MTG-685: Reshape TargetSpec into one target clause over a set of zones

## User-visible outcome

- **Card authors and rules engineers** define any single-zone or cross-zone target clause (including future combinations like battlefield + graveyard + stack, or owner/controller filters across zones) using one composable `TargetSpec` struct over a `ZoneSet`, with `controlled_by` / `owned_by` and a `CardPredicate`, without adding new `TargetSpec` enum variants or new arms in `resolution.rs`, `triggers.rs`, `ability_description.rs`, and `heuristic/`.
- **Players, Academy, and replays** see identical complete legal target offers, unchanged offer ordering (players -> graveyards -> one newest-first stack walk interleaving spells and abilities -> battlefield), `up_to` decline options, Aura enchant legality, retargeting, and resolution rechecks (CR 608.2b).
- **Policy training and checkpoint loading** receive structural `TargetSpec` / `ZoneType` / `Actor` tokens in `catalog_tokens()` and `runtime_tokens()`; every retired `TargetSpec::*` variant and `/TargetSpec::*` closing structure token is classified in `managym/src/cards/token_renames.rs` so stored v11 checkpoints remain loadable, with a declared pilot break recorded via `scripts/pinned_pilot.py record --reason`.

## Done when

Derived from the `coverage` wave `GOAL.md` (faithful rules, complete choices, one canonical authority, bounded runtime, no variant bloat per card):

1. `TargetSpec` (`managym/state/src/ability.rs`) is a single struct over `ZoneSet` (`managym/state/src/zone.rs`), optional player selector, clause-level `controlled_by` / `owned_by` (`Actor`), stack-ability flag, single-target flag, `CardPredicate`, and one-level `any_of` for alternatives (`CreatureOrSpell`); all 25 legacy enum variants (including `PermanentOrGraveyardCard` and `SpellOrAbility` from MTG-580 on `origin/main`) are gone.
2. `GraveyardCardYouOwnWithinSourcePower` is gone: `fdn.fiendish_panda`, `fdn.alesha_who_laughs_at_fate`, and `tla.sandbender_scavengers` express their power cap through the existing `TargetRequirement.max_mana_value = Some(Box::new(EffectValue::SourcePower))`, preserving live power and departed-source LKI behavior.
3. All engine targeting, Aura enchant checks, retargeting, candidate ordering, `up_to` declines, descriptions, and heuristics run through the reshaped `TargetSpec`, with zero regression in debug Rust tests, card test roots, `observability`, `catalog`, and `size_of` ceilings in `managym/src/flow/game.rs`.
4. `managym/src/cards/token_renames.rs` classifies every retired `TargetSpec::*` and `/TargetSpec::*` token, `managym/src/agent/record_vocabulary.rs` removes the retired `TargetSpec::Ability` runtime token registration, `scripts/pinned_pilot.py record --reason` records the declared token break, Academy fixtures are refreshed with zero offer-label drift, and current conformance / authored-match receipts match the rebuilt extension.
5. Release `bench_steps` and `bench_search` trajectories keep the exact pinned behavioral digests from `managym/perf/baseline.json` (confirming behavioral and heuristic parity across full games).

## Demo and acceptance check

**Demo:** Author a cross-zone targeting clause (e.g., `TargetSpec { zones: ZoneSet::of(&[ZoneType::Battlefield, ZoneType::Graveyard]), whose: Whose::owned_by(Actor::You), predicate: CardPredicate::creature(), ..Default::default() }` or `TargetSpec::creature_or_spell()`) in a directed test without adding any `TargetSpec` variant; observe complete legal offers across both zones in canonical order, `up_to` decline when `min == 0`, owner/controller discrimination after `GainControl`, and valid learning tokens passing `missing_program_tokens`.

**Headless acceptance commands** (run after rebuilding the extension from `managym/`):

```bash
# 1. Debug Rust state, engine targeting, rules, and conformance suites
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  -p managym-state -p managym-engine --test-threads 2
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  --test rules_tests --test semantic_conformance_tests --test-threads 2

# 2. Card catalog, observability, and all card test roots
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  -p managym-cards --test catalog --test observability \
  --test fdn --test fin --test fra --test hob --test sos --test tdm --test tla --test tle --test vow \
  --test a_c --test d_g --test h_l --test m --test n_r --test s_z \
  --test-threads 2
uv run --no-project python scripts/card_tests.py

# 3. Python policy binding, pinned pilot, learning projection, Academy fixtures, authored-match parity
uv run --extra dev pytest \
  tests/model/test_pinned_pilot.py \
  tests/semantic/test_learning_projection.py \
  tests/academy/test_learn_setup.py \
  tests/academy/test_choice_navigation.py \
  -q
uv run --extra dev python -m conformance.authored_match_parity verify
uv run --extra dev --extra artifacts --extra reports pytest \
  tests/semantic/test_elemental_world.py \
  tests/eval/test_evaluation_models.py \
  tests/eval/test_mirror_admission.py \
  tests/training/test_monitor_evaluation.py \
  tests/model/test_choice_separability.py -q
```

Expected result: every suite exits 0, `test_pinned_pilot.py` loads `pilot.safetensors` with zero unexplained tokens and verifies the newly recorded `game.json`, and `authored_match_parity verify` passes with identical Command count and live/headless/replay agreement.

## Source of truth

### 1. `ZoneSet` in `managym/state/src/zone.rs`

A 1-byte `Copy` bitset over `ZoneType` (the `Keywords` idiom in `managym/state/src/card.rs`):

- `ZoneType::ALL: [ZoneType; 7]` in declaration order (`Library`, `Hand`, `Battlefield`, `Graveyard`, `Stack`, `Exile`, `Command`).
- `#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)] pub struct ZoneSet(u8);`
- `const fn` constructors and queries: `ZoneSet::EMPTY`, `single(zone)`, `of(&[ZoneType])`, `is_empty()`, `contains(zone)`, `union(other)`, `iter()`.
- `Serialize` emits `collect_seq(self.iter())` (canonical `ZoneType::*` tokens, declaration order, no wrapper token); `Deserialize` reads `Vec<ZoneType>`.

### 2. `TargetSpec` in `managym/state/src/ability.rs`

Replace the 25-variant enum (post-MTG-580) with one struct. The clause carries `Whose` (`ObjectOwnership` until pass 6) beside the zones. Trigger subjects and battlefield scopes use the same restriction. `CardPredicate`, `predicate.rs`, `layers.rs` and the statics matchers are untouched; `Actor` stays in `ability.rs`.

```rust
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct TargetSpec {
    /// Which players may be targeted; `None` means no player.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub players: Option<Actor>,
    /// Zones whose permanents, cards and spells may be targeted. `Stack` means
    /// spells; stack abilities are a separate flag because a characteristics
    /// predicate does not apply to them (they are still objects, CR 109.1).
    #[serde(skip_serializing_if = "ZoneSet::is_empty")]
    pub zones: ZoneSet,
    /// Owner and controller relative to the source's controller.
    #[serde(skip_serializing_if = "Whose::is_any")]
    pub whose: Whose,
    /// Activated or triggered abilities on the stack.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub abilities: bool,
    /// Only stack objects with a single target (meaningful on the stack only).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub single_target: bool,
    #[serde(skip_serializing_if = "CardPredicate::is_default")]
    pub predicate: CardPredicate,
    /// Alternatives whose condition differs by kind. Branches are flat: a branch
    /// carries no `any_of` of its own (asserted by the constructor).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub any_of: Vec<TargetSpec>,
}
```

- `Actor` gains `Default` (`AnyPlayer`) and `is_any()`. `controlled_by` is checked against `permanent.controller` / the spell's controller with the chooser the matcher already holds; a graveyard card has no controller, so a `controlled_by` other than `AnyPlayer` never matches one. `owned_by` restricts graveyard enumeration to the chooser's or the other seat's graveyard and checks owner on permanents and spells.
- Constructors keep card definitions concise: `objects(zones, predicate)`; battlefield `permanent(p)`, `permanent_you_control(p)`, `permanent_opponent_controls(p)`, `permanent_you_own(p)`, `creature()`, `creature_you_control()`, `creature_opponent_controls()`, `land_you_control()`; graveyard `graveyard_card(p)`, `graveyard_card_you_own(p)`, `graveyard_card_opponent_owns(p)`; players `player()`, `opponent()`, `any_target()`, `player_or_planeswalker()`, `opponent_or_planeswalker()`; stack `spell()`, `spell_matching(p)`, `ability()`, `spell_or_ability()`, `spell_or_ability_with_single_target()`, `spell_or_permanent(p)`, `permanent_or_graveyard_card(p)`, `creature_or_spell()` (the only `any_of` user); `any_of(branches)` asserts flat branches.
- Queries are flat loops over self plus `any_of` (never recursion): `accepts_players()`, `accepts_zone(zone)`, `accepts_abilities()`, `is_battlefield_only()`.
- `TARGET_PLAYER` (`ability.rs`) becomes a `const` via `const fn` constructor or a `LazyLock`.

### 3. Candidate order (`target_candidates`, `managym/src/flow/triggers.rs:1084`)

Today each variant walks one domain; spells and abilities that a clause both accepts come out of **one** newest-first stack walk, interleaved (`SpellOrAbilityWithSingleTarget` / `SpellOrAbility` map `StackObject::as_target`). The reshaped walk keeps that exactly:

1. players by seat (when `players` is set);
2. graveyards by seat, only the chooser's for `owned_by: You`, only the other seat's for `Opponent`;
3. the stack once, newest first, keeping each object the clause accepts (spells when `Stack` is in a zone set, abilities when `abilities`);
4. the battlefield in the existing player/zone order.

Each domain is walked at most once across `any_of` branches, so there are no duplicate offers. A directed test puts a spell above an ability above a spell and checks the interleaved offer order for `spell_or_ability()`.

### 4. Power cap via `TargetRequirement.max_mana_value`

`GraveyardCardYouOwnWithinSourcePower` folds into `graveyard_card_you_own(p)` plus `TargetRequirement.max_mana_value = Some(Box::new(EffectValue::SourcePower))`. `EffectValue::SourcePower` (`resolution.rs:534`) is **not** widened. The printed-power (`Asker::PendingSpell`) and `permanent_power_or_lki` / `object_pt` fallbacks the special branch had (`resolution.rs:4384-4399`) move into the `requirement.max_mana_value` check just below it, applied when the bound is `SourcePower`, so the three cards keep their behavior and no other reader of `SourcePower` changes.

### Design choices made for review (headless)

1. **"Whose" on the clause (`controlled_by`, `owned_by` on `TargetSpec`), not on `CardPredicate`.** Passed over: fields on `CardPredicate` with an `ObjectOwnership` perspective threaded through layers and statics (the earlier plan), and that plus retiring `Matching.controlled_by` / `Scope` control variants (~235 uses). *Why:* a predicate is evaluated in many places with no "you" (layer scopes, recorded spells, LKI), so predicate placement invents a perspective, a missing-perspective failure state and a third spelling of control; the target matcher already holds the chooser. Field placement fixes the token layout of every targeted ability, so it is decided before the one declared pilot break. **Departs from the brief's wording** "with a CardPredicate for owner and controller" while keeping its outcome (no new variant for a cross-zone or whose-restricted target). See `scratch/questions.md`.
2. **Single flat struct with one-level `any_of`** (passed over: small enum `{ Objects, Player, Ability, AnyOf }`; a set over the five `Target` kinds instead of zones). *Why:* the Task is "over a set of zones" and a future "card in exile" reads as a zone; all but `creature_or_spell` stay flat. The flat struct admits meaningless combinations (`single_target` with `{Graveyard}`); field docs say what each ranges over.
3. **`ZoneSet(u8)` bitset serializing as `Vec<ZoneType>`** (passed over: `Vec<ZoneType>`). *Why:* 1-byte `Copy`, order-independent equality, same `ZoneType::*` tokens.
4. **Power cap through `max_mana_value`, fallbacks local to the bound check** (passed over: a `within_source_power` flag; widening `EffectValue::SourcePower`). *Why:* one owner for the bound; no behavior change for other `SourcePower` readers. Widening the shared value is a separate question with its own cards.

## Affected surfaces and consumers

- **Branch base:** synced with `main` (MTG-580 and VOW player Auras included).
- **State:** `managym/state/src/zone.rs` (`ZoneType::ALL`, `ZoneSet`); `managym/state/src/ability.rs` (`TargetSpec`, constructors, `Actor::{Default, is_any}`, `TARGET_PLAYER`, `Effect::gain_control_untap_and_grant_haste`, remove `TargetSpec::reads_source_power`); `managym/state/src/card.rs` (`CreatureYouControl` helper).
- **Engine (`managym/src/flow/`):** `resolution.rs` (`target_is_legal`, `permanent_matches_spec`, clause filter: delete the special branch, move its fallbacks into the `max_mana_value` check); `triggers.rs` (`target_candidates` per section 3); `functioning_abilities.rs`, `decision.rs`, `resolution_tests.rs`, `target_authority_tests.rs`, `mana/tests/manual_payment.rs`.
- **Agent (`managym/src/agent/`):** `ability_description.rs` (`target_description` formats the struct with the existing idiomatic phrases, including `controlled_by`/`owned_by`); `decision_surface.rs` (`single_target_offer`, `compound_targets_for_action`); `heuristic/impact.rs` and `heuristic/knowledge.rs` (`accepts`, `accepts_stack`, `target_side`, graveyard-recursion polarity read `owned_by`); `record_vocabulary.rs` (remove `("TargetSpec", &["Ability"][..])`; keep `("ZoneType", &["Stack"][..])`).
- **Tokens:** `managym/src/cards/token_renames.rs` classifies all 25 retired `TargetSpec::*` variants and every retired `/TargetSpec::*` closing token (including `/TargetSpec::Ability`); `tests/fixtures/pinned_pilot/v11/game.json` re-recorded with `scripts/pinned_pilot.py record --reason`.
- **Cards, tests, docs:** `managym/cards/shared/src/lib.rs`, every set file under `managym/cards/src/` (plus `emblems.rs`); `managym/cards/tests/cards/{definitions,dsk,fdn,fra,observability,ody,vow}.rs`; `managym/tests/rules/cr_*.rs`; `tests/semantic/test_learning_projection.py:153`; `docs/engine.md` (written ahead of implementation: `lightning_bolt` example and `### Targets` section).
- **Receipts (definition serialization changes):** Academy fixtures via `scripts/refresh_academy_fixtures.py`; new semantic-kernel evidence beside `conformance/semantic-kernel-w17-v6/` (update `managym/tests/semantic_conformance_tests.rs`, `conformance/README.md`); authored-match and parity receipts (pins in `conformance/authored_match_receipt.py`, `conformance/authored_match_parity.py`).

## Absent and error states

- **Empty `TargetSpec::default()`**: zero candidates, every target illegal.
- **`controlled_by` on a graveyard card**: no controller (CR 109.4), so not legal; "creature you control or creature card in your graveyard" is two `any_of` branches.
- **`single_target` off the stack**: only `StackSpell` / `StackAbility` can satisfy it.
- **Nested `any_of`**: rejected by the `any_of` constructor's assertion.
- **Duplicate candidates across branches**: each domain walked once.
- **`up_to` (`TargetRequirement.min == 0`)**: decline stays offered beside legal targets.
- **Unclassified retired tokens**: `manabot/policy/binding.py` refuses the checkpoint; `token_renames.rs` classifies all retired names, checked by `tests/model/test_pinned_pilot.py` and `token_renames::tests`.
- **Catalog vocabulary completeness**: every `TargetSpec` field (`players`, `zones`, `controlled_by`, `owned_by`, `abilities`, `single_target`, `predicate`, `any_of`) is emitted by at least one real card, so `missing_program_tokens` admits runtime projections.

## Operational boundary

- **Inline size ceilings (`managym/src/flow/game.rs`):** verify `size_of` tests pass unchanged.
- **Engine Budget (`managym/perf/baseline.json`):** `bench_search` / `bench_steps` keep pinned trajectory digests and stay within 10%. Digests only catch an ordering change if a benchmark reaches that position, so the directed order test (section 3) is the real guard.
- **Local compute:** `CARGO_BUILD_JOBS=2`, `--test-threads 2`, one Cargo invocation at a time.

## Exclusions

- No changes to `Target` (`managym/state/src/game_object.rs`), `protocol/*.schema.json`, `manabot/` runtime modules, `academy/ui/`, or `ObservationConfig.policy_input_version` (stays v11).
- No new targeting support for Hand/Exile/Library objects (no current card targets them; `ZoneSet` already accepts any `ZoneType` when a future card needs it).
- No rewriting of frozen conformance evidence or historical receipts; record new named receipts per `conformance/README.md`.

## What goes

- All 25 variants of `enum TargetSpec` (23 on base + `PermanentOrGraveyardCard` and `SpellOrAbility` after syncing `main`).
- `TargetSpec::reads_source_power()` in `managym/state/src/ability.rs`.
- The `TargetSpec::GraveyardCardYouOwnWithinSourcePower` special branch in `managym/src/flow/resolution.rs:4384-4399`.
- `("TargetSpec", &["Ability"][..])` in `managym/src/agent/record_vocabulary.rs:271`.
- Legacy `TargetSpec::AnyTarget` variant assertions in `managym/cards/tests/cards/observability.rs:6646` and `tests/semantic/test_learning_projection.py:153`.
- Nothing is left behind as a legacy adapter or dual path.

## Docs written

- `docs/engine.md` — updated the `lightning_bolt` example (`TargetSpec::any_target()`) and added `### Targets` under `## Cards as programs` documenting `TargetSpec`, `ZoneSet`, constructors, `controlled_by` / `owned_by` semantics, flat `any_of`, canonical offer order, and `TargetRequirement.max_mana_value` with `EffectValue::SourcePower`. Keep the implementation aligned with this doc (or update it if anything changes during implementation).

## Passes

- **Passes 1–2 done in `35257ebbe`:** engine and card catalog migrated together (one pass: the engine test build links the catalog), including power-cap clauses, token retirements and observability guards. Diff verifier passed (2,385s receipt).
- **Pass 3 done in `89d6ecde2`, `56a334b9b`, `c28992ddd`:** synced VOW cards and player Auras migrated (shared player selector for targeting and Aura attachment); declared v11 pilot recording (83 decisions, fingerprints and probabilities retained; 1,888 programs, 622-token max unchanged); Academy fixtures with no offer drift; `target-clauses` semantic receipts (14 cases, 2,810 Commands); 174-Command authored tape agrees live/headless/replay; release `bench_steps` and `bench_search` match pinned digests; `verify_plan.py run --base aeca21797` passed in 1,598s. Paired Engine Budget timing runs in CI (not yet run: no PR).

- **Pass 4 done in `f0069218d` from `fff33732e`:** `TargetSpec` owns kind admission. Legality, candidate walks, descriptions and the heuristic share its queries. The formatter traverses branches for wording, and graveyard polarity uses the same zone admission query.
  - Focused target authority passed 35 tests in 691.11s including build, with a directed rejection of a graveyard branch requiring a single stack target. Debug nextest passed 691 state and engine tests in 61.52s.
  - `verify_plan.py run --base fff33732e` passed in 838.977s. It covered 3 conformance tests, 293 rules tests (2 ignored), 2,138 card tests across 17 roots, 40 vector tests and 218 Python tests.
  - The retained evidence passed against the rebuilt extension. Pinned pilot, learning projection and Academy checks passed 28 tests in 34.43s. Authored-match parity reproduced 174 Commands and 1,050 viewer checks in 49.96s. Rust semantic conformance passed 20 tests in 21.81s including build.
  - Release `bench_steps` matched 512 games, 117,146 steps and the pinned digest in 8.00s. Release `bench_search` matched all three seed digests in 136.55s. The paired Engine Budget timing gate awaits PR CI.

- **Pass 5 done in `63d2a764c`, `f4cb1ca75`, and `cf52a3a82`:** targets, trigger subjects, battlefield scopes and exclusions share `ObjectOwnership`. The directed test checks a stolen creature before control changes, after the change, and through departed-object information. Eleven focused Rust tests passed in 65.24s including build. The diff verifier from `39230c74b` passed in 120.961s with 3 conformance, 295 rules, 2,141 card, 40 vector and 218 Python checks. The focused policy and Academy run passed 36 tests in 13.01s. The semantic corpus checked 14 cases and 2,810 Commands in 16.14s, and authored parity matched all 174 Commands with 1,050 viewer checks in 19.10s. All five Academy fixtures refreshed with identical offer labels. Engine Budget timing remains for CI.
- **Pass 6 (next): close the gate and name "whose".** Decided headless from the concept review of `53f5c4451` (2026-12-04, its options 1a and 3a); for ship-review below.
  - Delete the clause-shape condition (`is_any_target() || is_battlefield_only() && ownership.is_any() && any_of.is_empty()`) from `compound_targets_for_action` (`managym/src/agent/decision_surface.rs:1415`); keep the count, X, opponent-chooses, cast-option and mode checks. Delete `TargetSpec::is_battlefield_only` (`ability.rs:3484`), which loses its only caller. The gate feeds `Game::compound_offers`, an experimental projection read only by Rust tests; Academy Play binds the action-aligned `decision_surface()` and never reads it, so no Academy fixture moves and no Play proof is owed.
  - Directed test in `structured_offers.rs`: "target creature you control" and a counterspell each bind in one compound offer and lower to cast + target. Counterexample to check: a kind the compound path cannot label or price (`subject_and_label` for a stack ability, `target_leaves_cost_payable` for a graveyard card). If one fails, state the limit as one clause query on `TargetSpec` naming the kinds that lower, never as probes of ownership or `any_of`.
  - Rename `ObjectOwnership` → `Whose`, field `ownership` → `whose` (`whose: Whose::controlled_by(Actor::You)`) on targets, `TriggerSubject::Matching`, `Scope::Permanents` and `Except::Matching`, plus `ownership_description`. The field name is a learning token; rename before the vocabulary ships and re-record the pinned pilot under this Task's one declared break (`scripts/pinned_pilot.py record --reason`), then refresh this Task's `target-clauses-composed-values` receipts and Academy fixtures if their digests move.
  - Same pass: fold the owner re-check in `resolution.rs:398` and `proposed_event.rs:1999` into one `Whose` helper so `Scope::owned_by()` goes (keep walking only the controller's seats); `fra.rs:4490` writes `Whose::default()` / the any form instead of `controlled_by(Actor::AnyPlayer)`.
  - Teaches: whether compound lowering covers every target kind, and the cost of the vocabulary rename on stored artifacts.
- **Pass 7 done in `74ba76bee` and `c7219e07b`:** synced MTG-622's shared source-power read for bare and arithmetic bounds, then restored one-sentence instructions on Fiendish Panda, Alesha and Sandbender Scavengers. The four focused tests passed in 37.79s with the build. `verify_plan.py run --base 74ba76bee` passed in 110.864s across conformance, rules, vector and Python checks.
- **Pinned pilot done in `f4cb1ca75`:** one declared MTG-685 recording covers the final target and ownership vocabulary. The original weights, all 83 choices, offer fingerprints, and probabilities match the previous recording.

## Review targets

For the review after pass 6 (earlier targets 1–4 met at `53f5c4451`):

1. No reader outside `ability.rs` probes `TargetSpec` fields to decide admission or grouping: `compound_targets_for_action` reads only the requirement's count/X/chooser and the spell's cast option and modes; `is_battlefield_only` is gone. The formatter's wording walk stays the one field reader.
2. A directed test binds "target creature you control" and a counterspell each in one compound offer and lowers each to cast + target; any kind that cannot lower is excluded by one named `TargetSpec` query with a test.
3. Owner and controller read as "whose" everywhere: no `ObjectOwnership` or `ownership` field remains in Rust, docs or tokens; `docs/engine.md` shows `whose:`; the pinned pilot records the final vocabulary with all 83 choices and probabilities unchanged; `token_renames.rs` has no entry for the pre-merge `ownership` spelling (it never shipped).
4. `Scope::owned_by()` is gone; battlefield-scope readers call one `Whose` check while still walking only the controller's seats.
5. Receipts and fixtures this Task owns match the rebuilt extension (pinned pilot, `target-clauses-composed-values` semantic and authored receipts, Academy fixtures with identical offer labels).

## Deferred findings

- **One-step cast in Academy Play** (File Task, Game). A new `decision_group` kind beside combat and Scry, compiled to cast + target on a clone, raw offers folded while drafting, native Commands recorded; Academy panel, fixtures and a Play proof. It also settles whether the unconsumed `compound_offers` / `compound_commands` / `structured_priority_offers` are deleted or become what that group projects. **Ship-review: this revisits the 2026-12-03 direction that put the "Academy one-step cast gate" in this Task.** That direction assumed the gate drove Play; live `GameSession` showed Play publishes a plain cast and rejects answers by contract (CLAUDE.md "rejects nonempty `Command.answers`"). Pass 6 keeps the direction's code intent (the gate stops restating the old variant list) and defers the Play behavior; alternative passed over: build the group here (new feature outside the target clause).
- **`StaticScope` / `EntryScope` / `EntryCopyScope` onto predicate + `Whose`** (File Task, after this lands). Five `StaticScope` variants are `TriggerSubject::Matching { whose, predicate, another }` under other names (198 card uses, 28 entry-scope uses); keep `Attached`, `This`, `SpellsYouControl` as relations. Deferred: this diff does not touch those types, five Tasks wait on this branch, and retiring variant tokens needs a second declared pilot recording a person decides.

## Review notes (concept reviews of `f0069218d` and `53f5c4451`)

- **Settled (Jack Heart, 2026-12-03):** "whose" stays on the clause (`controlled_by` / `owned_by` on `TargetSpec`), not in `CardPredicate`; pass 5 moves triggers and `Scope` onto the same form. Ship-review need not re-ask it.
- **Landing order:** MTG-577, 579, 581, 582, 611 and 622 author targets in the enum spelling and will not compile after syncing with this branch. The rename is mechanical (constructors mirror the old variants); land this early.
- **PR body:** say the heuristic changed on purpose — graveyard-return polarity covers any clause accepting the graveyard, opponent-owned graveyard clauses are valued (`tla.the_rise_of_sozin` reanimation now beneficial). Bench digests do not reach those cards.
- **Hot path:** `predicate.is_default()` builds and compares a `CardPredicate` per candidate per admitted branch (four sites in `resolution.rs`). First suspect if CI Engine Budget timing moves; paired timing awaits PR CI.
- One type answers for an alternative (`targets_*`) and the whole clause (`accepts_*`); only the formatter calls the former outside `ability.rs`, over `branches()`. Fine.
- Hand/exile/library zones are admitted by `targets_zone` but not walked by `target_candidates`; the first card targeting them adds the walk.
- `Whose` was chosen over `ControlAndOwnership` (long, still read as ownership at call sites) and over keeping `ObjectOwnership` (conflates CR 108.3 owner and 108.4 controller). Reversible after merge only through `token_renames.rs` entries.

## Compress verification

At `60f281a11`, callers filter a borrowed candidate iterator. The directed
offer-order test covers players, graveyards, the stack and the battlefield in
one position, including a creature that matches two branches.

- `CARGO_BUILD_JOBS=2 cargo check -p managym-cards` passed.
- Focused nextest passed 81 tests across target authority, interleaved stack
  offers, heuristic evaluation, Desperate Futurescribe and Roiling Canopy.
  Build time was 3m 35s and the tests ran in 2.46s.

## QA (2026-12-03, at `812bec7a6`)

- 2,000 seeded random games on release wheels of this branch and its base `2e6e2358f` (500 authored Elemental/Lessons pairings, 1,500 decks of 12 sampled cards from the 578 changed definitions; 36,212 target decisions): identical step counts and statuses, no errors. 1,989 matched `toJSON()` at every decision; 11 differ only in the rule text of the three power-capped cards (pass 7).
- Debug wheel: 200 of those games matched the release trail with `debug_assert!` live; `manabot.verify.record_coverage --games 40 --seed 501` covered 8,013 decisions with every id in the catalog.
- Academy Play (heuristic opponent): Lightning Bolt offered both players then every creature; Abrade offered creatures only; casts resolved and the history reads "Cast Abrade, targeting Llanowar Elves". No console errors.

## Sync with composed values and Scene (2026-12-04)

Main at `8e31d35e7` already expresses source power as the source object's
`Power` property. The sync keeps that expression and binds pending printed
power in its evaluator, including when the read sits inside arithmetic.
The pinned pilot passed with its existing recording.

The five Academy fixtures replayed main's Command tapes with the same labels.
The combined catalog's `target-clauses-composed-values` receipts record 14
semantic cases and 2,810 Commands, plus 174 authored Commands and 1,050 viewer
checks across live, headless and replay. Main's historical receipts are kept.

## Sync with the VOW card cohort (2026-12-04)

Main at `46012558b` adds cleave and the remaining VOW cards. The combined
catalog uses zone-set targets and the shared ownership restriction. Wash Away
checks whether a spell was cast from its owner's hand before admitting it.
The pinned pilot passed with its existing recording.

All five Academy fixtures replayed main's Commands with the same offer labels.
The refreshed `target-clauses-composed-values` receipts cover 14 semantic replay
cases, 2,810 Commands and 15 Phase rows. The authored match retains all 174
Commands and their selected offers, with 1,050 viewer checks across live,
headless and replay. Main's VOW receipts retain their recorded revision.
