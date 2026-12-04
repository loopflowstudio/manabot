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

**Demo:** Author a cross-zone targeting clause (e.g., `TargetSpec { zones: ZoneSet::of(&[ZoneType::Battlefield, ZoneType::Graveyard]), owned_by: Actor::You, predicate: CardPredicate::creature(), ..Default::default() }` or `TargetSpec::creature_or_spell()`) in a directed test without adding any `TargetSpec` variant; observe complete legal offers across both zones in canonical order, `up_to` decline when `min == 0`, owner/controller discrimination after `GainControl`, and valid learning tokens passing `missing_program_tokens`.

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

Replace the 25-variant enum (post-MTG-580) with one struct. "Whose" lives on the clause, beside the zones, the way triggers (`TriggerSubject::Matching.controlled_by`) and effects (`Scope`) already say it. `CardPredicate`, `predicate.rs`, `layers.rs` and the statics matchers are untouched; `Actor` stays in `ability.rs`.

```rust
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct TargetSpec {
    /// Which players may be targeted; `None` means no player.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub players: Option<Actor>,
    /// Zones whose permanents, cards and spells may be targeted. `Stack` means
    /// spells only; abilities on the stack are not objects in a zone list.
    #[serde(skip_serializing_if = "ZoneSet::is_empty")]
    pub zones: ZoneSet,
    /// "you control" / "an opponent controls": permanents and spells (CR 109.4).
    #[serde(skip_serializing_if = "Actor::is_any")]
    pub controlled_by: Actor,          // default AnyPlayer
    /// "you own" / "from your graveyard".
    #[serde(skip_serializing_if = "Actor::is_any")]
    pub owned_by: Actor,               // default AnyPlayer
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

- **Branch sync prerequisite:** `origin/main` carries MTG-580 (`7b6a7834c`: `PermanentOrGraveyardCard`, `SpellOrAbility`, unified `Effect::Counter`); this checkout (`88a57c219`) does not. `lf sync main` first in Pass 1.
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

Passes 1 and 2 share one migration because the engine test build links the
card catalog. The pass started at `353e9cd54ca175fcee4d8e089b1f5cce5c575a10`,
which already includes MTG-580 and the authoring docs.

- The card crates checked in 1m 56s. Formatting and `git diff --check` passed.
- The focused Rust run passed all 40 tests in 4.024s (10m 40.54s with the
  cold build). The ability descriptions passed 10 tests in 0.21s, and the
  heuristic passed 40 in 10.49s.
- The diff verifier passed 3 catalog conformance cases in 0.409s, 293 rules
  tests in 173.191s, 2,087 card tests across 17 roots in 153.607s, 57 observation
  and vocabulary tests in 2.486s, 38 vector tests in 38.461s, and 292 Python
  tests in 228.30s. The passing receipt recorded 2,385.094s end to end.
- `scripts/card_tests.py` confirmed the card test roots in 38.754s.
- Both catalogs have 1,828 programs and a 622-token maximum. The before
  measurement used the MTG-681 extension at `e37ad5566`, whose native diff
  from the pass base only adds historical token retirements. The after
  measurement loaded the dev extension installed by the diff verifier and
  found structural `TargetSpec` tokens.
- Strict Clippy stopped in the unchanged `Condition::not` and large enum
  definitions in 12.029s. The non-strict run reached an existing empty-range
  error in `managym/src/flow/play.rs:2486` in 107.45s and reported no
  diagnostics on changed lines.

Passes 1–2 complete in `35257ebbe`. The engine and card catalog migrated together, including the power-cap clauses, token retirements and observability guards.

### Pass 3 complete in `89d6ecde2` and `56a334b9b`

The pass started at `aeca21797`. The sync brought in VOW cards and player Auras
that still used the retired variants. The migration shares the clause's player
selector between targeting and attaching Auras. `cargo check -p managym-cards`
passed in 1.44s, and Maturin rebuilt and installed the dev extension in 235.29s.

- The declared v11 pilot recording retains its checkpoint, seed, decks,
  83 decisions, offer fingerprints and probabilities. The synced catalog before
  and after the migration contains 1,888 learning programs and has a 622-token
  maximum. The pilot and learning projection passed 14 tests in 5.33s.
- The four Academy demos and five navigation positions replayed 402 prefix
  Commands with the same offer IDs and labels. All four demos opened at their
  checked stops. The new `target-clauses` receipts preserve 14 semantic cases
  and 2,810 Commands, and the 174-Command authored tape agrees across Academy,
  headless play and replay, including both viewer presentation digests.
  Academy passed 33 tests in 343.06s. Admission, Elemental and choice tests
  passed all 58 in 222.74s.
- The release build took 428.82s. `bench_steps` matched 512 games, 117,146 steps
  and the pinned digest in 11.85s. `bench_search` matched all three pinned seed
  digests in 68.253s. The paired timing gate runs in CI.
- `uv run --no-sync python scripts/verify_plan.py run --base aeca21797` passed
  for `56a334b9b` in 1,598.297s. It ran 3 catalog conformance tests in 0.042s,
  293 rules tests in 25.919s, 20 semantic conformance tests in 15.965s,
  2,138 card tests in 84.472s, 40 vector tests in 37.125s and 218 Python tests
  in 23.96s. The rules suite retained its two existing ignored audit proposals.
  The focused target tests passed 34 authority cases in 0.752s and the
  interleaved stack case in 0.027s. Zone membership and token retirement
  passed 5 tests in 0.182s. Formatting, scoped Ruff and `git diff --check` passed.

## Review targets

The next concept review passes when the code shows:

1. `TargetSpec` is the struct in section 2 with `controlled_by` / `owned_by` on the clause; `CardPredicate`, `predicate.rs`, `layers.rs` and the statics matchers carry no owner/controller or perspective changes, and there is no `ObjectOwnership` / `reads_player`.
2. `target_candidates` keeps one newest-first stack walk interleaving spells and abilities; a directed test with spell > ability > spell on the stack checks `spell_or_ability()` offer order.
3. `any_of` branches are flat (constructor asserts), and `accepts_*`, descriptions and heuristics loop without recursion.
4. `EffectValue::SourcePower` evaluation is unchanged; the printed-power and LKI fallbacks live in the `max_mana_value` target-bound check, with tests for live, departed and pending-spell sources.
5. `zones` / `abilities` / `single_target` field docs state what each ranges over.

## Review notes (concept review of the plan, 2026-12-03, pre-implementation)

- Finding 1, whose-placement → adopted (design choice 1, review target 1). Brief-wording collision recorded in `scratch/questions.md`.
- Finding 2, candidate order → adopted (section 3, review target 2).
- Note 3, `Stack` means spells / flags only meaningful on the stack → no structural change; field docs (target 5).
- Note 4, flat `any_of` → adopted (target 3).
- Note 5, `SourcePower` fallbacks local → adopted (section 4, target 4).
- Program-length note → Pass 3 retained the 622-token maximum.

## Deferred findings

- **Retire `TriggerSubject::Matching.controlled_by` and `Scope::{YouControl, OpponentsControl}` onto one "whose" spelling** (File Task). ~235 uses; would start from `Scope`, which also names relations a predicate cannot (`TargetPlayerControls`). Separate outcome from this reshape.
- **Widen `EffectValue::SourcePower` with off-battlefield / printed-power fallbacks** (File Task if a card needs it). Changes every "equal to its power" reader; needs its own named cards.
