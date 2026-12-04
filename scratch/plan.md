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
    /// spells; stack abilities are a separate flag because a characteristics
    /// predicate does not apply to them (they are still objects, CR 109.1).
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

- **Pass 5: one spelling of "whose".** Retire `TriggerSubject::Matching.controlled_by` and `Scope::{YouControl, OpponentsControl}` onto the clause-level `controlled_by` / `owned_by` form `TargetSpec` uses (~235 uses). Keep the relations a predicate cannot name (`Scope::TargetPlayerControls`, `ChosenPlayerControls`, `DamagedBySourceInCombat`). Descriptions and learning tokens follow from the same fields; classify retired trigger/scope tokens in `token_renames.rs`.
- **Pass 6: Academy one-step cast gate.** Restate the gate at `managym/src/agent/decision_surface.rs` (~1415, today the old variant list as shape probes) as "a single target among players and permanents" via `is_battlefield_only()` / `accepts_players()`. This widens one-step binding (for example "target creature you control"); refresh Academy fixtures with `scripts/refresh_academy_fixtures.py` and prove it in Play (cast a widened spell from the board, check the offer binds in one step).
- **Pass 7: one evaluation of source power in target bounds.** Bare `SourcePower` and `Scaled { SourcePower }` in a `TargetRequirement` bound read source power one way (printed power for a pending spell, battlefield power, else LKI). MTG-622 (PR #715, open on 2026-12-03, composes `EffectValue`) touches the same value: sync with it if it lands first, otherwise leave it a single owner to rebase onto. Same pass: the three power-capped cards (Fiendish Panda, Alesha, Sandbender Scavengers) now describe the cap as "Choose 1–1 target … with mana value at most this permanent's power for this clause: Put target … onto the battlefield" where base read "Put target creature card in your graveyard with mana value at most this creature's power onto the battlefield" (QA, 2026-12-03). Restore the single-sentence wording.
- **Pinned pilot:** passes 5–7 fold their token changes into this Task's one declared pilot break; re-record `game.json` once after pass 7 rather than declaring a second break.

## Review targets

All met per the concept review of `f0069218d` (2026-12-03): readers outside `ability.rs` ask the clause's per-kind queries (`matches_player`, `permanent_predicates`, `graveyard_predicates`, `spell_predicates`, `admits_ability`); the heuristic side check inherits `targets_zone`; `single_target_graveyard_branch_admits_nothing` (`target_authority_tests.rs:280`) guards legality and enumeration; earlier targets hold. Two remaining field reads are not admission rules: the formatter's wording walk (`ability_description.rs:1256-1287`) and the Academy gate (deferred). Passes 5–7 follow (moved from deferred findings on 2026-12-03).

## Review notes (concept review of `f0069218d`, 2026-12-03)

- **Settled (Jack Heart, 2026-12-03):** "whose" stays on the clause (`controlled_by` / `owned_by` on `TargetSpec`), not in `CardPredicate`; pass 5 moves triggers and `Scope` onto the same form. Ship-review need not re-ask it.
- **Landing order:** MTG-577, 579, 581, 582, 611 and 622 author targets in the enum spelling and will not compile after syncing with this branch. The rename is mechanical (constructors mirror the old variants); land this early.
- **PR body:** say the heuristic changed on purpose — graveyard-return polarity covers any clause accepting the graveyard, opponent-owned graveyard clauses are valued (`tla.the_rise_of_sozin` reanimation now beneficial). Bench digests do not reach those cards.
- **Hot path:** `predicate.is_default()` builds and compares a `CardPredicate` per candidate per admitted branch (four sites in `resolution.rs`). First suspect if CI Engine Budget timing moves; paired timing awaits PR CI.
- One type answers for an alternative (`targets_*`) and the whole clause (`accepts_*`); only the formatter calls the former outside `ability.rs`, over `branches()`. Fine.
- Hand/exile/library zones are admitted by `targets_zone` but not walked by `target_candidates`; the first card targeting them adds the walk.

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
Pass 7 still needs the single-sentence description for the three reanimation
clauses. The pinned pilot passed with its existing recording.

The five Academy fixtures replayed main's Command tapes with the same labels.
The combined catalog's `target-clauses-composed-values` receipts record 14
semantic cases and 2,810 Commands, plus 174 authored Commands and 1,050 viewer
checks across live, headless and replay. Main's historical receipts are kept.
