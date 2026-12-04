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

### Pass 4 (next): one admission rule per target kind

From the concept review of the built branch (2026-12-03, finding 1, *Fix here*). The clause documents what its fields range over but each of nine readers restates the rules (`!single_target` off the stack, `controlled_by.is_any()` for graveyard cards, `owned_by.is_any()` for abilities), and the copies already differ (`impact.rs:817-823` side check drops `single_target`).

- Add per-kind queries on `TargetSpec` in `managym/state/src/ability.rs`, beside the existing `matches_player`: `permanent_predicates(you, controller, owner)`, `graveyard_predicates(you, owner)` (no controller, CR 109.4), `spell_predicates(you, controller, owner, targets)`, `admits_ability(you, controller, targets)` (no owner, no characteristics). Each yields the branch predicates that admit an object of that kind; callers test the predicate themselves.
- Move every reader onto them: `flow/resolution.rs` legality (permanent, graveyard, spell, ability arms, ~4420-4457) and `permanent_matches_spec`; `flow/triggers.rs` graveyard seats (~1097); `agent/ability_description.rs` locals; `agent/heuristic/impact.rs` (`accepts`, `graveyard_side`, `accepts_stack`, the side check at ~817); `heuristic/knowledge.rs` if it restates a guard.
- Keep candidate order (the walk stays in `target_candidates`), the `is_default` shortcut (inside the consumer or matcher), and the heuristic's own observation-based predicate reading.
- No new type, no token/serialization change, no receipt re-recording. Proof is behavior-neutral: focused target tests, `cargo nextest` state+engine+rules, card roots, and release `bench_steps`/`bench_search` pinned digests.
- Teaches: whether one owner per kind removes the guards without changing any offer.

## Review targets

The next concept review passes when the code shows:

1. Outside `ability.rs`, no reader of `TargetSpec` restates kind rules: `grep` for `single_target`, `controlled_by.is_any()`, `owned_by.is_any()` and `branches()` finds them only inside `TargetSpec`'s own methods (and `target_candidates`'s walk deciding which domains to visit, via those methods).
2. Legality, enumeration, description and heuristic for each kind (player, permanent, graveyard card, spell, ability) each call one `TargetSpec` method; the heuristic side check applies the same `single_target` rule as `accepts`.
3. A directed test shows a `single_target` branch over `{Graveyard}` admits nothing in legality and enumeration.
4. Earlier targets still hold (struct with whose on the clause, one newest-first stack walk with its directed test, flat `any_of`, `SourcePower` unchanged with fallbacks in the bound check), and pinned bench digests are unchanged.

## Review notes (concept review of the built branch, 2026-12-03)

- All five earlier review targets met (target 5 in prose only → Pass 4).
- Finding 1, per-kind admission queries → Pass 4.
- Finding 2, Academy one-step cast gate → deferred (File Task).
- Finding 3, three spellings of whose → already deferred.
- Note 4, intentional heuristic change: graveyard-return polarity (`knowledge.rs`) covers any clause accepting the graveyard, and `impact.rs` values opponent-owned graveyard clauses; `tla.the_rise_of_sozin` reanimation is now valued as beneficial. Say so in the PR body; bench digests do not reach that card.
- Note 5, `SourcePower` two evaluations (`Scaled { SourcePower }` in a bound skips the fallback) → covered by the existing deferred finding.
- Note 6, constructors mirror old variants → fine; new cross-zone clauses are struct literals (`docs/engine.md`).
- Note 7, hot path: `predicate.is_default()` builds and compares a `CardPredicate` per candidate per branch. First suspect if CI Engine Budget timing moves; Pass 4 can make it cheaper in passing.
- Note 8, plan wording about stack abilities corrected in section 2.
- Question 1 (whose on the clause vs in `CardPredicate`) → kept on the clause per review recommendation; still a brief-wording departure surfaced in `scratch/questions.md` for ship-review.

## Deferred findings

- **Retire `TriggerSubject::Matching.controlled_by` and `Scope::{YouControl, OpponentsControl}` onto one "whose" spelling** (File Task). ~235 uses; would start from `Scope`, which also names relations a predicate cannot (`TargetPlayerControls`). Separate outcome from this reshape.
- **Academy one-step cast gate is the old variant list as shape probes** (`managym/src/agent/decision_surface.rs:1415-1419`, File Task). State it as "a single target among players and permanents" via `is_battlefield_only()` / `accepts_players()`; that widens grouping ("target creature you control" binds in one step), so it needs Academy fixture refresh and a Play proof. Separate outcome.
- **Widen `EffectValue::SourcePower` with off-battlefield / printed-power fallbacks** (File Task if a card needs it). Changes every "equal to its power" reader; needs its own named cards.
