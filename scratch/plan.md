# MTG-543 Plan: Close FRA Part 2 (77 Cards)

**Scope:** all 77 remaining Reality Fracture cards in six batches of
`.lf/wave/coverage/research/standard-2026-11/sets/fra.jsonl`
(`04_cast_payment_permissions` 26, `02_resumable_results_choices` 22,
`08_replacements_rules_procedure` 12, `07_characteristics_identity` 11,
`06_preparation` 5, `05_loyalty_tokens_emblems` 1). `MTG-542` owns
`01_existing_composition` and `03_event_history`; do not implement those.

**Base:** `cef3a3206`. The plan (`d19c7d6bb`) was concept-reviewed
(`5f3e3fa38`, `scratch/concept-review.page.html`). Pass 1 closed 11 cards
and supplied Emrakul's ward payment. All five card passes are complete. The
as-built concept review (`420fbad93`, `scratch/concept-review.page.html`)
confirmed F2–F4, F9 and F10 and found five second spellings, fixed in Pass 6.
The re-review (`8345f1f16`) confirmed those fixes. Pass 7 removed the
remaining draw-only wrappers.

**Siblings.** `MTG-491` (CR 616.1 replacement ordering): build replacements on
`ProposedEvent` + `Decision::OrderReplacement` (already on main,
`flow/proposed_event.rs`); no ordering shortcuts. `MTG-541` landed the
printed copy-limit authority in `ac2b7d6bb`. Register `Sphinx's Approach`
with `StaticAbility::AnyNumberInDeck` in Pass 5.

**Placement.** FRA-first printings in `managym/cards/src/fra.rs` (tests
`managym/cards/tests/cards/fra.rs`). Reprints in first-printing modules plus a
`reprints.tsv` row: `mid.rs` slow lands (`Deserted Beach` 38367ee5-154b-44cb-8974-422038d039df,
`Haunted Ridge` b200e822-be36-4e59-bd0e-9d0188a68df8, `Overgrown Farmland`
84a76e0f-49fc-4087-8859-98f4a4deacdf, `Rockfall Vale` eaff0a1e-b65a-422f-8f9f-65fac037047d,
`Shipwreck Marsh` 7579824a-6e46-442b-95ff-03fea4adbba6), `fut.rs` `Tarmogoyf`
(b6876d9e-0908-43ac-8542-09c7aa02b5ba), `dom.rs` `Tetsuko Umezawa, Fugitive`
(16185c50-f7b8-4cea-a129-dfad8e9df781). New `token.forest_tentacle` (3/3 green
Land Creature — Forest Tentacle, `{T}: Add {G}`) and
`emblem.chandra_chill_of_compliance` ("Whenever you cast a spell, draw a card.").

## Design decisions (concept review applied)

The review found the plan correct card by card but cut against the concepts:
about a third of the new variants restated existing ones, and costs were
authored three ways. These decisions replace the original slice designs.
Items marked **[review]** were headless choices; `ship-review` should surface
them with the alternative.

1. **One cost vocabulary (F1).** Every *new* cost part in this Task is a
   `PaymentCost` variant (`managym/state/src/ability.rs`), compiled once to
   `CostComponent` (`managym/src/flow/payment.rs`). Add `AnyOf(Vec<PaymentCost>)`,
   `All(..)` if absent, `Sacrifice(SacrificeCost)` (reuse the existing type),
   `RemoveCounters { from: ObjectSelector, kind, count }`,
   `Exile { what: ObjectSelector }`, `Behold { predicate, count, distinct, exile }`.
   Contexts reach it once: `AdditionalCost::Pay(PaymentCost)` for spells,
   `ActivatedAbilityDefinition.costs: Vec<PaymentCost>` for abilities, ward /
   "unless pays" as today. Castability/activatability ask one
   `can_pay(PaymentCost)`. **[review]** Rule: `costs` holds only parts the
   existing activation flag bag cannot express; new cards reuse flags that
   already say it (`exile_source`, `sacrifice`, …) so there is never a second
   spelling of one part. Alternative passed over: new FRA cards write all
   parts in `costs` (cleaner per card, but two spellings until F15).
   Migrating the flag bag, `PayLifeOrMana`, `ForageOr`, `SacrificeCost.or_mana`
   is deferred (F15).
2. **Behold (F2, CR 701.64).** `PaymentCost::Behold` paid by one
   `CostComponent::Behold` over one `Decision::Behold` (append decision code
   40): offers matching permanents you control (no reveal), matching hand
   cards (reveal only that card to both viewers), decline when optional. Record
   the beheld object as an `ObjectBinding` so "if you beheld" and linked exile
   can read it later (ECL/TDM). Countersculpt is
   `AdditionalCost::Pay(AnyOf[Behold{Jace}, Mana({1})])`; Theorist's Sanctum is
   `EntersTappedUnless(EntryUnless::Pay(Behold{Jace, optional}))`.
3. **Hybrid announcement (F3, CR 601.2b).** Hybrid choice moves out of the
   mana solver to cast announcement, before targets and `effective_spell_cost`
   (`flow/play.rs`), for both two-color and monocolored hybrid, with sequential
   per-pip offers that skip forced ones. The spell entry carries the announced
   nonhybrid cost; `Game::begin_payment` locks it. This also fixes the
   existing bug that `ManaCost::reduced_by` (`state/src/mana.rs:831`) ignores
   hybrid pips (Twinned Vision flashback `{1}{U/R}{U/R}` under a `{U}`
   reducer must owe `{1}{U}` after announcing `{U}{U}`). **[review]** Keep
   `hybrid: Vec<[Color;2]>` unchanged and add
   `monocolored_hybrid: Vec<Color>` (serde default/skip-empty), so existing
   hybrid digests do not move. Alternative passed over: one
   `HybridPip { Pair, Monocolored }` list (one representation, but moves every
   hybrid card's digest). Affordability search may enumerate announcements to
   decide castability; the chosen one must reach cost calculation and payment.
4. **One copy-values function (F4, CR 707.2, 613.2a).** Temporary copy
   (`Hall of Echoes`) is a layer-1 effect record; copiable values are computed
   by one function: printed → form copy → layer-1 records by timestamp. Every
   copy reader (token copies, `EnterAsCopy`, `CopyException` chains,
   `CopiableValues` at `game_object.rs`/`zones.rs`) calls it. Test: Clone
   entering as a copy of Hall-copying-a-legend becomes the legend.
5. **"Number of different X" (F5).** Add `Aggregate::Distinct` to
   `EffectValue::Property { of, property, aggregate }` (power stays signed:
   −2 ≠ +2) and set-valued properties (`Colors`, `Subtypes(SubtypeCategory)`,
   `CardTypes`, `BasicLandTypes`) with a union count. No `DistinctColors`,
   `DistinctPowers`, `DistinctPlaneswalkerTypes`. Fold `DistinctManaValues`
   via a rename entry. Layers: one `LayerCount::Distinct` (covers Domain for
   Fblthp; Tarmogoyf keeps `GraveyardCardTypes` unless trivially folded).
6. **Fold superseded variants (F6).** **[review]** Adopt rename entries in
   `managym/src/cards/token_renames.rs` rather than keeping duplicates:
   `Flashback(ManaCost)` → `Flashback { mana, extra: Vec<PaymentCost> }`
   (12 cards), `CastFromHandWithoutManaCost` → `{ max_mv: Option<EffectValue> }`,
   `EffectValue::Half` → `Scaled { factor, divisor }` (no `FloorDiv`, no
   `LayerValue::ScaledDiv` beside an existing scaler), `AttacksDespiteDefender`
   → `CombatRule`, `DistinctManaValues` → `Property{Distinct}`,
   `EntersTappedUnlessControls` → `EntersTappedUnless(EntryUnless)` (6 cards).
   `tests/model/test_pinned_pilot.py` must pass after the renames; use
   `scripts/pinned_pilot.py record --reason` only if a rename cannot express it.
7. **Choices reuse existing deciders (F7).** Kindred Judgment generalizes
   `Decision::ChooseEntryValue` so its subject is an entering object *or* the
   resolving frame (no `ChooseResolutionValue`, no `EffectFrame.chosen_subtype`
   field beyond what the frame binding needs), and negates with
   `CardPredicate::not` / `Each.except`, not `not_chosen_subtype`.
8. **Outside-the-game is a selection domain (F8, CR 400.11).** **[review]** In
   scope: `SelectCards` gains an outside-game origin and `distinct_names`;
   `Decision::Learn`'s hard-coded Lesson filter (`flow/decision.rs`
   `eligible_lesson`) becomes that domain with a Lesson predicate; the
   opponent's pick generalizes `OpponentSplitsRevealed` beyond the library.
   Removes the plan's two outside-game decision codes. Alternative passed
   over: ship Extrapolate on a fused verb and unify later.
9. **APNAP "each player may" (F9, CR 101.4).** `Effect::EachPlayerMay` +
   one decision: every player answers in APNAP order before anyone acts, then
   effects run per accepting player (simultaneous draws batched). Shape it as
   the general owner; migrating `EachPlayerChoosesToExile`,
   `EachPlayerKeepsCreatures`, `EachPlayerSacrifices` is deferred.
10. **One prohibition (F10).** `StaticAbility::Prohibit { who: Actor, what:
    {Spells, NonmanaAbilities}, while: Condition }` covers Samut's split
    second (`Keyword::SplitSecond` expands into it at registration, like Ward),
    Yuriko's combat lock (opponents only) and Proft's casting condition. One
    gate `Game::nonmana_priority_locked` / `cast_prohibited` checked in
    `play.rs`, `action.rs` and nested `CastDuringResolution`; mana and
    triggered abilities unaffected.
11. **SBA exemption (F11).** Hall of Echoes uses
    `Modification::StateBasedActionDoesntApply(StateBasedAction)` on a player
    record, read through one `Game::sba_exempt(permanent, action)` beside the
    existing static (`flow/sba.rs`); no `LegendRuleDoesntApply`.
12. **Slow lands (F12).** `EntersTappedUnless(EntryUnless)`, `EntryUnless =
    Condition | Pay(PaymentCost)`; slow lands use
    `Condition::ControlsAtLeast { count: 2, predicate: other land }`.
    Simultaneous entrants don't count.
13. **Target-dependent ability reduction (F13).** Warrior's Blades reuses the
    `TargetCostReduction` reduction reading the locked target, shared by
    `effective_spell_cost` and activation pricing; keep filtering targets by
    post-reduction affordability.
14. **Molten Tide (F14, CR 603.7c, 605.1b).** **[review]** A delayed
    triggered mana ability: `CreateDelayedTrigger` with a new
    `DelayedEvent::TappedForMana(predicate)`, `frequency: Each`, end-of-turn
    expiry; `Game::mana_triggers` (`flow/mana.rs`) reads live delayed mana
    triggers beside permanent sources so it resolves immediately, works during
    payment and the planner sees it. Alternative passed over: a player
    `Modification::TriggeredMana` record (works, but names a delayed trigger as
    a continuous effect).

**Kept as planned (review confirmed):** Proliferate as a keyword action with
O(N) incremental offers through `ProposedEvent`; non-spell Aura entry
attachment (CR 303.4f–g) as an entry-batch decision; surveil `this_way`
propagation, `Condition::TargetMatches` LKI fallback, all-zone
`EffectValue::Property`; one `combat_damage_amount` helper that never rewrites
power; seeded random discard from `state.rng`; `SpendPredicate::CastSpell`
restrictions via existing `PooledManaClassData` rows.

## Invariants (every pass)

- Frozen v11 schema: no column insert/reorder, no `policy_input_version` bump,
  append decision codes only (`agent/continuation.rs`, `MAX_DECISION_CODE`
  39 at base). Additive fields `serde(default, skip_serializing_if)`.
- Every new rules variant reaches tokens and observation:
  `managym/cards/tests/cards/observability.rs` guards, `agent/record_vocabulary.rs`
  for runtime tokens, `pytest tests/model/test_effect_vocabulary.py
  tests/model/test_admission.py`.
- Privacy: hand behold reveals only the beheld card; Extrapolate reveals only
  the two chosen sideboard cards. Random discard from `state.rng`. Incremental
  subset decisions are O(N) per step.
- Debug-mode Rust tests (`CARGO_BUILD_JOBS=2 cargo nextest run --profile ci
  --test-threads 2`); rebuild extension after card changes; refresh Academy
  fixtures when definition ids shift.

## Passes

Each pass ends with directed card tests, observability guard, pinned pilot
and `scripts/public_api.py check` for what it touched. `card-perf` stress
states are added in the pass that introduces the primitive.

### Pass 1 — Complete in `8a52922a8`. Eleven cards, the three-permanent ward payment, directed Rust checks, the pinned pilot and public API check passed. Both perf recipes reached their choices at size four.

### Pass 2 — Complete in `adfbef24f`. Twelve casting and mana cards plus Geist from Pass 5. The 86 FRA tests, 97 observability checks, Scryfall conformance, pinned pilot, model admission and public API passed. Five benchmark recipes reached their checkpoints at size four. Timing is deferred to card-perf.

### Pass 3 — Complete in `075db15c7`. Fifteen FRA cards, Proliferate, resumable result choices, outside-game selection, APNAP choices and Aura entry. All 102 FRA tests, 97 observability checks, 8 Scryfall checks and the directed Learn, batch and continuation checks passed. The pinned pilot, model admission, effect vocabulary and public API passed with the rebuilt extension. The three benchmark recipes reached their size-four checkpoints. Timing and Academy fixture refresh remain later work.

### Pass 4 — Complete in `6958bdeb2`. Twelve FRA cards closed. All 111 FRA tests, 97 observability checks, eight Scryfall checks, the Platypus-Bear and distinct-search regressions, token retirements, and native protocol schema checks passed. The rebuilt extension passed 50 Python checks including the pinned pilot, model admission and protocol conformance. The public API snapshot gained the optional noncombat damage history field. The Hall and Karn benchmark recipes reached their size-four resolution checkpoints. Full timing and Academy fixture refresh remain later work.

### Pass 5 — Complete in `29109950d`. Twenty-six cards close all 77 ledger rows in scope. All 138 FRA, one Tarmogoyf, 97 observability and eight printing checks passed. Sphinx's Approach pays in one exile batch after selecting four copies. Fblthp's exact-source shuffle still shuffles the owner’s library after that appearance leaves. The matrix includes signed-power combat, both orders for additive and multiplicative replacements, split-second cascade and Yuriko priority locks, entry suppression, and native privacy and fork checks. The rebuilt extension passed 66 model, API and protocol tests and the public API check. The FRA registry exposes every completed key. The Academy refresh replayed four demos and five decision positions, and all 22 navigation and Learn tests passed. Full timing belongs to card-perf.

### Pass 6 — Complete in `5b1e86bb8`. Draws use one player selector, Ancestral Recall targets either player, Hexhaven Invigorator uses the shared modal choice, resolution and layers aggregate typed property values, replacement tokens retain their catalog join, and Yuriko compares actual combat destinations.

The 247 focused FRA, LEA, Earthen Ally and observability checks passed, including the corrected variant-count guard. The rebuilt extension passed the pinned pilot, effect vocabulary, public API and 27 Academy checks. The catalog comparison found five changed definitions and identical numeric definition IDs across 1,288 entries. The catalog and match identities changed, so `809533655` refreshes the Academy hashes. All four demos and five navigation positions replayed with their recorded offers. See `scratch/questions.md` for the corrected Hexhaven attribution and property-set width.

### Pass 7 — Complete in `907c393db` (Academy identities `33884ea04`). Seven cards name draw recipients directly; 460 debug tests, pinned pilot, effect vocabulary, public API and 26 Academy checks passed. Migrated draws to non-you, non-target selectors score zero in the heuristic, as before (review: drop).

### Pass 8 — Complete in `9d7953fc6` and `6105e4d9a`. Citadel's noncombat damage history now advances only the life revision, restoring Sokka's legal payment at 3 life. Academy already showed the Defender override. Only the five definition IDs differed from the historical observation, and rebinding them reproduced the original digest.

The combined debug `cards` and `rules_tests` run passed 1,860 tests, failed
seven, and skipped two. The 161 focused ODY, CHK and FRA tests all passed.
On the rebuilt CPython 3.13 extension, all seven Academy decision-surface,
Citadel recovery and pinned-pilot tests passed. The public API matched its
snapshot.

### Pass 9 — Complete in `bce6191ec`. Seven HOB, KTK and TLA fixtures announce hybrid colors explicitly and check forced spends in the payment receipts. All seven focused checks passed, and the combined debug gate passed 1,867 tests with two skipped. Full timing belongs to card-perf.

The combined debug gate is green after Pass 9. The Engine Budget run and
remaining CI jobs are pending.

## Card performance gate

Measured `a4541a294` against its synced merge base `ac2b7d6bb` on the same
Apple M4 Max (Darwin arm64, rustc 1.98.1). Built each revision separately in
release without the `benchmark` feature and measured the default curated
workloads. `/usr/bin/time -l` counted retired instructions around each binary.

| Workload | Base instructions | Candidate instructions | Change |
| --- | ---: | ---: | ---: |
| `bench_steps` | 37,060,538,734 | 38,053,415,698 | +2.68% |
| `bench_search` | 632,268,772,481 | 664,514,950,010 | +5.10% |

Both step runs played 119,453 steps across 512 games with no cap hits, digest
`9897414478134187774`. Search matched all legal-action counts and scores over
40 decisions per seed, with zero cap hits in both builds.

| Search seed | Simulations | Digest | Full BLAKE3 score digest |
| ---: | ---: | --- | --- |
| 1 | 6,208 | `16432375288198849020` | `fce1ff1c43860be466c127abf8718892f1f259dfabddd61610690e4f901e0e45` |
| 2 | 7,424 | `12945150739141146268` | `9cb664ca026aa6b3aeaedb9501da07ad3869149193dccdb11d45e1e72039a9d2` |
| 3 | 6,976 | `200128212830785895` | `6711509b8cffc602a4ef32b333b83b659132e89c8d44b75025062289becefc7c` |

The release `bench_states` build used `--features benchmark` and
`--layers actions,step,characteristics`. Each size ran in its own process.
The totals below include fixture construction and receipt hashing.

| FRA shape | Size 4 (M instructions) | Size 8 | Size 16 |
| --- | ---: | ---: | ---: |
| `behold-hand-board` | 79.64 | 80.77 | 82.74 |
| `extrapolate-sideboard` | 103.78 | 104.09 | 104.61 |
| `hall-of-echoes` | 106.76 | 107.99 | 110.02 |
| `karn-batch-entry` | 104.69 | 106.25 | 109.19 |
| `karn-twobrid` | 79.43 | 80.19 | 81.45 |
| `loot-variable-mana` | 76.89 | 76.96 | 77.78 |
| `molten-mountains` | 102.99 | 103.43 | 104.45 |
| `return-auras` | 103.47 | 105.16 | 108.55 |
| `tam-proliferate` | 103.59 | 104.07 | 105.52 |
| `thalia-omnipresence` | 76.21 | 76.71 | 77.66 |
| `uldaros-graveyard` | 101.72 | 101.81 | 102.93 |
| `warrior-equip-counters` | 101.42 | 101.98 | 105.83 |

Loot recorded 5 payment calls and 3 expanded states at each size. All other
measured rows had zero search calls and states. Karn's batch resolution
examined 4, 8 and 16 trigger sources. Choice-only instruction readings in
millions were 99.47/100.00/101.42 for Tam, 98.91/98.69/99.26 for Uldaros and
97.98/98.73/100.14 for Warrior's Blades. The Warrior's Blades `actions` and
`step:activate` follow-up read 77.47/79.49/78.80 million. These checks did
not confirm superlinear growth at the measured sizes. Hall stalled before
resolution with the mixed TLA board at size 16. The revised fixture reaches
the final copy resolution at all three sizes with Loot as the legendary
target and vanilla creatures as the other targets.

The stress receipts hash to SHA-256
`49ef804cc24772349126a6997eb36ab5454a15dbe6b87bfa1e4531fbfea4a74d`
over lines of `shape size digest` sorted by shape and then numeric size.

## Engine measurement and optimization slices

The card-performance readings above remain the baseline. A second comparison
of `ac2b7d6bb` and `5d4820fc7` used the same M4 Max, locked release builds,
default arguments and no benchmark feature. Each binary ran once under
`/usr/bin/time -l` and once separately under `sample` at 1 ms through exit.
The one-minute load average was 81.7 before timing. Wall time is recorded
for context. Retired instructions reproduce the regression.

| Workload | Base wall | Branch wall | Base instructions | Branch instructions | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Steps | 3.17 s | 3.19 s | 37,079,924,363 | 38,065,686,708 | +2.66% |
| Search | 37.62 s | 44.08 s | 632,172,153,154 | 664,649,415,829 | +5.14% |

All four runs of each binary matched the behavior receipts above, including
the full search score digests, action counts and cap hits. A separate
`bench_states` run covered all 12 named FRA shapes together at 4, 8 and 16
with `--features benchmark` and `--layers actions,step,characteristics`.
It returned 195 rows and BLAKE3
`4144b288b22c011ab6097a86a542560b180a990f09b9df47a2649429b818aae9`.
Only Loot entered payment search, with at most 5 calls and 3 expanded
states. The size-by-size instruction readings above still apply.

The search profiles contained 34,092 base and 39,695 branch main-thread
samples. Steps had 2,158 and 2,228 respectively. The following counts are
inclusive stack samples. They locate work and cannot attribute an exact
number of retired instructions to a function.

1. **Copy lookup complete in `9c78a4493`.** The 426 search and 18 step samples in `copiable_object` led to one lookup for the face and timestamp and a fast path when no copy record exists. Steps are inside the 2% band. Search remains 3.41% above the profile base.
2. **Priority lock hoisted in `e6d737846`; lock flag in `67f478606`.** Hoisting cut 0.04% (steps) and 0.07–0.08% (search). The reprofile below showed the remaining `nonmana_priority_locked` scan still at 201 samples, so the layer board now records whether any functioning static is a nonmana lock and skips the scan otherwise: steps 37,566,024,181 → 37,479,580,756 (−0.23%), search 653,288,423,992 → 650,650,567,317 (−0.40%), identical step digest and all four search records (action counts, simulations, score digests). 19 Samut, Yuriko, Proft, split-second, cascade, Stingcaster, Uldaros and Drannith debug tests pass. Search is now +2.92% and steps +1.08% over `ac2b7d6bb`.
   **Reprofile of `e6d737846` vs `ac2b7d6bb`** (`/tmp/mtg543-profile.BLTRVr/e6d7-*.profile`, `subtree.py`): 35,153 vs 34,092 search samples (+1,061). Priority enumeration +459 (`compute_player_actions` 9,976 vs `priority_action_space` 9,517): cost check `payable_spell_cost` 2,074 vs `can_pay_cast_with_targets` 1,663 (+411, containing `price_spell_cost` 215, `unpriced_spell_cost` 189, `spell_cost_branches` 76, `spell_extra_costs` 69), lock scan +201 (now removed), `castable_mana_value` +196, allocator −400. Layer evaluation +458 (`evaluate_board` 6,175 vs 5,717): `push_instructions` +341, of which static `condition`/`condition_holds` +140, zone-entry counting +146, `CharacteristicView::matches` +84 with new predicate closures (`matches::{closure#12}` 98, `matches_choice` 63) and 76 `memmove` samples absent from the base.
3. **Cost alternatives compiled once in `1c6c562ef`.** `payable_spell_cost` computes the branches once and passes the selected one through affordability and `unpriced_spell_cost_with`. Against parent `7a9bbe462` (which now includes main `b68b2d886`; the merge alone moved steps 37,479,580,756 → 37,587,525,966): steps 37,587,525,966 → 37,523,246,991 (−0.17%), search 652,555,045,199 → 650,789,658,852 (−0.27%), identical step digest and all four search records. Countersculpt, Karn, Twinned Vision, Behold and 13 additional/flashback/behold debug tests pass; all 30 Behold and Karn twobrid `bench_states` rows (work counts and witness digests) match. Versus `ac2b7d6bb` (not the new merge base): steps +1.20%, search +2.94%. Next pass should rebuild the base at merge base `b68b2d886` before judging the 2% band.
4. **Mana value without a copiable object, `bf86f28d2`.** The `memmove` and `copiable_object` samples under `push_instructions` came from `object_mana_value` building a `Cow<Object>` per graveyard/predicate check; the matcher closures were inlining renames of the base's `has_subtype`. It now reads the copy record's printed cost in place (debug-asserted against the copiable object). Versus parent `f9e559fda`: steps 37,523,246,991 → 37,391,196,190 (−0.35%), search 650,789,658,852 → 648,859,197,237 (−0.30%), identical step digest and all search records; 153 copy/Karn/layer/predicate/mana-value debug tests pass; all 196 FRA `bench_states` rows match. **Rebuilt base at merge base `b68b2d886`: steps 36,956,112,907, search 632,973,694,026.** Candidate is steps +1.18% (inside the band), search +2.51% (outside). Binaries and readings in `/tmp/mtg543-slice4`.
5. **Three scans cut against `b68b2d886`, `98c0910bb`, `fa5e041ce`, `85e48ed1b`.** Reprofile (`/tmp/mtg543-slice5/*.profile`, `selftime.py`, `callers.py`): pricing itself was no costlier than the base; the excess was diffuse. Cuts: off-battlefield predicate matching reads mana value only when the predicate compares it (`CardPredicate::reads_mana_value`); the layer board records `has_spell_cost_increase` (skips Thalia's scan of every static in `price_spell_cost`) and `has_spell_keyword_grant` (skips `spell_keywords`' static scan, which the split-second check ran each priority with a spell on the stack); `keywords_gained` no longer allocates. Steps 37,391,196,190 → 37,190,621,258, search 648,859,197,237 → 645,461,645,783. **Versus rebuilt base: steps +0.63%, search +1.97% — both inside the 2% band.** Identical step digest and all search records; all 196 FRA `bench_states` rows match slice 4; 297 debug card tests (Thalia, split second, Samut, keyword, mana value, graveyard, cost, spent mana) pass. Remaining excess is diffuse (`ManaCost` drop glue from the new `monocolored_hybrid` Arc, inlining shifts in `evaluate_board`); left to `engine-performance`.

After each slice, rerun both uninstrumented binaries against these readings.
Keep a slice only if it reduces retired instructions with matching behavior
and stress witnesses. Preserve observation capacities, native trivial-choice
skipping, cache invalidation and debug recomputation. Stop when both
workloads return within the card gate's 2% band, or reprofile if the remaining
slices fail to explain the excess. The base already spent 21.97% of search
samples in trigger source indexing and 11.19% in payment-model construction.
Those broader costs belong to `engine-performance`.

### Hall copy lookup measurements

The uninstrumented, locked release builds at synced parent `5723e7436` and
`9c78a4493` ran the default workloads on the same M4 Max.

| Workload | Parent instructions | After copy lookup | Change | Above profile base |
| --- | ---: | ---: | ---: | ---: |
| Steps | 38,053,900,499 | 37,578,226,358 | −1.25% | +1.34% |
| Search | 664,660,968,351 | 653,728,813,634 | −1.64% | +3.41% |

Both builds matched the recorded step digest, every search action count,
simulation count and full score digest, with zero cap hits. The nine Hall
work rows and the final digest at each size matched the pre-slice benchmark
binary. At sizes 4, 8 and 16 the candidate used 107.30M, 108.10M and
110.02M instructions versus 107.20M, 108.17M and 110.15M. The first
size-four launch after linking used 132.28M. Repeating that case gave
107.30M with identical output. These process totals include startup.

All 29 selected Hall, CR 613, phasing and payment debug checks passed.
Both `bench_states` debug self-tests failed identically on the candidate
and on a separate build of synced main (`c20901af4`). Lathril yielded no
intermediate tap choices at size 10, and Convoke offered one direct tap at
size 4. Their expectations were nine checkpoints and four offers. These
pre-existing benchmark fixtures are an `engine-performance` follow-up.

Open questions carried to ship-review (no code change unless answered):
Yuriko's "alone" vs. planeswalker attackers (CR 506.5); whether
`managym.Keywords.split_second` stays published.

## Ship-review additions (2026-12-01)

Verbatim decisions recorded in `scratch/ship-review-decisions.md`:
- **Fix here:** `f1` (PR #670 pre-delivery gaps), `f2` (F15 cost migration), `f3` (remaining duplicate rules vocabularies), `f4` (`Keyword::FACT_KEYWORDS` + `bench_states` self-test drift).
- **Drop:** `f5` (Forge/XMage prior-art check & cosmetic `ChooseEntryValue` rename).
- **Unanswered (`q1`, `q2`):** keep current defaults for Yuriko's `AloneAtDefender` vs. planeswalker attackers and published `managym.Keywords.split_second` unless steered otherwise.

### Pass 10 — Complete in `7a26c4024`. The Aura panic was the test fixture entering Pacifism through the immediate batch (CR 303.4f needs a caller); it now places it quietly. LLM labels for codes 42–44 and the noncombat-damage field, 27 Scryfall rows (Tarmogoyf's `1+*` reads as a CDA), `Keyword::FACT_KEYWORDS` with a const split check, and input width 25 landed. Both `bench_states` self-tests pass unchanged after the main merge. Checks: lib keyword/state-edit filters, conformance, `bench_states` examples, 126 text/input-scale Python tests.

### Pass 11 — Complete: restrictions (11a), object/chosen/tap/loyalty activation costs in `costs: Vec<PaymentCost>` (11b–11c2, `e1de8a82a`), mandatory spell costs as `AdditionalCost::Pay(PaymentCost)` with `AnyOf` announced at CR 601.2b (11d, `3182fbcd4`). `mana_cost`/`waterbend` stay outside `costs` (questions.md). Pinned pilot passes without record. **Carried into Pass 12's refresh:** re-record `semantic_conformance_tests` `frozen_sacrifice_162`/`163` (`cargo run --manifest-path managym/Cargo.toml --bin semantic_conformance -- record --root <staged copy of conformance/semantic-kernel-w17-v6>`) and refresh Academy fixtures.

### Pass 12 — Unify remaining duplicate rules vocabularies (`f3`) & fixture/conformance sync

- **12a done (`b853e9083`, `a37263f27`):** `LayerValue`/`LayerCount` deleted; statics read `EffectValue` (`Objects`/`Property` over `Each`/`ZoneMatching`, new `ObjectSelector::Affected`, `ObjectProperty::CardTypes`, `EffectValue::Sum`/`Min`). Three readers remain over one type (layers `Eval::value`, statics off-battlefield CDA, resolution) — see questions.md. Every `LayerValue`/`LayerCount` token retires (renaming into existing `EffectValue` rows is ambiguous for the pinned pilot; newtype closings `/X::V` need entries too). Pinned pilot passes without a record, public API, `test_text_observation` (fixed the 11d Deadly Precision fixture) pass. Debug: 1563 card/rules/conformance/observability/lib tests pass. Also fixed `fdn::fiendish_panda_and_driver…` broken by 11d. MTG-542 `TurnHistory` and MTG-578 `DistinctKeywords` are not on main yet; carry them at the next sync.
- **12b done (`4a40b83a8`):** nine resolution-cast verbs fold onto `Effect::MayCast(CastWindow)` (`free` is a field: Chandra, Bilbo, Boiling Rock Rioter pay); runtime record `CastOffer` replaces `ResolutionCastOffer`; retired tokens in `token_renames.rs`. Debug: 1045 card tests (a_c, fra, h_l, hob, n_r, tla, observability, catalog) and 138 engine lib resolution/decklist/sampling tests pass; pinned pilot + `test_text_observation` (113) and `public_api.py check` pass on the rebuilt extension.
- **Steer (MTG-589, PR #703), when it lands on main:** converge `Effect::BecomeCopy { what, of, exceptions, retain_ability, duration }` (bring layer-1 `Modification::Copy` under it, take its `CopyException`s); rebase onto `Effect::CopySpell` (`CopyTriggeringSpellForEach` retired); convert Tapestry Warden's `UseToughnessIfGreater` to `CombatRule`, `AdditionalCost::RevealOr` to `Pay(AnyOf[Reveal, Mana])`, `LayerCount::ChosenPlayerControls` to `EffectValue` (with token_renames); drop `WasDealtNoncombatDamageThisTurn` and its column for MTG-542's `Condition::DealtNoncombatDamage`; keep MTG-589's crew contributor selection and `StationAmount` inside `PaymentCost::TapPower`.
- **12c-i done (`1be2e0bd4`, `d7d0f7c0f`):** `SearchDistinctNames`/`DistinctSearchEnd`/`Decision::SearchDistinctNames` deleted; `Effect::search_distinct_names` (= `SelectCards{distinct_names}`) plus `OpponentChoosesRevealed { from, count, effects }` (child scope: `Selected` = opponent's picks, `Unselected` = rest). Three Dreams, FRA basic-land search, Elemental Teachings, Extrapolate converted; tokens and execution fields retired (`hand choices remaining` → `revealed choices remaining`). Debug: 154 focused card/observability/catalog/engine tests pass. Pinned pilot, `test_text_observation` and `public_api.py check` need a rebuilt extension: run them in 12d with the fixture refresh. Details in questions.md.
- **12c-ii done (`3f71c0c6a`):** `EachPlayerChooses` walk over `SelectCards` (`SelectionWalk`) replaces the three `EachPlayer*` effects; `KeepPermanents`/`ChooseToExile`/`KeepLimit` deleted; `Sacrifice { who }`. Debug: 191 card/observability/catalog/rules + 185 engine lib tests pass. The CR 608.2h lock is deferred per the 2026-12-02 steer (questions.md).
- **12d done (`516e49815`..`88e11211d`):** extension rebuilt; token retirements for 12c-i's field `end` and four distinct-search texts (`revealed lands` → `revealed cards`); steer F1 made behold single-pick (`PaymentCost::Behold(CardPredicate)`); heavy match fixture shape 120/16/574; semantic-kernel w17-v6 re-recorded as `evidence-fra-choices.json` (all 14 cases moved with the content digest); Academy fixtures refreshed. Pinned pilot, checkpoint binding, text observation (123), `public_api.py check`, Academy navigation/learn (22), `search_state_contract`, `semantic_conformance_tests` (20), engine lib (639), fra/observability/catalog cards pass in debug.
- **Fresh concept review (`0f687bdf8`, `scratch/concept-review.page.html`, reviewed `450b455dd`)** found six in-scope defects; they make Pass 13. It also settled `q1`: the FRA release notes (Jiang Yanggu) allow a creature to attack a player alone while another attacks that player's planeswalker, so Yuriko's destination comparison stands. `q2` (`Keywords.split_second` on the Python API) keeps the current snapshot.

### Pass 13 — Complete in `fc5e3211e`, `b5e8f606c`, `ffd3b44b4` (synced `a0e706171`, MTG-542 merged). Signed-power walk budget, text/Academy stage admission, code 45 for each-player walks, precision demo `Pay {4}`, one `Game::pending_public_objects` rule. The review's rebuilt extension passed pinned pilot, v11 layout, text observations, Academy fixtures/protocol parity, public API and Chromium's Precision scenario.

### Pass 14 — done (`029293ac9`, sync `d4809f34c`)

Sync kept main's code 40 / columns 23–25, moved `BEHOLD` to 46 and `PROLIFERATED` to column 26, took hash version 41 and recorded `fra-rules-examples` receipts. `029293ac9`: hand activations may discard their own card (`nonmana_parts_payable` `reserved`); beheld hand cards stay public while their spell is on the stack (`beheld_hand_objects` in `pending_public_objects`; `exposed_opponent_hand` no longer needs a suspended decision); `revealed_objects`/`revealed_outside_game` derive from `publicly_revealed`, which now also covers public `ChoosePile`/`PartitionPiles` (`looked`); Destined Confrontation forks via `command` at both chooser stops; superseded unreferenced `fra-complete`/`fra-choices` receipts deleted; citations fixed. Debug checks pass: witness, countersculpt (2), Destined Confrontation (2), Extrapolate/Solitary Cell/discard (14), Curator, both Teachings, engine lib reveal/pile/sampling (27), rules discard (4). Not run here (needs a release extension build): pinned pilot, Python text/Academy projections — CI. Optional `walk_selection` forced-branch move skipped.

Decision pass 3 (2026-12-02): Pass 14 delivered all five review findings; no implementation remains. Release-extension checks (pinned pilot, Python text/Academy projections, Playwright precision, full debug suite, Engine Budget) are deferred to CI.

Then advance through `card-review`, `card-perf`, `compress`, `pr-publish`, `ship-review`. Unchanged from the 2026-12-02 steer: leave `Game::cost_components`/`pays_at_named_step`; CR 608.2h stays deferred.

### Pass 14 performance gate (2026-12-02)

**Route `optimize`.** Both curated workloads exceeded the 2% retired-instruction threshold with matching behavior. Scope `engine-measure` to the branch's added work in default `bench_steps` and `bench_search`. The 12 FRA stress shapes showed no consistent superlinear growth at the measured sizes. Pre-existing global hotspots belong to `engine-performance`.

Measured candidate `d2af7dfac` against `c3205c05c`, its merge base with `origin/main`, on the same Apple M4 Max with rustc 1.98.1. Both locked release builds used default features and arguments. Each binary ran separately under `/usr/bin/time -l`. The four measured binaries and raw receipts are in `/private/tmp/mtg543-gate.1IME4A/` on this host.

| Curated workload | Base instructions | Candidate instructions | Change |
| --- | ---: | ---: | ---: |
| `bench_steps` | 35,780,941,218 | 36,889,411,360 | +3.10% |
| `bench_search` | 615,831,165,364 | 638,190,343,325 | +3.63% |

Both step runs completed 117,146 steps in 512 uncapped games with digest `14376018159429316568`. Both search runs matched the legal-action counts at each of 40 decisions per seed, with zero cap hits and the following identical score receipts.

| Seed | Simulations | Digest | Full BLAKE3 score digest |
| ---: | ---: | --- | --- |
| 1 | 8,640 | `10922039126271956452` | `e4955bc8b7e09297bcc86f3a6f9f391cfd81fe7333f1e1d431b4110d4c88fe8a` |
| 2 | 7,360 | `8584956419611041454` | `ae1e20eb60e423777d2105a57cc675bf4449fb3c791e428a69d4a62b38c8e087` |
| 3 | 6,784 | `2451713630975542384` | `70c447c18e3c0622f63a2b85a784b155b01e49eab6472a7e98e6d3478300cc64` |

Candidate `bench_states` used `--features benchmark --layers actions,step,characteristics`. Each cell is millions of retired instructions in one process, including startup, fixture construction and digesting.

| FRA shape | Size 4 | Size 8 | Size 16 |
| --- | ---: | ---: | ---: |
| `behold-hand-board` | 82.82 | 83.31 | 85.10 |
| `extrapolate-sideboard` | 112.22 | 111.83 | 112.83 |
| `hall-of-echoes` | 115.90 | 116.17 | 118.57 |
| `karn-batch-entry` | 112.90 | 114.24 | 117.34 |
| `karn-twobrid` | 82.08 | 82.43 | 83.23 |
| `loot-variable-mana` | 78.57 | 79.12 | 79.71 |
| `molten-mountains` | 109.89 | 110.72 | 111.70 |
| `return-auras` | 111.35 | 113.09 | 116.62 |
| `tam-proliferate` | 110.78 | 111.64 | 113.52 |
| `thalia-omnipresence` | 78.86 | 79.30 | 80.43 |
| `uldaros-graveyard` | 109.50 | 109.35 | 110.22 |
| `warrior-equip-counters` | 108.62 | 109.42 | 110.87 |

Across 195 checkpoint/layer rows, only Loot entered payment search, with maxima of five calls and three expanded states at every size. Karn's batch resolution examined 4, 8 and 16 trigger sources. The first size-four Behold process retired 113.87M instructions. The table uses its single repeat, which matched every work counter and the digest. Hall with only `step:resolve` selected measured 106.97M, 107.30M and 108.19M. The 36 full-shape receipts have SHA-256 `8c6223efc9eba11e5e37529f0a70bcbe4b1892e98f86b8e60285acd131060284` over newline-terminated `shape size digest` rows ordered by shape and numeric size.

### Pass 14 engine profile

The gate's uninstrumented release binaries still represent the current code.
Wall times from the original `/usr/bin/time -l` runs were 4.55 s (base) and
4.16 s (candidate) for steps, and 120.37 s and 213.80 s for search. The host
was contended. Use the gate's +3.10% and +3.63% retired-instruction deltas
to judge changes. Wall time does not establish a speed difference here.

A single `cargo run --locked --release --features benchmark --example
bench_states --manifest-path managym/Cargo.toml` invocation covered the
12 FRA shapes above with `--sizes 4,8,16 --layers actions,step,characteristics`.
All 195 rows matched the gate, including the action counts, work counters and
witness digests. The combined run returned BLAKE3
`bb37d1501b2488e37ee7041b26f970bfb56d9d003cc5466bdf6ee6e7f0c4f141`.

The four binaries ran separately under macOS `sample` at 1 ms. The steps
profiles contain 6,067 base and 3,823 candidate main-thread samples. Search
has 214,979 base and 190,798 candidate samples. The base search capture
reached its 480 s limit during seed 3. The other captures ran through exit.
All four workloads completed. Both profiled binaries for each workload
matched the timing runs' step digest or all three search score digests,
action counts, simulation counts and cap hits recorded above.
Inclusive sample shares locate work. Unequal host load and coverage prevent
converting their differences into predicted instruction savings. Raw profiles
and behavior receipts are in `/private/tmp/mtg543-samples-0nl_dif6/`.

**Battlefield counts complete in `a91b46b2e`.** Against parent `01a89d5f3`, retired instructions fell from 638,762,993,109 to 636,031,629,976 in curated search (−0.43%), from 10,948,730,058 to 10,810,994,341 in layered search (−1.26%) and from 36,936,017,394 to 36,832,377,191 in steps (−0.28%). All action counts, simulation counts, caps and digests matched. The `counted-buffs` fixture retired 0.62%, 1.31% and 2.53% fewer instructions at sizes 4, 8 and 16 with identical work counters and witnesses. All 195 FRA rows matched the gate and 11 focused debug tests passed. Steps and search are still 2.94% and 3.28% above the recorded gate base. Raw receipts are in `/private/tmp/mtg543-layer-count.9yGAWRim/`.

**Off-battlefield graveyard counts complete in `75b339f25`.** Dragonfly Swarm reads the graveyard directly. In the low-contention pair against `a91b46b2e`, default `bench_steps` retired 36,795,003,684 → 36,740,583,296 instructions (−0.15%, still +2.68% over the gate base). The 512 games took 117,146 steps with the same digest and zero caps. Search retired 636,977,545,746 → 636,465,597,634 instructions (−0.08%, +3.35% over the gate base) under uneven load. All 120 search decisions, score digests, simulation counts, nine `herbalist` observation rows and 195 FRA rows matched. Eight focused debug checks passed. Raw receipts are in `/private/tmp/mtg543-swarm.Yzm011SZ/`.

**Visibility reuse complete in `cc499a3a1`.** Both player rows and the card projection share one viewer’s visibility, and each sampler pin calculation reads public objects once. Against `75b339f25`, default steps retired 36,762,894,494 → 36,435,056,980 instructions (−0.89%, now +1.83% over the gate base). Search in the final pair retired 635,936,463,762 → 636,436,593,238 (+0.08%, still +3.35% over base); all three candidate search runs faced higher contention than their parents. Step and search behavior matched throughout, including all 120 search decisions. Fifteen Behold and Extrapolate projections and captures were byte-identical, 195 FRA benchmark rows matched, and 14 focused debug tests passed. Keep the step improvement. Raw receipts are in `/private/tmp/mtg543-visibility.lUgMOmGe/`.

**Activation selectors complete in `db4a42d21`.** Borrowing the selector and checking the payment kind first reduced curated search from 636,330,511,439 to 633,830,650,459 retired instructions (−0.39%, now +2.92% over the gate base). Steps fell from 36,489,799,926 to 36,346,418,482 (−0.39%, +1.58% over base). All 120 search decisions, score digests and the 117,146-step digest matched with zero caps. Loot retained five payment calls and three expanded states at each of sizes 4, 8 and 16. All 195 FRA rows and the aggregate digest matched. Eleven focused debug tests passed, including source and grantor payments, cycling, Loot and the benchmark self-tests. Raw receipts are in `/private/tmp/mtg543-selector.8uyykSiJ/`.

The four profiled slices brought steps within the 2% gate. Search remained above it and prompted the second profile below.
Trigger matching/indexing occupied 23.55% of base search samples and 22.86%
of candidate samples. Payment-model construction occupied 9.08% and 9.07%.
Broader work on those existing costs belongs to `engine-performance`.

### Engine performance review, decision pass 1 (2026-12-02)

**Iterate on default search.** The four changes reduced steps by 1.47% and
search by 0.68% against the initial FRA candidate. The optimized release
still retires 2.92% more search instructions than the gate base.

| Default workload | Gate base `c3205c05c` | Initial FRA `d2af7dfac` | Optimized FRA `db4a42d21` | Optimized vs. base |
| --- | ---: | ---: | ---: | ---: |
| `bench_steps` | 35,780,941,218 | 36,889,411,360 | 36,346,418,482 | +1.58% |
| `bench_search` | 615,831,165,364 | 638,190,343,325 | 633,830,650,459 | +2.92% |

These are the same-machine, uninstrumented release receipts above.
`204683b65` changes only scratch files after the optimized build. All 512
games still take 117,146 steps, digest `14376018159429316568`. All 120
search decisions match the base on action counts, simulations and full
score digests, with zero cap hits. All 195 FRA stress rows match across
sizes 4, 8 and 16, including work counters and witnesses. Those sizes show
no consistent superlinear growth. The 15 Behold and Extrapolate projections
and captures match byte for byte, and all 11 final activation and benchmark
debug checks passed. Visibility reuse improved steps but showed no search
gain. The Loot microbenchmark showed no consistent instruction saving.

Both default search binaries ran again, separately, under macOS `sample`
at 2 ms through exit. The fresh runs reproduced all three seeds' receipts.
The base yielded 31,983 main-thread samples and the optimized build 23,463.
The following shares locate work under contention. Savings require a
separate retired-instruction measurement. Profiles and search receipts
are in `/private/tmp/mtg543-review.xengJ7P0/`.

1. **Mana classification complete in `1cb270da3`.** Against `db4a42d21`, search retired 633,675,261,016 → 631,312,543,269 instructions (−0.37%, +2.51% over the gate base) and steps retired 36,345,145,272 → 36,307,726,574 (−0.10%, +1.47% over base). The 117,146 steps, 120 search decisions, score digests, simulation counts and zero caps matched the base. All 195 FRA stress rows and the combined digest matched. Loot used five payment calls and three expanded states at each size. Its whole-process instructions rose by 0.55%, 0.01% and 0.16% at sizes 4, 8 and 16. All 13 focused debug tests passed, including loyalty on the stack, dynamic outputs, simple taps, sacrifice and counter costs, and the benchmark self-tests. Raw receipts are in `/private/tmp/mtg543-mana.XmM8tdGk/`.
2. **Zone predicate reads complete in `900b85496`.** The profile attributed 42 of 118 predicate-read samples in `Eval::zone_cards` to mana-value checks. Each scan now determines its mana-value, power and arrival-history needs up front. Each object supplies its own values in the current layer. Against parent `1cb270da3`, search retired 631,107,218,567 → 628,664,482,337 instructions (−0.39%) and steps retired 36,320,737,060 → 36,201,518,483 (−0.33%). The 117,146 steps, all 120 search decisions, scores, simulation counts and zero caps matched the parent and gate base. Fiend Artisan retained its work counters and witnesses at sizes 4, 8 and 16, with whole-process instructions down 0.01%, 0.45% and 0.50%. All 195 FRA rows and the combined digest matched. Ten focused debug tests passed, including a nested predicate that admits Dragonfly Swarm only after its graveyard power reaches two. Receipts are in `/private/tmp/mtg543-zone.2RTsHgBi/`.

Both profiled changes are built. Against the recorded `c3205c05c` base, steps are +1.18% and search is +2.08% (previously +2.51%). Rerunning the same base binary immediately after the candidate gave +1.14% for steps and +2.14% for search. Review the remaining search gap against the 2% budget. The broader trigger-index and payment-model costs remain with `engine-performance`.

### Engine performance review, decision pass 2 (2026-12-02)

**Iterate on default search.** The two planned changes reduced retired instructions by 0.82% in search and 0.40% in steps since `db4a42d21`. The paired comparison below uses the original gate base on the same M4 Max and the uninstrumented package release build with default features. Only scratch files changed between the measured candidate and review.

| Default workload | Paired gate base `c3205c05c` | Candidate `900b85496` | Change |
| --- | ---: | ---: | ---: |
| `bench_steps` | 35,793,845,987 | 36,201,518,483 | +1.14% |
| `bench_search` | 615,471,191,218 | 628,664,482,337 | +2.14% |

Search also exceeded the 2% card gate against the original base reading (+2.08%). The paired search processes had 17,737 and 40,387 involuntary context switches. All 512 games, the 117,146-step digest, all 120 search decisions’ offer counts, per-seed simulation counts and full score digests matched, with zero caps. The timing and behavior receipts are in `/private/tmp/mtg543-zone.2RTsHgBi/paired-base/`.

The 13 mana-classification and 10 zone-predicate debug checks passed in their respective builds. All 195 FRA stress rows and the aggregate digest matched the original gate at sizes 4, 8 and 16. Fiend Artisan's activation built 5, 9 and 17 boards and planned 8, 14 and 26 times. Loot held at five payment calls and three expanded states. Neither shape showed superlinear work. The whole-process Loot counts established no instruction saving for that fixture.

Eleven focused debug checks passed together on the reviewed head, including both Hall copy tests, loyalty mana on the stack, graveyard CDA predicates, direct-payment parity and the three benchmark self-tests.

The stack profile found 47 of 23,463 main-thread samples in `copiable_printed` below `live_predicate_view`. A CPU profile of `900b85496` found 14 of 20,968 program counters in `copiable_printed`, eight with a return address in that caller. All three seeds reproduced their receipts. CPU samples and the debug log are in `/private/tmp/mtg543-review2.VErsmKhg/`.

### Copiable supertype lookup complete in `411e6272c`

Battlefield predicates now consult the copiable face only when they ask for a supertype other than legendary. Legendary still reads the layer result. A departed object's predicate reads the stored battlefield facts. Nine focused debug checks passed, including a temporary Mountain copy tested live and after departure, Hall's copy expiry and fork, the direct-payment oracle, and the three benchmark self-tests.

| Default workload | Paired gate base `c3205c05c` | Parent `900b85496` | Candidate `411e6272c` | vs. parent | vs. gate base |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bench_steps` | 35,744,516,643 | 36,232,516,115 | 36,099,963,031 | −0.37% | +0.99% |
| `bench_search` | 615,679,749,336 | 628,202,305,306 | 625,539,802,838 | −0.42% | +1.60% |

Both uninstrumented release workloads are inside the 2% retired-instruction budget. All three builds played 117,146 steps across 512 games with digest `14376018159429316568`. All 120 search decisions matched on offer counts, per-seed simulations and score digests, with zero cap hits. Host contention differed across runs. The conditional priority-lock optimization is unnecessary for this gate. The trigger index and payment model remain with `engine-performance`.

All 195 FRA checkpoint rows and the combined digest matched the gate at sizes 4, 8 and 16. Hall of Echoes matched every work counter and witness at each size. Its whole-process retired instructions changed by −22.35%, +0.53% and +0.26%, respectively. These startup-inclusive results show no consistent improvement for Hall. Raw receipts are in `/private/tmp/mtg543-supertypes.eZCHGFpp/`.

### Engine performance review, decision pass 3 (2026-12-02)

**Advance to `compress`.** Pass 2 identified an unconditional copiable-face lookup in `live_predicate_view`. Deferring it in `411e6272c` saved 0.37% of step instructions and 0.42% of search instructions against its parent. On the same M4 Max, the paired search gap against the original gate base `c3205c05c` fell from +2.14% last pass to +1.60% this pass. Steps finished at +0.99%. Only scratch files changed after the measured build.

A fresh CPU profile of default search found zero samples in `copiable_printed` returning to `live_predicate_view` out of 21,596 samples, down from eight out of 20,968 on the parent. All three profiled seeds reproduced the base receipts. The fallback priority-lock change was conditional on search still exceeding 2%. Its layer-board lookup accounted for 16 sampled program counters on the candidate and 17 on the parent. The profile is in `/private/tmp/mtg543-review3.lucAeSPS/`. The instruction deltas above come from separate uninstrumented release runs.

The base and candidate matched on the 117,146-step digest, offer counts at all 120 search decisions, simulation counts, full score digests and zero cap hits. All 195 rows across the 12 FRA shapes matched at sizes 4, 8 and 16, with no observed superlinear growth. Hall showed no consistent instruction saving. Nine affected debug checks passed, including the basic and negated-basic predicates on a temporary copy and its recorded departure. Trigger indexing and payment-model construction remain shared `engine-performance` follow-ups.

## Deferred findings

- `f5` (Forge/XMage prior-art check & cosmetic `ChooseEntryValue` rename): dropped at `ship-review`.
- General CR 608.2h lock on dynamic quantities and costs: separate outcome (2026-12-02 steer). Needs a frame-level lock of announced values before payment.
- Heuristic for each-player keep choices (code 26/45 scores kept sets as losses): heuristic-only weakness, accepted; would need a keep-vs-lose flag on the walk read by `heuristic`.

## Compress (2026-11-30)

`lf compress:` commits fold the five board presence flags into `StaticKinds`,
share resolution-payment legality (`payment_object_choices`,
`can_pay_payment_branch`; the `AnyOf` apply arm now uses the same entry cost
frame its offers use), announced object-payment validation
(`announced_cost_objects`, Sacrifice joins the Exile/Remove/Behold arm),
nonmana cost checks (`nonmana_parts_payable`), `cursor_entry_mut`,
`enter_child`, `selection_present`, `target_count`, `branch_label` and named
open keywords. Debug `cards` + `rules_tests` + lib: all pass except two
failures that reproduce before compress at `e46904a16`:
`state_edit::quiet_move_preserves_exile_cards_and_defers_an_unattached_aura`
("event requiring a choice needs a retained caller") and
`match_fixtures::fixtures_are_exact_and_deterministic` (heavy fixture drift
120/13/572 → 120/16/574). The emblem-count test now reads the catalog size
(Chandra's emblem made it 5).

## Compress after the final performance review

`e8f6d7960` removes the duplicate public-pile traversal from observations and sampling. Resolution payments build their object offers from one candidate scan. Opening and resuming a cast use the same frozen offer, including its remaining budget and once-per-turn key.

All 28 focused debug tests passed, including public and private piles, Behold, three-permanent sacrifice, signed power selections, Adventure previews, repeated casts under one budget, once-per-turn casting, and payment restoration across forks. The performance figures above describe the earlier measured build.

## Publication checks

The payment engine again reports the outstanding power when a crew or saddle
payment is submitted early.
The casting and token tests follow the announced hybrid colors and Deadly
Precision's `PaymentCost` branches. The generated protocol schemas carry the
current sacrifice rule citation, and the heavy search fixture pins the current
120-card, 15-slot, 570-event shape observed on macOS and Linux. Older v11
observation archives preserve their recorded rows and default the appended
`proliferated` field to zero. The double-precision gradient oracle allows the
measured cancellation error for parameter gradients while retaining the
existing output and object-gradient bounds.

The paired post-compress release check matched all game and search witnesses,
but steps retired 1.89% more instructions and search retired 2.88% more. The
2% budget led to reverting `e8f6d7960` in `e6dacf2d2`. The rejected benchmark
receipts are in `/private/tmp/mtg543-publish.mN0Cfi9x/`.

The restored release retired 1.02% more instructions in steps and 1.64% more
in search than the paired gate build. Both are within the 2% budget. The 512
games and all 120 search decisions matched the baseline witnesses. Receipts
are in `/private/tmp/mtg543-restored.iti1OjbD/`.

The targeted Rust rerun passed 175 card, search, and protocol tests, plus the
separate 99-test crew regression run. The final extension passed the public
API check and 46 focused Python checks including all three historical archive
layouts, the pinned pilot, and authored live/headless/replay parity. CUDA was
unavailable locally. Chromium passed Academy’s four-mana walkthrough.
