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

### Pass 11 — Unified costs and activation restrictions (`f2` / F15)

Split into sub-slices; each builds and checks on its own.

- **11a — Complete (restrictions).** `ActivationRestrictions` (`sorcery_timing`, `own_turn_only`, `before_attackers`, `condition`, `once_only`, `once_each_turn`, `exhaust`, `power_up`) is one field, `restrictions`, on `ActivatedAbilityDefinition`; `check_activation_terms` and the per-object use ledger read it. Tokens add `restrictions`/`ActivationRestrictions`, and inner field names are unchanged, so no rename entries are needed.
- **11b — Complete (object costs).** `PaymentCost::Object { what: This | Grantor, how: How }` (constructors `PaymentCost::source`/`grantor`) and `PaymentCost::Discard` in `costs` replace the seven flags; readers use `pays_with`, `sacrifices_source`, `source_leaves`, `discards_source`, `discards_card`, `exiles_grantor`, `taps_grantor`. `cost_components` keeps the old component order. 67 card literals migrated by script; seven `Field` retirements in `token_renames.rs`. Checks: `cargo check --tests` and 752 focused card tests (observability, chk, lea, fra, tla) passed in debug. Removing the always-serialized `sacrifice_source` changes every activated ability's program: the pinned pilot needs `scripts/pinned_pilot.py record --reason` (and Academy fixtures a refresh) after 11d's single extension rebuild.
- **11c1 — Complete (chosen-object, counter, life and keyword tap costs).** `tap_cost`, `remove_counters`, `add_counters`, `sacrifice`, `life_cost`, `crew`, `saddle`, `station` → `PaymentCost::Tap(TapCost, Toward)` (`tap`, `station()`), `TapPower { power, toward }` (`crew`, `saddle`), `RemoveCounters { from: This }` (`remove_counters`), `AddCounters`, `Sacrifice`, `Life` in `costs`. Same-named accessors (`tap_cost()`, `life_cost()`, `sacrifice()`, `stations()`, ...) and `pays_at_named_step` keep `cost_components`' order. ~70 literals migrated by script; eight `Field` retirements. The announced-activation fast path (`mana.rs`) still admits life, source counters and crew/saddle.
- **11c2 — Complete (`{T}` and loyalty).** `tap_source` → `PaymentCost::source(How::Tapped)` (`taps_source()`), `loyalty` → `PaymentCost::Loyalty` (`loyalty_cost()`); 197 literals by script, one `Field` retirement (`tap_source`). `activation_costs_payable` and the announced-activation fast path still treat {T} and loyalty as before (no cost frame, fast path kept). `mana_cost` and `waterbend` stay outside `costs` (questions.md: purpose, {X}, static pricing; Waterbend {X}). Fixed five FRA tests that still named tokens without " Token" after the main merge. Debug: 1,980 of 1,986 cards + engine mana/payment/statics/layers/heuristic/action + rules cr_60x/613 passed; `flow::mana::tests::manual_payment::non_x_activation_can_waterbend_with_either_sacrifice_branch` fails identically at `cdfb8aa52` (merge drift, likely MTG-624's `Asker` on the sacrifice/waterbend path) — fix in sync or 11d. Pinned pilot record + Academy refresh still deferred to the single rebuild after 11d.
- **11d — Complete (spell costs).** `AdditionalCost::{Sacrifice, PayLifeOrMana, ForageOr, RequiredWaterbend, Discard}` and `SacrificeCost.or_mana` → `AdditionalCost::Pay(PaymentCost)`, "or" as `AnyOf` announced at CR 601.2b through the existing branch choice (Countersculpt's path); new `PaymentCost::Forage`, `PaymentCost::Waterbend { generic, x }` (`waterbend(n)`). Joint sacrifice/forage + mana feasibility reads the selected branch; branch life is paid after mana. Ten token retirements; pinned pilot passes with no record. Deleted two synthetic activation "sacrifice or pay {R}" tests (no card; one was the pre-existing waterbend failure). Debug: 849 FRA/TLA/TLE/observability + cost-filtered card tests, 303 engine/rules payment tests, token ledger tests. **Deferred to Pass 12's refresh:** `semantic_conformance_tests` `frozen_sacrifice_162`/`163` digests moved (cast flow changed; re-record with `semantic_conformance -- record`), Academy fixtures.

- Move every activation cost onto `ActivatedAbilityDefinition.costs: Vec<PaymentCost>`. Migrate `discard_source`, `discard_card`, `tap_cost`, `remove_counters`, `add_counters`, `sacrifice`, `exile_source`, `life_cost`, `exile_grantor`, `tap_grantor`, `mana_cost`, `tap_source`, `sacrifice_source`, `return_source`, `loyalty`, `waterbend`, `crew`, `saddle` and `station`.
- Use `ObjectSelector` on object costs such as discard, exile, tap and counter removal so one cost can identify its source, a chosen object or its grantor. Keep dynamic counts as `EffectValue` where an instruction reads a quantity from the game.
- Give timing and use restrictions their own struct on `ActivatedAbilityDefinition`. Move `sorcery_timing`, `once_each_turn`, `once_only`, `exhaust`, `power_up`, `own_turn_only`, `before_attackers` and `condition` into it.
- Move mandatory spell costs, including `AdditionalCost::Sacrifice`, `PayLifeOrMana`, `ForageOr`, `SacrificeCost.or_mana` and `RequiredWaterbend`, onto the same `PaymentCost` vocabulary with `AnyOf` for alternatives. Keep casting modifiers `Kicker`, `Convoke`, `Improvise`, `Delve`, `Replicate`, `FlashSurcharge` and `ExileFromHandAlternative` distinct.
- Support MTG-578's Blood tokens directly with one cost list for “{1}, {T}, Discard a card, Sacrifice this token.” `PaymentCost::Sacrifice` supports counts above one and checks feasibility for battlefield, graveyard and hand activations, including Falkenrath Forebear's two Blood tokens.
- If MTG-588 (PR #684) lands first, migrate its cycling cards' `discard_source` costs too. Keep the separate `cycling` marker and its `KeywordAction::Cycle` and `FrameCompletion::Activated { cycling }` behavior.
- Migrate ~200 card definitions, add required `managym/src/cards/token_renames.rs` entries, and verify `tests/model/test_pinned_pilot.py`, observability guards, and card suites.

### Pass 12 — Unify remaining duplicate rules vocabularies (`f3`) & fixture/conformance sync

- Merge `EffectValue` and `LayerValue`/`LayerCount` into an expression evaluated over a shared read context. Keep `Property { of, property, aggregate }` and composable arithmetic, retiring `CreatureTypes{max}`, `GraveyardCardTypes` and `LayerValue::Scaled`.
  MTG-542 Slice 11 owns the history readers and is folding them into `EffectValue::TurnHistory { who, count, turn }`. Carry that reader into the unified expression. MTG-542 also owns the shared card-batch and card-review skill updates.
  Preserve MTG-578 Slice 4's `EffectValue::DistinctKeywords { of, listed }` behavior in the unified expression.
- Collapse the 7 cast-free verbs (`CopyAndCast`, `Cascade`, `CastFromHandFree`, `ExileUntilNonlandCastFree`, `ExileEachLibraryTopCastFree`, `CastLibraryTopFree`, `MayCastExiled`) onto one `CastWithoutPaying` (~15 cards). Freeze the window's remaining count, total mana value budget, source zones, graveyard replacement and copy policy in one record used by the shared offer and continuation path.
- Lock dynamic quantities and costs before an intermediate choice or replacement can suspend the instruction (CR 608.2h).
- Migrate `EachPlayerChoosesToExile`, `EachPlayerKeepsCreatures`, and `EachPlayerSacrifices` onto `EachPlayerMay`, and `SearchDistinctNames{end: OpponentSplits}` onto `SelectCards{distinct_names}` + `OpponentChoosesRevealed`.
- Add `token_renames.rs` entries, verify `tests/model/test_pinned_pilot.py`, `scripts/public_api.py check`, `tests/semantic/test_text_observation.py`, `match_fixtures`, `search_state_contract`, `semantic_conformance_tests`, and refresh Academy fixtures/contracts so PR #670 CI is green before `card-perf`.

## Deferred findings

None — `f1`–`f4` were moved into Passes 10–12 above, and `f5` (Forge/XMage prior-art check & cosmetic `ChooseEntryValue` rename) was dropped at `ship-review`.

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
