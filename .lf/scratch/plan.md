# MTG-671: Fix engine hang in coupled Delve mana payment search

## Outcome

Games with **Teval, Arbiter of Virtue** (or any Delve spell beside a static or
graveyard-reading effect) no longer hang during priority castability checks.
Both QA repros — seed 5048 decision 184 (>15 min, ~12 GB) and seed 5063
decision 250 (>30 s, ~1.2 GB) — finish the step in milliseconds with the same
legal actions and payment semantics. The hang is in the priority check after
the declined block, not in combat.

## Root cause (verified by CPU sampling, both seeds 100% in one stack)

```text
Game::priority_action_space -> castable_mana_value -> payable_spell_cost
  -> can_pay_priced_spell -> payable_with_help_and_life -> PaymentModel::plan
  -> CoupledPayment::plan -> CoupledSearch::visit <-> CoupledSearch::after
```

1. `BoardArithmeticProfile::add_static` (`managym/src/flow/mana/profile.rs`)
   has a wildcard `_ =>` arm setting `stateful_statics` and `writes_non_pt` for
   every unlisted static (Teval's `SpellsHave`, Spirit Token's
   `BlockRestriction`, The Lion-Turtle's `Restriction`). `stateful_delve()` is
   `stateful_abilities || stateful_statics || stateful_triggers` — it never
   asks whether anything reads the graveyard. `writes_non_pt` makes
   `sensitive_tap()` true, so every basic land is `Sensitive`.
2. `CoupledSearch` dedups equivalent sources only for `Invariant` sources while
   funding (`invariant_tried`, `coupled.rs` ~752), and graveyard cards have no
   equivalence at all (`pay_helped`). Result: `2^L × Σ C(G, ≤generic)` states,
   each failed `CoupledMemoKey` cloning permanents/effects/zones.
   - Seed 5063: 11 lands, 8 graveyard, Southern Air Temple `{3}{W}` → 190,464 states.
   - Seed 5048: 11–12 lands, 10 graveyard, Felidar Sovereign `{4}{W}{W}` → ~0.8–1.6M states.

## Design (revised after concept review, `.lf/scratch/concept-review.html`)

One read set, one static classifier, one source equivalence.

1. **Graveyard is a `StateReads` slice** (`managym/src/flow/layers.rs`). Add
   `GraveyardReads { any, fields: u16, mana_value, arrival }` as
   `StateReads.graveyard`, filled by the same `ReadSet` walk for mana
   abilities (including suffix effects) and layer plans: `Zone`/
   `TargetPlayersZone`/`ZoneMatching`/`Matching` over Graveyard|Exile (merging
   predicate fields), `EffectValue::Objects{in_zone}`/`Property` over those
   zones, `Condition::AnyGraveyardAtLeast`, `ObjectsShareColor` over those zones.
2. **One static classifier** (`profile.rs`). A function from one
   `StaticAbility` to what it can write for payment — nothing; P/T or
   non-haste keyword; types/control/abilities/haste; life or damage rules —
   as an exhaustive match (no wildcard), plus the static's graveyard reads.
   `add_static` folds it in. `independent_tap_pips` and
   `fixed_waterbend_sources` (`coupled.rs` 158, 254) keep their own scope (raw
   printed statics on both seats, inactive included) but ask the same function
   and delete their private lists; their stricter rules are phrased as
   "writes nothing a mana ability reads", not a named keyword.
   - `stateful_delve() = reads.graveyard.any`.
   - `sensitive_tap() = stateful_triggers || writes_non_pt` (unchanged formula,
     now fed by the exact classifier).
   - `stateful_statics` is deleted; `activation_mutates` asks the slices it
     means (`reads.life`, `reads.graveyard`).
3. **Interchangeable things are one choice** (`coupled.rs`, `help.rs`).
   - Widen the existing `invariant_tried` check to every source the search
     branches on: `PurposeProjection::sources_equivalent` plus facts a reader
     could tell apart (tapped, summoning sick, counters, attachments, effects
     naming the object). No parallel equality tuple.
   - `GraveyardCardKey`: project a graveyard card onto
     `profile.reads.graveyard` (fields, mana value, arrival); `pay_helped`
     branches once per class; `delve_payment_objects` caches its answer per class.
4. **Walker guard** (cards crate test). For every defined card, if a static or
   mana ability mentions Graveyard or Exile anywhere in its serialized
   definition, the walker reports `graveyard.any`. Catches new
   `Condition`/`EffectValue`/`ObjectSelector` variants that fall through
   `ReadSet`'s silent `_ => {}` arms and would make a coupled board pure.

### Choices made for review (headless; recommended direction taken)

- **One read set (review Q1 → 1a).** Teval + Theorix Metamage runs a coupled
  search bounded by generic + 1 states instead of staying on the pure solver.
  *Passed over:* the earlier plan's `direct_`/`characteristic_graveyard_reads`
  split with a chain rule — two fields and a soundness argument to save ~5
  states. Revisit only if `bench_steps` shows the coupled check on the 5048 board.
- **Dedup over `writes_mana_taps`.** *Passed over:* a hand list of 14
  modification kinds marking lands invariant; a wrong entry changes legality,
  while a source wrongly judged distinct only costs a branch.
- **No node cap / timeout / delve shortfall heuristic** — they risk false
  negatives or still hang on coupled boards.
- **CR 601.2g/h payment order (review Q2 → 2a).** Leave the interleaved payment
  decision alone; changing it moves action spaces, replay digests and
  Academy's payment panel. Recorded in `questions.md` for a person.

## Review targets

Targets 1–6 of the first review were met (concept review of `25a101541`:
both seeds finish, one classifier, graveyard slice in `StateReads`, directed
tests, catalog guard, offers unchanged). Pass 3 also met these targets.

1. **The guard checks the profile's answer.** The catalog guard asks
   `BoardArithmeticProfile::for_static` for each catalog static. It skips
   statics the classifier dismisses as settled before payment, and fails when
   a static the classifier marks as writing something mentions Graveyard or
   Exile but has `!reads.graveyard.any`. The mana-ability half of the guard
   is unchanged.
2. **`static_reads` has no guard-only arms.** The arms for `CantBeBlockedIf`,
   `FlashIf`, `Prohibit`, `Restriction`, `CombatRule`, `CostsLess` and
   `SpellsCostLess` are gone (about 35 lines).
3. **Granted statics ask the same question as printed ones.**
   `Modification::GrantStatic(a)` merges the payment reads of `a` (the
   classifier's answer), so a granted `FlashIf` over the graveyard leaves the
   board pure, the same as the printed static.
4. Targeted `manual_payment` / `coupled_boards` tests and the guard pass, and
   both seed replays still match their offer-and-choice fingerprints.

## Passes

1. **Done in `f006ecb84`** — Track graveyard/exile reads and share the static payment classifier.
2. **Done in `a9ecb79a8`** — Group equivalent coupled branches, check the catalog, and verify both replays.
3. **Done in `d27617e34`** — Route granted statics and the catalog guard through the payment classifier.

## Pass 1 evidence

Started at `46012558b3f76d1b2dfb082df31246014cedd909`. The 46 manual payment
tests passed, including pure Delve castability with Teval, Spirit Token and
Ovika, the exile-only cache regression, and the existing tap-before-Delve
ordering. The suite took 0.05 s after building. The diff verifier passed in
511.918 s, including 2,528 Rust tests and 218 Python tests. The verifier
writes the latest pass to `.cache/verify-plan.json`.

The debug Python replays produced the same recorded offer and choice
fingerprints as the pre-change extension through the reported decisions.

| Seed | Formerly stuck decision | Step time | Completed game |
| --- | ---: | ---: | ---: |
| 5048 | 184 | 609 ms | 8.030 s over 240 decisions |
| 5063 | 250 | 5.5 ms | 0.576 s over 257 decisions |

Seed 5048 also completed in 6.953 s before the projection fields were
expanded. One repeat after verification reached the 10 s wall timeout.
The final successful run used 7.110 CPU seconds and took 1.019 s at
decision 191, so the equivalence pass still has a measurable workload.

The replay script is at `/tmp/mtg-671.ZgVf3U/replay.py` on this machine.
In seed 5048's deck, `The Theorist, Jace Beleren` is one card name.

## Pass 2 evidence

Started at `3ccdf29914bd3c1d97a1541723cfafa0ef2d6aa7`. All 107 targeted
payment tests passed in 0.92 s after the debug build, including the
catalog walker guard. The guard runs against the cards catalog from the
engine crate so it can call the private walker. The count-only Delve
fixture searched five states for four generic pips. Both ordering
regressions and the filtered graveyard regression passed. The
ten-Forest rejection visited 155 states, down from 207, and its
14-mana control remained payable. The card crate check passed in 11.91 s.

The pass-scoped diff verifier rebuilt the dev extension and passed in
337.257 s with 2,527 Rust tests and 224 Python tests. The receipt is
`.cache/verify-plan.json`.

| Seed | Formerly stuck decision | Step time | Completed game |
| --- | ---: | ---: | ---: |
| 5048 | 184 | 8.712 ms | 0.613 s over 240 decisions |
| 5063 | 250 | 5.552 ms | 0.492 s over 257 decisions |

Both offer-and-choice fingerprints matched pass 1 through the reported
decisions. Seed 5063 also matched through game completion. The extra
full-game baseline comparison for seed 5048 reached its 10 s timeout.
The replay logs are in `/tmp/mtg-671.ZgVf3U/` on this machine. The
release Engine Budget check runs in CI.

## Pass 3 evidence

Started at `a8968c0233da38f7ac8a2a0443556192478d72a9`. The 51 focused Rust
tests passed in 0.511 s after the debug build. The catalog guard found every
graveyard and exile dependency it checks. The pure Delve regression exercised
both printed and granted graveyard-dependent Flash rules.

The pass-scoped diff verifier rebuilt the dev extension and passed in
370.295 s with 2,527 Rust tests and 224 Python tests. The receipt is
`.cache/verify-plan.json`.

| Seed | Formerly stuck decision | Step time | Completed game |
| --- | ---: | ---: | ---: |
| 5048 | 184 | 8.587 ms | 0.567 s over 240 decisions |
| 5063 | 250 | 5.393 ms | 0.471 s over 257 decisions |

Both offer-and-choice fingerprints matched the original prefixes and the
pass 2 full-game fingerprints. Replay logs are at
`/tmp/mtg-671.ZgVf3U/pass-3-replay-{5048,5063}.txt`.

## Deferred findings

- **CR 601.2g/h payment order** (review Q2) — File Task only if a person picks
  2b: following rule order removes delve-vs-mana coupling but changes the
  payment action space, replay digests and Academy. Not this Task.
- **`CoupledMemoKey` stores whole permanent/zone vectors** — Drop: with
  branching bounded by classes the memo is small.
- **Exhaustive `ReadSet` matches** — Drop for now: the catalog guard covers
  existing cards; making all three walker matches exhaustive is much larger.

- **Theorix-only boards still run a small coupled search** — Drop unless CI's
  Engine Budget `bench_steps` moves: decision 184 on seed 5048 takes 19 ms in
  debug against 5 ms for a pure board. The smaller fix then: drop reads for
  statics that write only P/T or non-haste keywords when no mana ability or tap
  predicate reads those fields.
- **`GraveyardCardKey` maps field bits by hand** — Drop: no unmapped bit exists;
  a card batch adding a `GraveyardReads` field bit adds the key field with it.
- **`with_card_power_reads` scans graveyards and exiles per state** — Drop:
  only when a reader inspects power; no catalog board shown to need a cache.
- **`GraveyardReads::changed` fills only `any`** — Drop: follows from the slice
  living in `StateReads`, as asked.

## Exclusions

- General solver redesign for arbitrary non-Delve coupled boards.
- `waterbend_shortfall` behavior.
