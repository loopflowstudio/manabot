# MTG-780 — Exercise the abilities the nightly coverage sweep never reaches

## Outcome & demo

Raise the full-catalog ability coverage sweep's resolved rate substantially from the #785 baseline — **1,568/2,330 (67.3%)** overall and **1,330/1,986 (67.0%)** across Standard (`vow,fra,hob,tla,fdn`) — to **≥90%** (targeting ~92–96% overall and Standard) with **0 execution failures**, every newly reached ability checked by `invariants::check` and debug assertions on every step, and the full debug sweep well inside the nightly job's 60-minute budget (target ≤4 min locally / ≤12 min on `ubuntu-latest`).

**Headless acceptance check (demo):**

```bash
CARGO_BUILD_JOBS=2 cargo run --locked --manifest-path managym/Cargo.toml --bin semantic_conformance -- \
  coverage --sets all --seed 24301 --max-commands 128 --case-timeout-ms 30000 \
  --report managym/target/semantic-conformance/ability-coverage.json \
  --failure-dir managym/target/semantic-conformance/coverage-failures
```

Acceptance requires:
1. Exit code `0`, `0 failures`, `not_run` empty, deterministic JSON report (excluding `elapsed_ms`) matching scoped `--sets` / `--cards` runs row-for-row.
2. Resolved rate substantially above 67.3% overall and 67.0% Standard (target ≥90%), with before/after per-set counts (`all`, `vow`, `fra`, `hob`, `tla`, `fdn`, `vow,fra,hob,tla,fdn`) and largest remaining `never_reached` families documented in `.lf/scratch/ability-sweep-report.md`.
3. Any engine or card bug surfaced by newly reached abilities is either fixed here with a directed regression test or filed as a bug Task with an ignored reproducing witness.
4. All PR conformance gates pass (`semantic_conformance_tests`, `conformance::bounded` & `conformance::coverage` unit tests, `--sets jou`, 4-card canary, and `fuzz`).

## Probe baseline & root-cause inventory (`7779223640`)

Fresh debug baseline (`--sets all --seed 24301 --max-commands 128 --case-timeout-ms 30000`, M4 Max): 1,843 cases, 213,057 commands, **95.7 s wall**, **0 failures**.

| scope | definitions | resolved/rated | rate | stacked_never_resolved | never_reached | applied |
|---|---:|---:|---:|---:|---:|---:|
| all | 1,911 | 1,568 / 2,330 | 67.3% | 4 | 758 | 138 / 218 |
| vow | 321 | 239 / 382 | 62.6% | 1 | 142 | 10 / 31 |
| fra | 285 | 259 / 386 | 67.1% | 0 | 127 | 34 / 42 |
| hob | 193 | 186 / 265 | 70.2% | 0 | 79 | 7 / 11 |
| tla | 294 | 304 / 431 | 70.5% | 0 | 127 | 13 / 21 |
| fdn | 517 | 371 / 551 | 67.3% | 2 | 178 | 45 / 65 |
| vow,fra,hob,tla,fdn | 1,581 | 1,330 / 1,986 | 67.0% | 3 | 653 | 109 / 170 |

Exact AST breakdown of the **758 `never_reached`** rows (**653 Standard**):
1. **Mana abilities never tapped (~145 / ~123 Std):** 109 front `Activated` mana abilities (dual lands, mana rocks/dorks), 31 printed `Mana`, 1 `TriggeredMana` (`Badgermole Cub`), ~4 static mana grants (`Great Divide Guide`, `New Horizons`). `ManaPayment::Manual` already offers every useful `TapForMana` and mana `ActivateAbility`, but Player 0 has no second spell to fund after the card lands and 10 basic lands crowd out random taps.
2. **Missing post-entry actions/events (~275 / ~240 Std):** `Casts` (89), `EntersTheBattlefield` (79, including tribal/power/raid/kicker/life/second-creature conditions), `Dies` / `LeavesTheBattlefield` / `Sacrificed` (72), `GainsLife` (11), `Draws` (11), `Discards` (2), `Performs` (3), `PutsCountersOn` (2), `BeginningOf` + intervening-if (27). Player 0 only holds 1 spell + basics and controls only a 3/3 red `Hill Giant` (neither power ≤ 2 nor power ≥ 4, no Changeling tribes, no artifact/enchantment/tokens, no MV ≤ 3 creature in graveyard).
3. **Graveyard, hand, and inset competition (~74 / ~62 Std):** `zone: Graveyard` activations (22), `Disturb` back faces (11), `InGraveyard` triggers (4), `zone: Hand` cycling/channel (5), `Adventure` (8), `Omen` (4), `Prepared` (8), plus ~12 self-ETB cards whose single copy was cycled or cast as an Omen instead of cast as a permanent.
4. **Opponent spells, targeting, and board colors/types (~62 / ~52 Std):** `Ward` (23), `BecomesTargeted` (3), counterspells/spell-copies (12), color-hoser/nonbasic-land targets (6: `Deathmark`, `Essence Burn`, `Refute Destiny`, `Rending Volley`, `Demolition Field`), opponent cast triggers (8), blocking/combat (10). Opponent controls only red creatures and basic lands and holds a single `Giant Growth`.
5. **Loyalty ultimates, high-pip/high-MV costs, counters, and combat damage (~84 / ~75 Std):** 14 planeswalker ultimates (all Standard), 8 triple/quad-pip or MV ≥ 9 cards (`Hexhaven Invigorator` `{G}{G}{G}{G}`, `Arcanis`, `Linden`, `Massacre Wurm`, `Pelakka Wurm`, `Return to the Light Realms`, `Emrakul`, `The Great Henge`), counter thresholds/chapters, `Attacks` / `Training` / `DealsCombatDamage` / `DealsDamage` / `Crew` / `Equip`.
6. **Non-Disturb transforming back faces & Meld (~29 / ~22 Std):** Daybound/Nightbound werewolves, transform-on-death/discard/lifegain/counters/Saga-III cards, MDFC back faces (`Glasspool Shore`), and 2 Meld results (`Chittering Host`, `Ragnarok, Divine Deliverance`, whose partners are in `Condition::OwnsMeldPair`).

The 4 `stacked_never_resolved` rows are `rix.fanatical_firebrand`, `sth.fling`, `m21.heartfire_immolator` (self-targeting before sacrifice fizzle) and `vow.lantern_of_the_lost` (exiling graveyard in response to own ETB).

## Design: coverage-guided selector + lean base start + AST-driven follow-up scenarios

Reshape the existing `conformance/bounded.rs` and `conformance/coverage.rs` path instead of building a parallel runner or a per-card script table:

1. **`ChoicePolicy` on `Case` (`managym/src/conformance/bounded.rs`):**
   - Add `#[serde(default, skip_serializing_if = "ChoicePolicy::is_uniform")] pub policy: ChoicePolicy` (`Uniform` default, or `Coverage { target: String, focus: CoverageFocus }`).
   - `fuzz` and all existing v3 `FailureReceipt` JSONs stay `Uniform` with unchanged wire bytes; coverage receipts serialize `policy` and replay identically through `semantic_conformance replay <receipt.json>`.
   - `select_coverage_action` inspects `&Game`, `&ActionSpace`, `target` front-face `CardDefId`, and `game.ability_coverage` counts to choose deterministically (with `rng` tie-breaking within each priority tier):
     - **Mana payment (`TapForMana` / mana `ActivateAbility`):** pick `target`'s unreached mana or activated-mana ability first (or land-creature when `target` has an unreached `TriggeredMana`).
     - **Player 0 Priority:** (1) unreached cast/play/foretell/turn-face-up of `target` (or casting `target` front face when battlefield abilities are unreached); (2) unreached `ActivateAbility`/`ActivateCardAbility` of `target`; (3) support spells/activations *only after* `target` has landed (fixes cast/ETB/life/draw/discard ordering); (4) normal play / pass, downweighting redundant basic-land plays once Player 0 controls ≥10 lands so turns advance cleanly.
     - **Opponent Priority:** prefer casting opponent spells (creature/targeted instants) over passing or playing basics; downweight `Waterbending Scroll`.
     - **Targets:** avoid self-targeting a permanent sacrificed by the same spell/ability when another legal target exists; opponent spells prefer targeting `target` (exercises `Ward`, `BecomesTargeted`, `Dies`).
     - **PayOrNot:** prefer `PayCost` (Kicker, Cleave, Gift, Ward, Waterbend, optional costs).
     - **Combat:** declare `target` (and larger partner for Training) as attacker; under `CoverageFocus::CombatDamage`, opponent declines blocking `target`.
     - **DayNight focus:** once `target` is on the battlefield during Day, pass with 0 spells cast until Night transforms it under CR 732, then exercise back-face abilities.

2. **Upgraded lean Base start (`start_for` in `managym/src/conformance/coverage.rs`):**
   - Player 0 battlefield: 4 of each basic land (20 lands, folded by interchangeability into 5 offers; covers up to 4 pips of one color and MV 20 on Turn 1), ready `Three Tree Mascot` (2/1 colorless Artifact Creature — Changeling: every tribe, artifact, power ≤ 2), ready `Chameleon Colossus` (4/4 green Changeling: power ≥ 4, 2nd creature sharing every tribe for Crew/Training/tap-two).
   - Player 0 graveyard: `Savannah Lions` (MV 1 creature), `Hill Giant` (MV 4 creature), `Three Tree Mascot` (artifact creature), `Divination` (sorcery), `Unsummon` (instant).
   - Player 0 hand: `target`, `Three Tree Mascot` (`{2}` generic Changeling Artifact Creature — spendable by colorless and tribal-restricted mana), `Aang's Journey` (`{2}` Sorcery Lesson — search + gain 2 life), `Abandon Attachments` (`{1}{U/R}` Instant Lesson — discard + draw 2).
   - Opponent battlefield: 1 of each basic land + `Azorius Guildgate` (nonbasic land), `Gray Ogre` (R), `Savannah Lions` (W), `Wind Drake` (U Flying), `token.bear_2_2_g` (G), `token.zombie_2_2_b` (B), `Wall of Stone` (0/8), `Waterbending Scroll` (artifact), `Honor of the Pure` (enchantment).
   - Opponent hand: `Giant Growth` (G instant), `Unsummon` (U targeted instant), `Lightning Bolt` (R targeted instant), `Savannah Lions` (W creature), `Typhoid Rats` (B creature).
   - Deck builder distributes basic-land removals evenly across all 5 basics (keeping ≥6 of each basic in the 60-card deck) and enforces ≤4 copies when `target` is also a fixture card.

3. **AST-driven follow-up scenarios + `Start.post_counters`:**
   - Add optional `#[serde(default, skip_serializing_if = "Vec::is_empty")] pub post_counters: Vec<PermanentCounters>` to `Start` in `bounded.rs` (applied via a second `game.edit_game_state` call in `Start::build` by resolving `(player, name)` to the placed permanent's `Permanent.id` and issuing `GameStateEdit::SetCounters`). Keeps `GameStateEdit`, Python bindings, and `tests/public_api.json` completely untouched.
   - After the Base scenario finishes for front-face card `C`, check whether `C` (front or back face) still has any `never_reached` or `stacked_never_resolved` rated ability. If all rated abilities resolved, stop immediately (zero extra games).
   - Otherwise, derive only the applicable follow-up scenarios from the remaining unreached abilities' `PrintedCharacteristics`, each running with `follow_up_commands = max_commands / 2` (so `--max-commands 1` runs 0 follow-ups, preserving 1-command smoke tests and the watchdog test) and distinct seed tag `card_seed_key(key) ^ scenario.seed_salt()`:
     - `Graveyard`: card has unreached graveyard activation, `InGraveyard` trigger, `Disturb`/`Flashback` back face, or graveyard-return ability — starts `C` directly in Player 0's graveyard.
     - `BoardBoosted`: permanent has unreached loyalty ultimate, counter-gated ability/chapter, `Dies`/`Sacrificed`/`LTB`/`GainsLife`/`Draws`/`Discards`/`LosesLife`/token-sacrifice/life-threshold ability — starts `C` ready on Player 0's battlefield with `post_counters` (e.g. `Loyalty = 12`, `Lore = 2`, or the required counter kind), `Vampiric Rites`, `token.food`/`token.clue`/`token.blood`/`token.treasure`/`token.jace`, and `SetLife(0, 35)` when a life-total condition is present.
     - `StackAndTargets`: unreached counterspell/copy/flash `Spell`, `Ward`, `BecomesTargeted`, `Opponent` cast trigger, `Blocks`, or `IsDealtDamage` — opponent starts with 2 of each basic and 5 cheap spells across all colors/types and targets `C` on Turn 1.
     - `AlternateFace`: unreached `Adventure`, `Omen`, `Prepared`, `zone: Hand` activation, or MDFC back face — focuses exclusively on the unreached profile/ability.
     - `DayNight`: unreached `Nightbound`/transform back face — starts `C` on battlefield and passes to trigger Night/transform cleanly.
     - `CombatDamage`: unreached `Attacks`/`DealsCombatDamage`/`Training` — starts `C` ready on battlefield with opponent's creatures tapped (`tapped: true`) and `CoverageFocus::CombatDamage`.
     - `MeldPair`: card's AST contains `Condition::OwnsMeldPair { partner }` — starts both halves on Player 0's battlefield so meld resolves naturally.

## Source of truth & affected surfaces

- **Canonical runner & types:** `managym/src/conformance/bounded.rs` (`Start`, `PermanentCounters`, `Case`, `ChoicePolicy`, `CoverageFocus`, `run_case`) and `managym/src/conformance/coverage.rs` (`coverage_with`, `start_for`, follow-up planner, coverage selector).
- **Consumers:**
  - `managym/src/bin/semantic_conformance.rs` (unchanged CLI interface).
  - `.github/workflows/ability-coverage-nightly.yml` and `.github/workflows/ci.yml` (unchanged invocations; same `--max-commands 128`).
  - `managym/tests/semantic_conformance_tests.rs` (report schema v2, `cases` = front-face count, determinism, scope invariance, `lea.lightning_bolt` 1/1 count).
  - `managym/README.md#ability-coverage-fuzzing` and `.lf/scratch/ability-sweep-report.md` (updated behavior & before/after measurements).
- **Absent/error states:**
  - Missing `policy` or `post_counters` in v3 `FailureReceipt` JSON defaults to `ChoicePolicy::Uniform` and empty `post_counters` (backwards-compatible).
  - Nonempty `post_counters` on a `reference` (`fuzz`) receipt is rejected alongside nonempty `edits`.
  - Unknown `target` key in `ChoicePolicy::Coverage` or unfound permanent in `post_counters` returns a typed error before stepping.
  - Coverage counts still aggregate strictly for `pack.card_of_face(ability.0) == id` (plus `MeldResult`), preserving exact row equality across `--sets all`, `--sets <set>`, and `--cards <key>`.
- **Unchanged surfaces:** `GameStateEdit`, `managym` Python bindings, `tests/public_api.json`, frozen `semantic-kernel-w17-v6` traces, and release `Engine Budget` benchmarks are untouched (unless a real engine rules bug is fixed in Pass 3, in which case its impact is verified explicitly).

## Boundaries & security

- **Nightly budget:** 60 minutes hard timeout on `ubuntu-latest`. Local M4 Max target: ≤4 minutes total wall time (~95 s Base + ~45–90 s for follow-ups on the ~25–35% of cards with unreached Base abilities), peak RSS ≤128 MiB (single live `Game` at a time, well within M4 Max 128 GiB host memory).
- **Per-step watchdog:** unchanged 30 s process-CPU budget (`--case-timeout-ms 30000`). Any timeout writes a partial report (`stopped_at`, `not_run`) and replayable receipt.
- **PR CI impact:** `--sets jou` (4 cards) and 4-card canary remain <3 s total in debug.
- **Security:** `lf security-review` is **not** needed — offline deterministic game fuzzing with no auth, secrets, network I/O, or untrusted external input.

## What goes

- No files deleted; the single static `start_for` assumption is replaced in place by the upgraded Base start + AST-driven follow-up planner in `managym/src/conformance/coverage.rs`.
- **Exclusions:** Do not alter `AbilityRating` rules or relax `invariants::check` to inflate percentages; do not touch `fuzz` choice selection or frozen conformance receipts unless an actual rules bug requires a fix; do not add a hand-maintained 100-card override table where an AST-driven scenario works.

## Passes

### Pass 1: Coverage-guided selector + upgraded Base start (de-risks core mechanism)
- Add `ChoicePolicy` and `CoverageFocus` to `Case` in `managym/src/conformance/bounded.rs`; route `run_case` action selection through `ChoicePolicy`.
- Implement `select_coverage_action` and upgrade `start_for` (Base start) in `managym/src/conformance/coverage.rs`.
- Add unit tests for coverage receipt replay (`ChoicePolicy::Coverage` round-trip and exact step reproduction) and mana-ability prioritization.
- Run PR canary, `semantic_conformance_tests`, and full debug `--sets all` sweep. Measure Pass-1 resolved rate, wall time, RSS, and triage any surfaced failures.

### Pass 2: `Start.post_counters` + AST-driven follow-up scenarios
- Add `PermanentCounters` / `post_counters` to `Start` in `bounded.rs` with validation and unit test.
- Implement the AST-driven follow-up planner (`Graveyard`, `BoardBoosted`, `StackAndTargets`, `AlternateFace`, `DayNight`, `CombatDamage`, `MeldPair`) in `coverage.rs` with `follow_up_commands = max_commands / 2`, skipping follow-ups whenever all rated abilities already resolved.
- Add targeted unit tests for planeswalker ultimate reachability, Disturb/graveyard activation reachability, and `--max-commands 1` watchdog preservation.
- Run full debug `--sets all` sweep; measure Pass-2 resolved rate, wall time, RSS, and capture any newly surfaced failures.

### Pass 3: Residual gap audit & bug triage
- Dump exact Rust details for remaining `never_reached` and `stacked_never_resolved` rows (prioritizing Standard `vow,fra,hob,tla,fdn`).
- Close any remaining high-leverage systemic clusters (missing counter kinds, condition setups, or edge cases in selector/follow-ups; small constructed positions only where no general scenario applies).
- For every real engine or card bug surfaced across Passes 1–3: fix cleanly with a directed regression test, or file a scoped bug Task with an ignored reproducing witness if the fix belongs outside this PR.

### Pass 4: Full verification, docs, and final report
- Re-run the full debug sweep (`--sets all --seed 24301 --max-commands 128 --case-timeout-ms 30000`), PR canary, `--sets jou`, `fuzz` smoke, `semantic_conformance_tests`, and `conformance` unit tests.
- Record exact before/after per-set coverage table, runtime/RSS, and remaining `never_reached` families with reasons in `.lf/scratch/ability-sweep-report.md`.
- Update `managym/README.md#ability-coverage-fuzzing` to match the final runner behavior.
- Run `cargo fmt --manifest-path managym/Cargo.toml --all --check` and `git diff --check`.
