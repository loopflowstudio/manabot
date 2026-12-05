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

## Design: wanted abilities drive the selector, the start and the stop

Reshape the existing `conformance/bounded.rs` and `conformance/coverage.rs` path instead of building a parallel runner or a per-card script table. One concept carries the whole design: **the wanted abilities** — a `BTreeSet<AbilityKey>` of the card under test's rated abilities (front, back and meld faces) that the sweep has not yet resolved. It is owned by the sweep (`Sweep.counts` is its source), and it decides which action to prefer, which starts to play and when a game may stop. There is no `ChoicePolicy`, `CoverageFocus` or scenario enum.

1. **A receipt is its action tape (`managym/src/conformance/bounded.rs`):**
   - `run_case` takes a `choose: impl FnMut(&Game, &ActionSpace, &mut ChaCha8Rng) -> usize` closure. `fuzz` passes the uniform `rng.gen_range`; coverage passes the wanted-ability selector. `Case` gains no field and the selector is never serialized.
   - `replay_failure_with` replays **every** receipt from `action_tape` (today only timeouts do; other failures regenerate choices from `choice_seed`). The selector's heuristics will keep changing while `content_digest` does not, so a receipt that re-derived choices would report "failure reproduction drifted" for a bug that is still there. `compare` keeps checking step, checkpoint and error. Existing v3 receipts need no change: their tapes already hold every action.
   - `FailureReceipt` stays schema v3; the only new serialized field is `Start.post_counters` (below).

2. **Wanted-ability selector (`managym/src/conformance/coverage.rs`):** `choose` reads `&Game`, the offered actions, the wanted set and the game's own `ability_coverage` counts (a wanted key leaves the working set once this game resolves it), with `rng` tie-breaking inside each tier:
   - **One mapping from offer to ability.** A function in `flow/ability_coverage.rs` names the `AbilityKey` an offered `Action` would stack (cast profile, activated index, mana ability), beside the sink code that counts it. The selector prefers offers whose key is wanted. A directed test takes the preferred offer and asserts the sink's `stacked` count rose for that same key, so the two cannot drift.
   - **Mana payment (`TapForMana` / mana `ActivateAbility`):** a wanted mana ability first (or a land creature when a `TriggeredMana` is wanted).
   - **Player 0 priority:** (1) cast/play/foretell/turn-face-up the card under test while any wanted ability needs it on the battlefield or stack; (2) a wanted activation; (3) support spells and activations *only after* the card has landed (fixes cast/ETB/life/draw/discard ordering); (4) uniform play, downweighting basic-land plays once Player 0 controls ≥10 lands.
   - **Opponent priority:** prefer casting over passing or playing basics; downweight `Waterbending Scroll`.
   - **Targets:** avoid targeting a permanent the same spell or ability sacrifices when another legal target exists; opponent spells prefer the card under test (`Ward`, `BecomesTargeted`, `Dies`).
   - **PayOrNot:** prefer `PayCost` (Kicker, Cleave, Gift, Ward, Waterbend, optional costs).
   - **Combat and day/night are read off the wanted set, not a mode:** a wanted `Attacks`/`DealsCombatDamage`/`Training` trigger makes the card attack (with a larger partner for Training) and the opponent decline to block it; a wanted nightbound or transformed-face ability makes Player 0 pass without casting until the card transforms (CR 732).
   - **Stop:** a follow-up game ends as soon as its wanted set is empty. The first game always plays its full `max_commands`, so fuzzing depth never shrinks.

3. **Lean first start (`start_for` in `managym/src/conformance/coverage.rs`):** the card under test starts in hand.
   - Player 0 battlefield: 4 of each basic land (20 lands, folded by interchangeability into 5 offers; covers up to 4 pips of one color and MV 20 on Turn 1), ready `Three Tree Mascot` (2/1 colorless Artifact Creature — Changeling: every tribe, artifact, power ≤ 2), ready `Chameleon Colossus` (4/4 green Changeling: power ≥ 4, 2nd creature sharing every tribe for Crew/Training/tap-two).
   - Player 0 graveyard: `Savannah Lions` (MV 1 creature), `Hill Giant` (MV 4 creature), `Three Tree Mascot` (artifact creature), `Divination` (sorcery), `Unsummon` (instant).
   - Player 0 hand: the card under test, `Three Tree Mascot` (`{2}` generic Changeling Artifact Creature — spendable by colorless and tribal-restricted mana), `Aang's Journey` (`{2}` Sorcery Lesson — search + gain 2 life), `Abandon Attachments` (`{1}{U/R}` Instant Lesson — discard + draw 2).
   - Opponent battlefield: 1 of each basic land + `Azorius Guildgate` (nonbasic land), `Gray Ogre` (R), `Savannah Lions` (W), `Wind Drake` (U Flying), `token.bear_2_2_g` (G), `token.zombie_2_2_b` (B), `Wall of Stone` (0/8), `Waterbending Scroll` (artifact), `Honor of the Pure` (enchantment).
   - Opponent hand: `Giant Growth` (G instant), `Unsummon` (U targeted instant), `Lightning Bolt` (R targeted instant), `Savannah Lions` (W creature), `Typhoid Rats` (B creature).
   - Deck builder distributes basic-land removals evenly across all 5 basics (keeping ≥6 of each basic in the 60-card deck) and enforces ≤4 copies when the card under test is also a fixture card.
   - Every fixture that can act is a cost paid in all 1,843 games (Colossus Hammer made Gray Ogre 12/12 in #785). `Honor of the Pure` now pumps the opponent's `Savannah Lions`, and `Chameleon Colossus` can pump itself; measure each addition's gain in Pass 1 and drop the ones that buy nothing, as #785 did with Giant Growth.

4. **Follow-up starts derived from what is still wanted + `Start.post_counters`:**
   - After the first game, recompute the wanted set from `Sweep.counts`. Empty → no more games for this card.
   - Otherwise play at most one follow-up game per **origin of the card under test** that some wanted ability needs, each with `max_commands / 2` commands (so `--max-commands 1` plays no follow-up, preserving the 1-command smoke tests and the watchdog test) and seed identity `card_seed_key(key) ^ origin salt`. Counts accumulate across a card's games, so a follow-up can only add resolved rows, and each follow-up's wanted set is recomputed after the game before it:
     - **Battlefield** (ready, under Player 0's control): loyalty ultimates, counter-gated abilities and chapters, `Dies`/`Sacrificed`/`LTB`/`GainsLife`/`Draws`/`Discards`/`LosesLife`, life thresholds, `Attacks`/`DealsCombatDamage`/`Training`, nightbound and other transformed faces, and meld. The wanted abilities add what they need to this one start: `post_counters` (`Loyalty = 12`, `Lore = 2`, or the named counter kind), `Vampiric Rites` and `token.food`/`token.clue`/`token.blood`/`token.treasure` as sacrifice and lifegain fodder, an initial life total high enough for the printed condition (Felidar Sovereign needs 40 on upkeep), the opponent's creatures tapped for combat damage, and the `Condition::OwnsMeldPair { partner }` beside it.
     - **Graveyard** (Player 0's): graveyard activations, `InGraveyard` triggers, `Disturb`/`Flashback` and graveyard-return abilities.
     - **Hand, against an active opponent**: counterspells and copies, flash spells, `Ward`, `BecomesTargeted`, opponent cast triggers, `Blocks`, `IsDealtDamage`, and the `Adventure`/`Omen`/`Prepared`/hand-activation/MDFC-back rows the first game spent its single copy elsewhere on. The opponent starts with 2 of each basic and 5 cheap spells across colors and types.
   - `post_counters: Vec<PermanentCounters>` on `Start` (`#[serde(default, skip_serializing_if = "Vec::is_empty")]`) exists because one `edit_game_state` batch resolves permanent ids against the game before the batch, so it cannot put counters on a permanent it just placed. `Start::build` applies it as a second batch, setting the counter on every permanent of that name the player controls (no ambiguity error when the card under test is also a fixture). `GameStateEdit`, the Python bindings and `tests/public_api.json` stay untouched.

## Source of truth & affected surfaces

- **Canonical runner & types:** `managym/src/conformance/bounded.rs` (`Start`, `PermanentCounters`, `run_case`'s `choose`, tape replay), `managym/src/flow/ability_coverage.rs` (offer → `AbilityKey`) and `managym/src/conformance/coverage.rs` (`coverage_with`, `start_for`, wanted set, selector).
- **Consumers:**
  - `managym/src/bin/semantic_conformance.rs` (unchanged CLI interface).
  - `.github/workflows/ability-coverage-nightly.yml` and `.github/workflows/ci.yml` (unchanged invocations; same `--max-commands 128`).
  - `managym/tests/semantic_conformance_tests.rs` (report schema v2, `cases` = front-face count, determinism, scope invariance, `lea.lightning_bolt` 1/1 count).
  - `managym/README.md#ability-coverage-fuzzing` and `.lf/scratch/ability-sweep-report.md` (updated behavior & before/after measurements).
- **Absent/error states:**
  - Missing `post_counters` in v3 `FailureReceipt` JSON defaults to empty (backwards-compatible).
  - A tape action that the replayed game no longer offers reports the `semantic_action_index` error as a drifted reproduction.
  - Nonempty `post_counters` on a `reference` (`fuzz`) receipt is rejected alongside nonempty `edits`.
  - A `post_counters` name matching no permanent the player controls returns an error before stepping.
  - Coverage counts still aggregate strictly for `pack.card_of_face(ability.0) == id` (plus `MeldResult`), preserving exact row equality across `--sets all`, `--sets <set>`, and `--cards <key>`.
- **Unchanged surfaces:** `GameStateEdit`, `managym` Python bindings, `tests/public_api.json`, frozen `semantic-kernel-w17-v6` traces, and release `Engine Budget` benchmarks are untouched (unless a real engine rules bug is fixed in Pass 3, in which case its impact is verified explicitly).

## Boundaries & security

- **Nightly budget:** 60 minutes hard timeout on `ubuntu-latest`. Local M4 Max target: ≤4 minutes total wall time (~95 s first games + ~45–90 s for follow-ups on the ~25–35% of cards with abilities still wanted), peak RSS ≤128 MiB (single live `Game` at a time, well within M4 Max 128 GiB host memory).
- **Per-step watchdog:** unchanged 30 s process-CPU budget (`--case-timeout-ms 30000`). Any timeout writes a partial report (`stopped_at`, `not_run`) and replayable receipt.
- **PR CI impact:** `--sets jou` (4 cards) and 4-card canary remain <3 s total in debug.
- **Security:** `lf security-review` is **not** needed — offline deterministic game fuzzing with no auth, secrets, network I/O, or untrusted external input.

## What goes

- No files deleted; the single static `start_for` assumption is replaced in place by the lean first start plus follow-up starts derived from the wanted set in `managym/src/conformance/coverage.rs`.
- **Exclusions:** Do not alter `AbilityRating` rules or relax `invariants::check` to inflate percentages; do not touch `fuzz` choice selection (uniform) or frozen conformance receipts unless an actual rules bug requires a fix; do not add a hand-maintained 100-card override table where an AST-driven scenario works.

## Passes

### Pass 1 — built

`5e27f4a392` (base `463c321b7d`): tape replay, wanted-action selection, and the richer first start. See [the Pass 1 sweep and checks](ability-sweep-report.md#mtg-780-pass-1).

### Pass 2 — built

`f548586564` (base `3a5e6f7d79`): counter batches and three wanted-ability origins. Back-face starts must use the front face's legal route, including Flashback for Esper Origins. See [the Pass 2 sweep and checks](ability-sweep-report.md#mtg-780-pass-2).

### Pass 3 — built

`a9f7f3d5ad` (base `6a6029289d`): audited the exact misses and drove the wanted events in follow-ups. Coverage is 91.6% overall and 91.7% Standard, with zero execution failures. Both remaining stacks resolve at a higher command cap. See [the Pass 3 sweep and checks](ability-sweep-report.md#mtg-780-pass-3).

### Pass 4 — verified

`a415c5c096` (base `2b60e5427d`): repeated Pass 3's full report apart from timing, matched both PR scopes, and passed all 39 targeted tests and the PR fuzz run. See [final verification and residuals](ability-sweep-report.md#mtg-780-pass-4--final-verification). The broader verifier remains deferred to CI.

## Review targets

- **Replay reaches the checks that run before the next action.** `run_case`
  checks game over, a missing action space and an empty one before it records
  an action, so a stuck game writes a receipt with N actions and a failure at
  decision N. Replay iterates `0..tape.len()` and reports "no longer
  reproduces" (probed at `9fe1b484e9`: clear the published action space in
  `after_step`, record, replay with the same fault). Before this branch a
  `fuzz` receipt regenerated its choices and reproduced. When a tape runs out,
  run the same pre-action checks once at the following decision without
  taking an action. Checkable: a directed test in `conformance/bounded.rs`
  records `game has no active action space` and `replay_failure_with` returns
  `reproduced failure`; existing replay tests and the timeout messages are
  unchanged; receipt schema stays v3. Update the replay paragraph in
  `managym/README.md#ability-coverage-fuzzing` if its wording changes.

## Deferred findings

- A panic inside the coverage selector is caught as a card failure and its
  receipt cannot replay, since replay never calls the selector. None occurred
  in four sweeps. Labeling selector panics apart is about ten lines.
- `followup_origin`, `start_for` and `choose` each read the printed trigger
  for what a wanted ability needs. They share the event predicates and agree
  today; a single derived value would not remove the per-decision reads.
- The offer-to-key agreement test covers `TapForMana` only. Casts and
  activations share the sink's functions and are covered by the origin
  witnesses' `resolved > 0` assertions.
- Resolved rows only accumulate within one sweep. Pass 3 lost nine Pass 2
  resolutions across a selector change.

## Docs updated

- `managym/README.md` (`### Ability coverage fuzzing`): updated first start, wanted-ability selector, follow-up starts by origin (`Battlefield`, `Graveyard`, `Hand`), `cases`/`commands` accounting, `start.post_counters` in v3 `FailureReceipt`, and tape-based `replay` for every receipt. No open design questions surfaced.
