# Run every XMage and Forge test for cards in our catalog (MTG-758 / ba5c84)

- **Base revision:** `762d1965088090c15ce2c55c34f2b179ea9c7c8e` (#771 / MTG-754)
- **Wave:** `coverage` (Verification slot — scales #771's 83-scenario sample to every catalog card)
- **External engine pins** (same commits pinned in `managym/README.md`, checked out locally via gitignored sparse checkout in `.cache/external/`):
  - **XMage** (`magefree/mage`): `2fa03deedc0950efa2a41563ea01c86823962524`
  - **Forge** (`Card-Forge/forge`): `068513f95dba4820cd02d9c7c96581559f364fda`
- **Rules authority:** Wizards Comprehensive Rules effective `2026-11-06` and Oracle rulings. Upstream suites supply scenarios; the Comprehensive Rules decide every expected outcome (for example CR 510.1c free combat damage assignment supersedes older blocker-order tests).

## Outcome & demo

### Outcome

Exhaustively census every XMage and Forge rules test targeting any of managym's **1,838 non-basic catalog cards** (`1,843` total authored cards including 5 basics across 144 set files), port every runnable scenario into managym debug tests, and record every triaged scenario in `managym/tests/fixtures/external_scenarios.jsonl` as:

- **Passing:** `"status":"tested"` pointing to an active passing `cards::<set>::<fn>` or `rules::<module>::<fn>` test.
- **Failing (real divergence):** either fixed here if it meets the cheap-fix bar, or kept as a faithful failing test marked `#[ignore = "MTG-<n>: <reason>"]` with a filed `coverage` Task (scenario attached) and `"status":"tested"` in the ledger.
- **Blocked by missing mechanic or substantive unauthored card:** `"status":"needs"` with reusable lowercase kebab-case slugs: the mechanic's slug when a mechanic is missing, the card's name (`panglacial-wurm` precedent) when only a card definition is.
- **Not a two-player rules scenario:** `"status":"out-of-scope"` with the CR ledger's reason vocabulary: `multiplayer` (already used 36 times in `cr_examples.jsonl`) for `CardTestMultiPlayerBase` tests, and `upstream engine internals` for XMage rollback and Forge cache/serialization assertions. `needs` is only for work someone could author.

"Every" is a checked fact, not a hand count: `scripts/external_census.py` enumerates the in-scope upstream `@Test` methods at the pins and fails on any without a ledger row.

Report the exact hit rate from that script and the ledger (catalog cards with upstream tests, cards whose only upstream tests are out of scope, scenarios ported, passed, fixed, failed/filed, needs, out-of-scope, and why the per-card hit rate is 7.3% rather than padding).

### First-slice demo (end of Pass 1)

Run after Pass 1 lands `scripts/external_census.py` and the 171 recent-set XMage scenarios (`hob`, `fra`, `vow`, `tla`, `sos`, `fin`, `tdm`):

```bash
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  --test rules_tests --test-threads 2
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  -p managym-cards --test hob --test fra --test vow --test tla --test sos --test fin --test tdm \
  --test-threads 2
jq -r '[.engine, .status] | @tsv' \
  managym/tests/fixtures/external_scenarios.jsonl | sort | uniq -c
git grep -n 'ignore = "MTG-' -- managym/tests/rules managym/cards/tests/cards || true
```

### Final acceptance check (end of Pass 4)

```bash
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  --test rules_tests --test-threads 2
uv run --no-project python scripts/card_tests.py
uv run --no-sync python scripts/verify_plan.py run --base origin/main
cargo fmt --manifest-path managym/Cargo.toml --all -- --check
uv run --no-project python scripts/external_census.py   # exits 0: no in-scope upstream test lacks a row
jq -r '[(.rule|split(".")[0]), .engine, .status] | @tsv' \
  managym/tests/fixtures/external_scenarios.jsonl | sort | uniq -c
git grep -n 'ignore = "MTG-' -- managym/tests/rules managym/cards/tests/cards || true
```

- `rules_tests` (including `external_scenarios_ledger_is_valid` and `cr_examples_ledger`), `scripts/card_tests.py`, `scripts/verify_plan.py run`, and `cargo fmt --check` all pass with zero failures.
- Every `#[ignore = "MTG-<n>: <reason>"]` added in `managym/tests/rules/` or `managym/cards/tests/cards/` cites a synced `coverage` Task and reproduces its stated failure under `--run-ignored only`.
- Every dedicated XMage catalog-card test file (71/71), recent-set mechanic suite (6/6), non-filler card-subject topic test, and Forge rules/simulation test file naming a catalog card (15/15) is accounted for.

## Upstream census (probed at the pinned commits)

Probed locally against all `1,843` cards from `managym_cards::catalog()` (`1,838` non-basic + 5 basics `Plains`/`Island`/`Swamp`/`Mountain`/`Forest`) and sparse checkouts of both upstream test suites:

| Source class | Upstream files | `@Test` / puzzles | Already in ledger | New in scope | Unique non-basic catalog cards | Disposition |
|---|---:|---:|---:|---:|---:|---|
| XMage dedicated catalog-card files (`cards/single/` 46, `cards/<topic>/` 23, other 2) | 71 | 237 | 7 | 230 | 71 | **Port all** (Passes 1–3). The "other 2" are whole files outside `cards/`: `rollback/DemonicPactTest` (`testModes` ported; its 2 rollback methods are `out-of-scope` rows, `upstream engine internals`) and `multiplayer/BloodchiefAscensionTest` (all 3 methods are four-player `CardTestMultiPlayerBase` tests: `out-of-scope` rows, `multiplayer`) |
| XMage recent-set mechanic suites (`PrepareTest`, `DisturbTest`, `WaterbendTest`, `EmpowerJaceEffectTest`, `OmenCardsTest`, `EarthbendTest`) | 6 | 64 | 0 | 64 | 23 | **Port all** (Pass 1) |
| XMage non-dedicated `cards/<topic>/` card-subject methods (non-filler catalog card in file & method name, excl. 6 suites above) | 45 | 71 | 4 | 67 | 38 | **Port all** (Passes 1 & 3) |
| Forge rules/game/simulation tests naming a catalog card (`forge/game/`, `forge/gamesimulationtests/`) | 15 | 90 | 15 | 75 | 17 | **Port all rules scenarios** (Pass 4; pure Forge internal cache/serialization unit assertions get `out-of-scope` rows, `upstream engine internals`) |
| **In-scope subtotal** | **137** | **462** | **26** | **436** | **135 / 1,838 (7.3%)** | Every scenario recorded in `external_scenarios.jsonl` |
| XMage filler/incidental mentions (`cards/single/<other>Test.java` or vanilla/staple dummies like `Hill Giant`, `Llanowar Elves`, `Counterspell`, `Lightning Bolt`) | ~900 | ~2,400+ | — | 0 | — | Excluded: tests an unauthored card using a catalog card as filler |
| Forge `forge/ai/` heuristic & FlatMC tests | 103 | 1,689 | — | 0 | — | Excluded: tests Forge AI play-choice heuristics, not Magic rules |
| Forge `forge/card/`, `forge/deck/`, `forge/gamemodes/`, `forge/gui/` | 21 | 314 | — | 0 | — | Excluded: tests Forge card DB, deck format, Rogue mode, and UI |
| Forge `.pzl` puzzles (`forge-gui/res/puzzle/`) | 383 (71 hit catalog) | 383 | — | 0 | 115 (0 pure) | Excluded: 1-turn lethal puzzles with no rule assertion or scripted solution; **0/383** use only catalog cards (closest is `PS_TLA4.pzl` with 7 in-catalog, 3 unauthored) |

**Why the per-card hit rate is 7.3% (135 / 1,838):**

1. **Recent/primary sets have very few upstream per-card tests.** Our seven largest sets — `tla` (278 cards), `fra` (268), `vow` (254), `hob` (186), `fdn` (145), `tle` (36), `sos` (30) — represent **1,197 of 1,838 non-basic cards (65.1%)**, yet XMage only writes per-card regression tests for a handful of tricky cards per set (`hob` 9, `fra` 7, `vow` 5, `tla` 4, `sos` 1, `fdn` 0, `tle` 0).
2. **Forge has no per-card unit test suite** (`forge-game/src/test` + `forge-gui-desktop/src/test/java/forge/{game,gamesimulationtests}` has only 35 test files total across all of Magic, and 0 of 383 `.pzl` puzzles are self-contained in our catalog).
3. **Inset-spell name collisions are filtered out.** Strixhaven `sos.*` Prepared cards carry inset spells named `Lightning Bolt`, `Swords to Plowshares`, `Brainstorm`, `Rampant Growth`, etc.; matching only front/back faces and `"Front // Inset"` avoids 383 false hits on `Emeritus of Conflict`.

## Source of truth & affected surfaces

- **Canonical ledger:** `managym/tests/fixtures/external_scenarios.jsonl` — keep #771's JSONL fields (`engine`, `source_file`, `source_test`, `rule`, `summary`, status), sorted by `(rule_number(rule), engine, source_file, source_test)` with unique `(engine, source_file, source_test)`. No new JSON fields. The status is the shared `ledger_guard::Status` both ledgers already deserialize: `tested { test }`, `needs { needs }`, `out-of-scope { reason }`. `rule` is the CR subrule the scenario turns on, also for single-card rows; find a card's rows by `source_file`.
- **Offline guard:** `managym/tests/rules/external_scenarios_ledger.rs` + `managym/tests/rules/ledger_guard.rs` — already validates both `rules::<module>::<fn>` and `cards::<set>::<fn>` (across all 15 card test roots) plus `#[ignore = "MTG-<n>: <reason>"]`. One guard change in Pass 1: delete the `Status::OutOfScope { .. } => panic!` arm in `external_scenarios_ledger.rs` so the external ledger accepts the status its shared type and the CR ledger already have. #771 rejected it because its rows were a hand selection, where "out of scope" had no boundary; whole-file coverage gives it one.
- **Census check:** `scripts/external_census.py` (stdlib only, reads source as text, never runs upstream code) is the committed form of the kickoff probe. It reads the two pinned checkouts in `.cache/external/` (creating the sparse checkouts when absent, so the recipe lives in code) and the catalog's card names, takes as whole-file scope every XMage test file named for a catalog card plus a short explicit list (the 6 mechanic suites and 15 Forge files), and prints each `@Test` method with no ledger row, exiting nonzero if any. It also prints the hit-rate counts for the PR. It needs the network once and is not part of CI; the offline guard stays the CI check. Topic card-subject methods remain a judged selection like #771's rows and are not enumerated. Rerun it when a card batch lands to see which upstream tests the new cards bring into scope.
- **Test homes:**
  - Single-card ported tests go in `managym/cards/tests/cards/<set>.rs` (referenced as `cards::<set>::<fn>`), matching `managym/cards/tests/cards/README.md` and `cr_examples.jsonl`. All 53 affected set test files already exist and are mounted in their Cargo test roots.
  - Multi-card or general rules scenarios (especially Forge `forge/game/` and `forge/gamesimulationtests/`) go in `managym/tests/rules/cr_<section>_*.rs` (referenced as `rules::<module>::<fn>`).
  - Always check the target file first and reuse an existing test when it already proves the exact scenario and assertions; write a new test whenever the upstream scenario checks an uncovered branch or edge case.
- **Documentation:** Updated in place ahead of implementation in:
  - `managym/README.md` (`### External-engine rules scenarios ledger`): whole-file coverage + selected scenarios, `scripts/external_census.py` command and output contract (stdlib only, reads catalog source directly with no native rebuild, reports whole-file 92 files / 391 tests separately from curated topic-file rows), `cards/tests/cards/<set>.rs` single-card witness placement, `out-of-scope` (`multiplayer`, `upstream engine internals`), `source_file` card-row lookup, and `git grep 'ignore = "MTG-'` across both `managym/tests/rules` and `managym/cards/tests/cards`.
  - `managym/cards/tests/cards/README.md`: notes that single-card witnesses referenced by `external_scenarios.jsonl` live in `cards/<set>.rs` alongside `cr_examples.jsonl` witnesses and are checked by `external_scenarios_ledger`.
- **Companion-card substitution rule:**
  - *Allowed:* Substitute an unauthored vanilla dummy (`Grizzly Bears` → `Runeclaw Bear` / `Bear Cub`, `Silvercoat Lion` → white 2/2, `Balduvian Bears` → `Runeclaw Bear`, generic `Terminate` → `Murder`) when its specific card text is irrelevant to the tested card's rule.
  - *Forbidden:* Never weaken a test whose point is an interaction with an unauthored card's unique mechanic (`fuse`, `splice`, `mutate`, `commander`, `multiplayer`, `miracle`, etc.); record `status: "needs"` with reusable lowercase kebab-case slugs.
- **Cheap-fix bar & divergence triage:**
  - Fix here if it is a localized bug in `managym/src/flow/` or a single card definition in `managym/cards/src/<set>.rs` (~≤100 LOC) with **no** `managym-state` enum/field additions, **no** observation/schema/API changes, **no** new cards, and **no** curated-fixture digest churn (verify `rules_tests`, `conformance_tests`, `catalog`, `observability`, and `scripts/engine_budget.py` if `src/flow/` changed).
  - Otherwise file one `coverage` Task per root cause, not per scenario (`lf task create --wave coverage` listing every upstream `(engine, source_file, source_test)` it explains, one repro, and the CR citation; run `lf task sync` for its `MTG-<n>`; check open `coverage` Tasks first and reuse one that names the same cause). Several witnesses may cite the same `MTG-<n>`. Commit the faithful failing test with `#[ignore = "MTG-<n>: <reason>"]`, and record `"status":"tested"` in `external_scenarios.jsonl`.
- **Reproducible local cache (gitignored):** `.cache/external/xmage` and `.cache/external/forge` are sparse checkouts at the two pinned commits (`git init`, `git sparse-checkout set ...`, `git fetch --depth 1 --filter=blob:none origin <pin>`). Tests remain 100% offline with zero network calls or external-repo dependencies.

## Boundaries & security

- **Latency & CI budget:** Every ported test uses constructed positions with native `skip_trivial` enabled and runs in `< 1s` in debug (`cargo nextest --profile ci` caps any test at 5 minutes; `CARGO_BUILD_JOBS=2 --test-threads 2` locally).
- **Build scope:** Batch affected card test roots in a single `cargo nextest run -p managym-cards --test ...` invocation per pass; leave full workspace runs to `scripts/verify_plan.py run`.
- **Delivery size:** 436 scenarios will run well past the 5k-line PR ceiling. Every pass leaves the ledger valid and the census script reporting only later passes' files, so each pass can publish on its own; decide the split at `ship-review` (see `questions.md`).
- **Security:** No auth, secrets, outbound runtime data, or untrusted input. `lf security-review` is not needed.

## What goes

- Nothing deleted from engine, state, cards, or existing ledger rows; all 92 rows from #771 are preserved intact.
- **Exclusions:**
  - No new cards (`managym/cards/src/` additions), definition-ID shifts, `managym-state` variants, observation columns, or protocol/public-API changes.
  - No building or running Java XMage or Forge; read pinned sources from `.cache/external/`.
  - No bulk translation of Forge AI heuristic tests, Forge card-DB/UI tests, Forge `.pzl` puzzles (0/383 in-catalog), or XMage tests of unauthored cards that merely use catalog filler cards.
  - No Phase additions (covered in #771; this Task's scope is XMage and Forge catalog coverage).

## Passes

Each pass: read the pinned upstream files in `.cache/external/`, check existing tests in the target module, port uncovered scenarios (substituting only pure vanilla/removal dummies, never weakening assertions), triage every divergence (cheap fix vs filed `coverage` Task + `#[ignore = "MTG-<n>: ..."]`), record every triaged scenario in `managym/tests/fixtures/external_scenarios.jsonl` in sorted order, and run debug `rules_tests` plus all touched card test roots.

### First implementation slice

`35497b1596` (started at `669533e809`) implemented the pinned census and added 26 ledger rows (18 tested, 3 needs, 5 out of scope). This covers the seven dedicated TLA methods, Joined Researchers, Esper Origins, both Earthbend methods, all eight Waterbend methods, and the Demonic Pact and Bloodchief Ascension files from Pass 3. The census reports 343 missing whole-file rows, down from 369. Both ledger guards, 935 Rust tests and 236 Python tests passed through `verify_plan.py run --base 669533e809159173cff0c9f8f75dcaa7267760b4` in 172.419s. The directed FIN flashback witness, `cargo check --locked -p managym-cards`, Rust formatting and Ruff also passed.

### Prepare and Disturb slice

`4975db82c4` (started at `472211616f9222db7c3c2d1b2b435ad7eff9897d`) reconciled all 45 methods in the pinned Prepare and Disturb suites. The ledger records 34 passing scenarios, two failing SOS witnesses linked to MTG-763 (phasing keeps the old exile copy) and MTG-764 (the copied spell loses prepare identity), eight needs, and one XMage payment-dialog cancellation outside scope. The census reports 298 missing whole-file rows, down from 343. The diff verifier passed 733 Rust tests in 31.357s, including both ledger guards and 339 active SOS/VOW tests. The two ignored witnesses reproduced their respective assertions in a separate debug run. Card crate check and formatting passed.

### Empower, Omen and FRA slice

`72d55a7ede` (started at `1c25004475f0a175923bf892525655ff05d3dd0c`) reconciled all nine Empower and Omen methods and all 28 dedicated FRA methods. The ledger records 26 passing, one needing token-creation redirection, nine multiplayer methods and one XMage generated-text check. The census dropped from 298 to 261 missing whole-file rows. The diff verifier passed 639 Rust tests in 23.698s, including both ledger guards and 268 FRA/TDM tests. Card crate check and formatting passed. Full-suite verification remains for final acceptance.

### HOB slice

`6a85765e73` (started at `340ba4787142ce818533bcb743f5275f96775cb5`) reconciled 38 dedicated HOB methods and the Elrond and Eagle's Rescue topic methods. Of these, 39 pass and one reproduces MTG-766: simultaneous destruction of Wizard's Staff and its wearer produces one 4-damage dies trigger instead of two. The census dropped from 261 to 223 missing whole-file rows. The diff verifier passed 547 Rust tests in 22.527s, including both ledger guards and 176 active HOB tests. The ignored MTG-766 witness reproduced separately. The card crate check and formatting passed.

### VOW and recent-set topic slice

`b303a5bad2` (started at `10785988d58f26b83d2f010a701df24b38d67a5e`) reconciled 14 dedicated VOW methods and 18 topic methods. The ledger has 29 passing scenarios, two needs for bestow and morph, and the MTG-767 witness for The Mechanist leaving the Thopter subtype on an animated Construct. The census dropped from 223 to 209 missing whole-file rows. The scoped verifier passed 1,241 Rust tests in 51.844s, including both ledger guards and 870 active TDM/TLA/VOW tests. The reused FRA and FIN witnesses passed separately, as did card crate checking and formatting. The ignored MTG-767 test reproduced at the subtype assertion. Full-suite verification remains for final acceptance.

### Pass 2 — High-complexity older dedicated XMage card files (84 new scenarios across 13 files)

Covers the densest, gnarliest rules-interaction cards in the older catalog:

- Doubling Season and Muldrotha: done in the pass 6 commit (started at `f91d2bb25e`). There are 21 rows: 17 are tested and 4 need damage-prevention shields, defender-specific attack restrictions, or devotion. The census fell from 209 to 188. Muldrotha requires the artifact-or-creature choice at casting, as in the Wizards rulings, rather than XMage's deferred choice. The scoped verifier passed in 63s.
- Petroglyphs, Thousand-Year Storm and Vizier: done in `e7a40d5270` (started at `9101bdf0b7`). All 27 methods have rows: 23 tested in fut/grn/akh with catalog stand-ins, 3 need `morph` or `cipher`, and `test_WaitStackResolvedWithBolts` is out of scope (XMage harness). The census fell from 188 to 161. The scoped verifier passed 407 tests in 28s.
- Dryad Militant, Valakut, Clone and Lightning Bolt: done in `d312174a38`; 23 rows. The Valakut divergence is MTG-768 (`zen::valakut_resolves_after_the_entering_mountain_leaves`, ignored, reproduces life 20 vs 17).
- Counterspell, Huntmaster, Werewolf Ransacker, Thalia and the MTG-768 row: done in `91e14d2712` (started at `8cb5dc968d`). 13 rows: 11 tested (new lea/dka tests; Fork stands in for Twincast, Force of Negation for Dissipate, Pia's Thopter for Blade Splicer's Golem, Rusted Sentinel for Ornithopter) and 2 needs (`split-cards`, `memory-lapse`). Census 138 → 125; no Pass 2 file remains. Scoped verifier passed in 23s (log `.cache/mtg-758-pass-9-verify.log`). Pass 2 is complete.
- Next: Pass 3.
- `DoublingSeasonTest` (10 new / 12), `MuldrothaTheGravetideTest` (11), `MuragandaPetroglyphsTest` (10), `ThousandYearStormTest` (9), `VizierOfTheMenagerieTest` (8), `DryadMilitantTest` (7), `ValakutTheMoltenPinnacleTest` (7), `CloneTest` (4 new / 7), `LightningBoltTest` (6), `CounterspellTest` (4), `HuntmasterOfTheFellsTest` (4), `WerewolfRansackerTest` (3), `ThaliaGuardianOfThrabenTest` (1 new / 2).
- Verify `rules_tests` and the affected card test roots (`a_c`, `d_g`, `h_l`, `m`, `n_r`, `s_z`).

### Pass 3 — Remaining older dedicated XMage card files + older topic card-subject methods (100 planned scenarios remaining)

- Pass 10 batch done in `d15a3e91ce` (started at `4d9e8a8729`): Power Word Kill, Death Baron, Rune of Flight, Stroke of Midnight, Condemn, Cancel, Crash Through, Gratuitous Violence, Lathril, Disa and Omniscience. 22 rows: 20 tested (16 reuse existing witnesses; new afr/dis/ons/m3c tests; Taurean Mauler stands in for Avian Changeling, Mind Twist for One with Nothing, Fanatical Firebrand for Honden) and 2 `sen-triplets` needs. Census 125 → 103. Scoped verifier passed in 24s (log `.cache/mtg-758-pass-10-verify.log`).
- Pass 11 batch done (started at `e9bbbfc531`): the remaining 28 dedicated methods (Angelic Destiny through Goblin Bushwhacker). 25 tested (new m12/soi/isd/m14/som/dgm/m10/roe/dft/mh3 tests; Wildwood Scourge stands in for Endless One, Splinter Twin for Seance, Mind Twist for Red Sun's Zenith, Wildborn Preserver for Nettle Sentinel, Basilisk Collar for Accorder's Shield) and 3 needs (`phyrexian-metamorph`, `urzas-mine`, the three Urza lands). Altered Ego's `copyXCreature` follows CR 107.3m (6 counters) over XMage's 3. Census 103 → 75; every remaining missing row is Forge (Pass 4). Scoped verifier passed in 25s (log `.cache/mtg-758-pass-11-verify.log`).
- Pass 12 batch done in `672d0746dc` (started at `17951b46ad`): 48 older topic card-subject rows. 26 tested (new witnesses in rix/snc/znr/mrd/kld/akh/dft; Howlpack Piper stands in for Aether Vial, Giant Killer for Order of Midnight and Curious Pair, an injected trigger for Gremlin Tamer), 20 needs (`morph`, `mox-opal`, `nest-of-scarabs`, `until-end-of-combat-on-your-next-turn`, `phantasmal-image`, `torpor-orb`, `jodah-archmage-eternal`, `snapcaster-mage`, `mutate`, `split-cards`/`fuse`/`splice`), 2 out of scope (XMage test-only card emblems). Topic selection rule in questions.md. Scoped verifier passed in 26s (log `.cache/mtg-758-pass-12-verify.log`). Pass 3 is complete.
- Pass 3 complete.
- **50 new dedicated methods:** `AngelicDestinyTest`, `MasterThiefTest`, `TirelessTrackerTest`, `AlteredEgoTest`, `EssenceOfTheWildTest`, `BanisherPriestTest`, `GratuitousViolenceTest`, `MimicVatTest`, `StrokeOfMidnightTest`, `PowerWordKillTest`, `DeathBaronTest`, `CondemnTest`, `LathrilBladeOfTheElvesTest`, `RuneOfFlightTest`, `OmniscienceTest`, `DisaTheRestlessTest`, `OrbOfDreamsTest`, `HeartbeatOfSpringTest`, `ElvishRefuelerTest`, `MelekIzzetParagonTest`, `ImprisonedInTheMoonTest`, `CrashThroughTest`, `EatenByPiranhasTest`, `ElvishArchdruidTest`, `NecrodominanceTest`, `SplinterTwinTest`, `CancelTest`, `GoblinBushwhackerTest`. `GatekeeperOfMalakirTest` is already in the ledger.
- **50 new older-set card-subject topic methods** across 27 catalog cards (`Etali, Primal Storm`, `Void Winnower`, `Witness Protection`, `Glasspool Mimic`, `Black Sun's Zenith`, `Sundial of the Infinite`, `Joraga Invocation`, `Viridian Joiner`, `Bribery`, `Chandra, Torch of Defiance`, `Arbiter of the Ideal`, `Time Stop`, `Steel Hellkite`, `Wall of Omens`, `Omniscience`, `Garruk's Horde`, `Croaking Counterpart`, `Ajani's Pridemate` / `Arc Trail`, `Angel of Vitality`, `Gnarlid Colony`, `Felidar Cub`, etc.).
- Verify `rules_tests` and all touched card test roots.

### Pass 4 — All 15 Forge rules/simulation test files naming catalog cards (75 new scenarios) + final hit-rate report & full verification

- Pass 13 batch done in `895f71aae1` (started at `26cbbd0281`): both PerfPatch files (32 rows). 7 tested (new `cr_613_humility_removes_keywords_and_power_until_it_leaves`, `cr_305_7_blood_moon_replaces_a_nonbasic_lands_abilities_until_it_leaves` with injected Humility/Blood Moon witnesses on Serra Angel and Tranquil Cove, `prtr::militant_replacement_stops_when_it_leaves` for Rest in Peace; Urborg, gain-land, Authority and Doubling Season rows reuse existing tests); 25 out of scope (Forge caches, collections, UI views, card-text composition). Census 75 → 43. Scoped verifier passed in 21s (338 rules tests incl. ledger guards, affected card roots; log `.cache/mtg-758-pass-13-verify.log`). Probe `.cache/mtg-758-probe/add_forge_perf.py`.
- Pass 14 batch done in `b989d19ff1` (started at `0d32e06bf6`): the last 43 Forge rows. 11 tested (new `cr_704_5a_player_loses_below_zero_life`, `cr_704_3_life_below_zero_mid_resolution_is_not_checked`, `cr_704_5b_drawing_past_the_library_draws_what_remains_then_loses`, `cr_510_2_lifelink_gain_and_combat_damage_are_checked_together`, `cr_725_1d_ending_the_turn_during_cleanup_starts_a_new_cleanup`, `cr_601_3_cost_reduction_alone_grants_no_permission_but_rides_on_one`; zero-life, empty-library and Omniscience rows reuse tests), 21 needs (`cast-during-library-search`/`panglacial-wurm`, `storm`, `goad`, `attacker-count-limits`, `beam-me-up`, `poison-counters`, `madness`, `concession`, unauthored win/lose cards), 11 out of scope (5 multiplayer, 6 Forge internals: cancelled casts, mana refunds, keyword property strings, digital perpetual). Census 43 → 0: whole-file rows 281 tested, 59 needs, 51 out of scope. Scoped verifier passed in 20s (344 rules tests incl. both ledger guards; log `.cache/mtg-758-pass-14-verify.log`). Probe `.cache/mtg-758-probe/add_forge_last.py`.
- Pass 15 final acceptance done at `8fa5f00669` (merge base `9e8e89dcc3` = origin/main). See **Final report** below. Pass 4 is complete; all passes are built.
- Port/triage all remaining rules scenarios across the 15 Forge files (`PerfPatchRulesTest` 24, `PerfPatchFollowUpRulesTest` 8, `ComprehensiveRulesSection104` 12, `EndTurnCleanupPriorityTest` 5 new, `CastDuringResolutionPriorityTest` 4 new, `CombatExplainerTest` 4 new, `GrantedCastTest` 4 new, `BeamMeUpTest` 5, `CopyOrderOnStackTest` 2, `ManaRefundServiceTest` 2, `SimultaneousEntryTriggerTest` 1 new, `ReplacementHandlerTest` 1, `CancelledCastDuringResolutionTest` 1, `TurnBasedActionCastPriorityTest` 1, `UntapStepCastTest` 1 new). Pure Forge internal cache-implementation assertions (if any have no Magic rules content) get `out-of-scope` rows with reason `upstream engine internals`.
- Run the full Final acceptance check (`rules_tests`, `scripts/card_tests.py`, `scripts/verify_plan.py run`, `cargo fmt --check`, `scripts/external_census.py`, `--run-ignored only` for every filed `MTG-` witness) and write the final hit-rate & divergence report in `.lf/scratch/plan.md` for PR delivery.

## Final report (pass 15, at `8fa5f00669`)

**Acceptance checks — all pass:**

- `rules_tests` (nextest, `--test-threads 2`): 344 passed, 2 skipped, including `external_scenarios_ledger_is_valid` and `cr_examples_ledger`.
- `scripts/card_tests.py`: exit 0 (ownership/selection valid).
- `verify_plan.py run --base origin/main`: passed in 80.3s. 3 + 344 + 1,660 card + 40 engine Rust tests and 237 pytest tests, zero failures. Log `.cache/mtg-758-final-verify.log`.
- `cargo fmt --check`: clean.
- `external_census.py`: exit 0, **0 missing rows**. Log `.cache/mtg-758-final-census.log`.
- `--run-ignored only` on the 5 witnesses: all 5 fail exactly as stated.
  - MTG-763: `sos::prepared_designation_remakes_the_current_inset_when_phasing_in`, `(1, ["Craft with Pride"])` vs `(0, ["Twofold Intent"])`
  - MTG-764: `sos::copying_a_prepare_spell_preserves_its_rules_identity`, `[true, false]` vs `[true, true]`
  - MTG-766: `hob::wizards_staff_doubles_dies_damage_when_destroyed_with_its_wearer`, `[4]` vs `[4, 4]`
  - MTG-767: `tla::the_mechanist_replaces_the_creature_type_of_a_thopter`, still has the Thopter subtype
  - MTG-768: `zen::valakut_resolves_after_the_entering_mountain_leaves`, life 20 vs 17
  - All five are `coverage` Tasks, currently unstarted.

**Hit rate:**

- Whole-file scope is 92 upstream files with 391 tests (XMage 301, Forge 90), every one with a ledger row: 281 tested (71.9%), 59 needs, 51 out of scope. Among in-scope rows, 281 / 340 = 82.6% are tested.
- 71 / 1,838 non-basic catalog cards (3.9%) have a dedicated XMage file. Topic card-subject methods add to this, giving the kickoff's 135 / 1,838 (7.3%) unique cards. The census section above explains why the rate is low: recent sets have few upstream tests, Forge has no per-card suite, and inset-name collisions are filtered.

**Ledger** (`external_scenarios.jsonl`): 529 rows, up from #771's 92.

| Engine | Tested | Needs | Out of scope |
|---|---:|---:|---:|
| XMage | 332 | 55 | 19 |
| Forge | 37 | 28 | 34 |
| Phase | 21 | 3 | 0 |

- Out-of-scope reasons are `multiplayer` or `upstream engine internals` only.
- The diff against origin/main is 33 commits, 50 files, +6,488 / −343.

**Divergences:**

- Five engine bugs, each filed as its own root-cause Task with an ignored, faithful witness: MTG-763, 764, 766, 767 and 768.
- Two places where the CR and rulings win over upstream expectations: Altered Ego `copyXCreature` follows CR 107.3m (6 counters, where XMage gives 3), and Muldrotha's artifact-or-creature choice is made at casting, per Wizards rulings, where XMage defers it.
- Every other upstream scenario agreed with managym, or is recorded as `needs` for an unauthored mechanic or card. Recurring slugs include `morph`, `split-cards`/`fuse`/`splice`, `storm`, `goad`, `madness`, `poison-counters`, `bestow` and `mutate`.
- Delivery size: the diff passes the ~5k-line ceiling, mostly from test lines and ledger rows. Ship-review decides whether to split it (questions.md).

## Deferred findings

From the built concept review at `c8bd886379` (`.lf/scratch/concept-review.page.html`). None blocks the outcome; `ship-review` decides each.

- **Census reports stale rows too (fix here, ~20 lines).** `scripts/external_census.py` only prints upstream methods with no row. Also print, under the same nonzero exit, (a) each `needs` row whose slug is now a catalog card name (`name_key(slug) in faces`) and (b) each XMage/Forge row whose `source_file` or `source_test` is absent at the pin (`java_tests`). Both lists are empty at HEAD (checked: 0 of 63 slugs, 0 of 508 rows). Add cases to `tests/infra/test_external_census.py`.
- **Report and README match the script output.** Lead the PR with the checked 71 / 1,838 (3.9%) dedicated-file cards and label 135 (7.3%) as the kickoff estimate including topic methods; state the 4 dedicated subjects with only out-of-scope rows; state that zero divergences were fixed here (no `managym/src` or `managym/cards/src` change). The `managym/README.md` sample now shows all six script lines (first compress pass).
- **Note:** `optional-draw-replacement`/`draw-replacement`, `player-must-attack`/`goad` and `poison-counters`/`toxic`/`infect` are neighbouring slugs for different rules. Leave them; revisit when one is authored.
- **Delivery:** 47 files, +6,078 / −132 outside scratch, all tests and ledger rows. Recommendation: one PR, since a split would publish a census that fails until the last part lands.
