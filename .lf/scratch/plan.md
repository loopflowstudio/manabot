# Mine XMage, Forge and Phase tests for rules scenarios (MTG-754 / 8cfbd7)

- **Base revision:** `145eab78b01072ed184797bfd0dc5500199b0e67`
- **Wave:** `coverage` (Verification slot 2; replaces deleted MTG-591)
- **External engine pins (checked accessible via `gh api` on 2026-12-04):**
  - **XMage** (`magefree/mage`): `2fa03deedc0950efa2a41563ea01c86823962524`
  - **Forge** (`Card-Forge/forge`): `068513f95dba4820cd02d9c7c96581559f364fda`
  - **Phase** (`phase-rs/phase`): `9afbeabdbb819761a01ea3b4b3267247befe4f8d`
- **Rules authority:** Wizards Comprehensive Rules effective `2026-11-06` (the
  edition `cr_examples_ledger.rs` pins) and Oracle rulings. External suites
  supply scenarios; the Comprehensive Rules decide every expected outcome
  (for example CR 510.1c free damage distribution supersedes older
  blocker-order tests).

## Done when

From `.lf/wave/coverage/GOAL.md` ("Play the intended rules", "Keep one exact
authority") and the brief:

1. `managym/tests/fixtures/external_scenarios.jsonl`, checked by
   `rules::external_scenarios_ledger::external_scenarios_ledger_is_valid`,
   records 60–85 **tested** scenarios mined from XMage, Forge and Phase, with
   every engine represented, started from the mechanics the catalog uses most.
2. Each tested row names a rules test filed in the `cr_NNN_*.rs` module of its
   rule and named for rule and behavior, like its neighbours. When managym
   already tests the scenario, the row names the existing test; several rows
   may name one test.
3. Every real divergence found is either fixed here (cheap, localized
   `managym/src/flow/` fix, no schema/API/catalog churn; listed in the PR body)
   or filed as a `coverage` Task and kept as a faithful failing test carrying
   `#[ignore = "MTG-<n>: <reason>"]`. No scenario is weakened to pass.
4. A wanted scenario blocked by an unmodeled mechanic or unauthored card is a
   `needs` row with kebab-case slugs. No row means "not chosen"; that is not a
   claim of coverage.
5. `managym/README.md` documents the ledger beside the CR example ledger: row
   schema, pinned revisions as tree links, and the commands below.

## Acceptance check

```bash
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  --test rules_tests --test-threads 2
jq -r '[(.rule|split(".")[0]), .engine, .status] | @tsv' \
  managym/tests/fixtures/external_scenarios.jsonl | sort | uniq -c
git grep -n 'ignore = "MTG-' -- managym/tests/rules
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  --test rules_tests --run-ignored only --test-threads 2
```

- `rules_tests` passes whole (`0 failed`), including both ledger guards.
- Every engine has tested rows; the PR body reports counts by rule section in
  catalog-frequency order.
- Each `MTG-` ignore names a filed `coverage` Task and fails under
  `--run-ignored only` for the stated reason.
- `uv run --no-sync python scripts/verify_plan.py run` and
  `cargo fmt --manifest-path managym/Cargo.toml --all -- --check` pass.

## Ledger

One JSON object per line, sorted by `(rule, engine, source_file,
source_test)` with numeric rule order (`rule_number`).

```json
{"engine":"xmage","source_file":"Mage.Tests/src/test/java/org/mage/test/combat/FirstStrikeTest.java","source_test":"firstStrikeLostMidCombat","rule":"702.7c","status":"tested","test":"rules::cr_702_keywords::cr_702_7c_losing_first_strike_after_first_damage_step_skips_regular_damage","summary":"A creature that loses first strike after dealing first-strike damage deals no regular combat damage."}
{"engine":"forge","source_file":"forge-gui-desktop/src/test/java/forge/gamesimulationtests/priority/CastDuringResolutionPriorityTest.java","source_test":"<method name copied from the fetched file>","rule":"608.2g","status":"needs","needs":["storm"],"summary":"Storm copies placed during resolution still hand priority to the active player first."}
```

- `engine` ∈ `xmage | forge | phase`; `(engine, source_file, source_test)`
  unique. Copy `source_test` from the fetched file at the pin, never from
  memory (the guard cannot check it offline).
- `status`: `tested { test }` or `needs { needs }`, the CR ledger's enum
  minus `out-of-scope`. Known bugs live only on the test's `#[ignore]`.
- `summary` describes the rule behavior, not the external card, so a
  scenario-local stand-in never reads as coverage of that card.
- Pins live only in the README section, as links to each tree at the commit.

## Shared mechanisms

- **One ledger-guard helper** (`managym/tests/rules/ledger_guard.rs` or
  similar, not a duplicate basename): `rule_number`, `text_attribute`,
  `is_bug_reason`, `unconditional`, `registered_modules`, `referenced_test`,
  the slug check and the shared `Status` enum move out of
  `cr_examples_ledger.rs` (~120 of its 207 lines). Each guard keeps only its
  row type, ordering and count checks. The bug-ID grammar stays `MTG-<n>`;
  run `lf task sync` before committing an ignore that cites a new Task.
- **Rules tests by rule:** existing modules (`cr_510_combat_damage.rs`,
  `cr_702_keywords.rs`, `cr_603_triggers.rs`, `cr_704_sba.rs`,
  `cr_613_continuous_effects.rs`, `cr_614_replacement.rs`, `cr_601_casting.rs`
  …). Add a `cr_NNN_*.rs` module only for a section with none (for example
  707 copying, 115 targets), mounted in `rules/mod.rs`. 615–616 go in
  `cr_614_replacement.rs`.
- **Before writing a test, read the module where it would live**; point the
  row at an existing test when it already covers the scenario.
- **Stand-ins:** use the catalog card when it exists (Doubling Season, Clone);
  otherwise scenario-local mutations as `cr_614_replacement.rs` does. No
  `managym/cards/src/` additions, no state/schema/observation changes.
- **Cheap-fix bar:** localized single-owner `managym/src/flow/` fix (~≤100
  LOC), no `managym-state`, schema, API or catalog change; otherwise file a
  `coverage` Task (`lf task create --wave coverage`). If a fix moves curated
  outcomes, check `bench_steps`/`bench_search` digests via
  `scripts/engine_budget.py`.

## Catalog mechanic frequency (base `145eab78b0`, all 148 files in `managym/cards/src/`)

| Rank | Family | Usage | Rule sections |
|---|---|---|---|
| 1 | Combat & keywords | 939 keyword uses + BlockRestriction 14, CombatRule 9, Protection 5 | 506–511, 702 |
| 2 | Triggers, LKI, SBAs, priority | 776 `TriggerCondition` uses | 117, 603, 608, 704 |
| 3 | Continuous effects, layers, copy, attachments | 616 `Modification` + 443 `StaticAbility` + EntersAsCopy 9 | 613, 301/303, 707 |
| 4 | Casting, costs, targeting, modes, ward, permissions | TargetClause 210, Modal 64, AdditionalCost 52, OptionalPayment 41, cost changes 37, PlayPermission 34, Ward 25 | 115, 601–602, 700.2 |
| 5 | Replacements & simultaneous entry | 104 `ReplacementEffect` uses | 614–616 |

## Passes (in catalog-frequency order)

Each pass: fetch the listed files at the pin, choose scenarios, check the
target module for existing coverage, write tests or rows, triage divergences
(fix cheap / file Task + ignore), run `rules_tests`. Targets count tested rows.

1. **Shared guard and combat complete** in `9415321ffc`. 18 tested rows (XMage 12, Forge 5, Phase 1), five needs, seven new tests and no engine divergences among the tested scenarios.
2. **Triggers, LKI, SBAs and priority complete** in `4b564176e1`. 18 tested rows (Forge 7, XMage 6, Phase 5), two needs for casting during a library search in untap, ten new tests and five reused card tests. The tested scenarios exposed no engine divergences.
3. **Layers, copying and attachments complete** in `9e1b410cd2`. 16 tested rows (XMage 9, Phase 6, Forge 1), ten new rules tests and three reused card tests. The ledger now has 52 tested rows. All selected scenarios matched the Comprehensive Rules.
4. **Casting, costs and targeting complete** in `2ae3fafadc`. 16 tested rows (XMage 7, Phase 6, Forge 3), seven new rules tests and four reused card tests. The ledger now has 68 tested rows. All selected scenarios matched the Comprehensive Rules.
5. **Replacements and simultaneous entry complete** in `f35474320d`. Added 15 tested rows (XMage 9, Forge 3, Phase 3) and two needs, backed by eight new rules tests and five reused card witnesses. The selected scenarios exposed no engine divergences.

## Final ledger and verification

83 tested rows reference 71 tests. XMage has 43 tested and one needs, Forge
19 tested and five needs, and Phase 21 tested and three needs.

| Family in catalog-frequency order | Tested | Rows by rule section |
|---|---:|---|
| Combat and keywords | 18 | 119 (1), 508 (5), 509 (1), 510 (2), 702 (9) |
| Triggers, LKI, SBAs and priority | 18 | 117 (1), 400 (2), 603 (9), 608 (2), 704 (1), 725 (3) |
| Continuous effects, copying and attachments | 16 | 303 (5), 611 (2), 613 (3), 702 (1), 704 (1), 707 (4) |
| Casting, costs and targeting | 16 | 106 (1), 601 (6), 608 (1), 702 (4), 716 (4) |
| Replacements and simultaneous entry | 15 | 122 (1), 614 (13), 615 (1) |

On source `3ece03cdd2`, the pass-start diff verifier passed in 27.276 seconds
with 351 active rules tests, including both ledger guards, 3 conformance tests
and 40 vector tests. Formatting, strict Clippy on `rules_tests` with
`--no-deps`, the public API snapshot, five card witnesses and five context-doc
tests passed. Dependency-inclusive strict Clippy stopped at seven existing
warnings in `managym-state`.

There are no `MTG-` ignores in the rules suite. The ignored-only run
reproduced the pre-existing deathtouch audit failure and passed the
pre-existing earthbend audit. Neither is a witness in the external ledger.

## Exclusions

- No new cards, definition-ID shifts, Academy fixture churn, `managym-state`
  variants, observation columns or protocol changes.
- No building or running XMage, Forge or Phase; read sources via `gh api` at
  the pins. No network at test time.
- No bulk translation; no multiplayer/Commander-only scenarios.
- `cr_examples.jsonl` keeps its schema; frozen
  `conformance/semantic-kernel-w17-v*/phase-overlap.json` and
  `PHASE_REVISION` in `managym/src/conformance.rs` stay as they are.
- Native `skip_trivial`, constructed positions only, each test < 1s debug.

## Design choices made for review

Taken headless from the concept review's recommendations (2026-12-04,
`.lf/scratch/concept-review.page.html`); each is reversible until shipped.

1. **Statuses `tested`/`needs`; bugs only on `#[ignore]`.** Passed over:
   `fail` + `task` + `why` (+ `repaired`) in rows, which makes every later bug
   fix a second edit and two vocabularies in one directory. "Which fail and
   why" = `git grep 'ignore = "MTG-'` plus `--run-ignored only`.
2. **Tests filed by rule in `cr_NNN_*.rs`, no `external_*` modules or engine
   name prefixes.** Passed over: origin-named modules, which split one rule
   across two homes and cannot express two engines testing one scenario.
3. **One shared guard helper for both ledgers.** Passed over: a mirrored copy.
4. **No `mechanic` field; sort and summarize by rule section.** Passed over:
   a closed five-slug enum and the 3-engines × 5-families quota. (Question 1.)
5. **`MTG-<n>` only; sync before committing an ignore.** Passed over:
   accepting six-hex Loopflow IDs. (Question 3.)
6. **60–85 counts tested rows only.** (Question 4.)
7. **Pins only in the README, as tree links.**
8. **Passes in catalog-frequency order**, combat first, so a cut-short run
   leaves the top family done.

## Review targets

The concept review of the built ledger (`55b15221a8`,
`.lf/scratch/concept-review.page.html`) found every earlier target met: rule-filed
tests, no `mechanic`/`fail`/`task`/`why`/`repaired`/`_REV`, one shared
`ledger_guard.rs`, ignore removal needs no ledger edit, 28 of 71 witnesses
pre-existing, 18 combat rows from three engines, and all 92 `source_test`
names found at the pins. Pass 6 must make these true:

- **One slug per mechanic across both ledgers.** The Phase rows at 509.3a and
  509.3b (`external_scenarios.jsonl` lines 21–22) use `multi-blocking`, so
  `jq -c 'select(.needs|index("multi-blocking")?)|.rule'
  managym/tests/fixtures/{cr_examples,external_scenarios}.jsonl` prints
  702.19b, 509.3a and 509.3b. `optional-draw-replacement` (line 50) stays: the
  engine already has mandatory draw replacement (`ReplacementEffect::DrawInstead`
  in `managym/state/src/card.rs`, used by VOW and HOB cards), so the optional form
  is the missing mechanic, as the review's own caveat allows.
- **The README answers "what does this mechanic unlock".** The external ledger
  section shows that jq query over both fixtures, and its contributor rules say
  to reuse a slug from either ledger before coining one.
- **Position setup has one home.** `combat_priority_setup` and
  `response_priority_setup` live in `managym/tests/support/game.rs` beside
  `five_color_setup`; `flicker_permanent` lives in `managym/tests/support/play.rs`
  beside `cast_card` and `resolve_top`. `rules/mod.rs` holds only module
  declarations, and the twelve callers import from `support`. No behavior change;
  `rules_tests` still passes whole with both ledger guards.

Design choice for review: moving the helpers in this PR (review option 2a).
Passed over: leaving them in `rules/mod.rs` (2b), where card tests cannot reach
them and nobody looking for setup code looks.

## Deferred findings

- **Drop — per-engine pass/fail table printed by the guard.** Can be added
  from the attributes the guard already parses if someone asks.
- **Drop — optional per-row `rev`.** Only needed if a later pass re-pins.
- **Drop — audited-file records with method counts.** Machinery for a
  completeness claim nobody uses.
- **Drop — concept-review notes A–E.** CR 611/615 tests share neighbour
  modules with true-rule names; `Status::OutOfScope` is representable but the
  external guard rejects it with a clear message; seven older witnesses carry
  section-only names; the `MTG-` ignore path is unexercised because no scenario
  diverged; upstream re-pins need no machinery while pins are commits.
- **File Task candidate — CR-ledger `draw-replacement` rows (118.11, 616.2).**
  The engine has mandatory `DrawInstead`, so those rows may wait on their other
  slugs or on a narrower draw-replacement form; re-triaging them is outside this
  ledger.
- **Outside this work — existing audits in `cr_608_resolution.rs`.** Under
  `--run-ignored only`, the deathtouch audit still fails and the earthbend
  audit now passes.

## Docs

- `managym/README.md` (`### External-engine rules scenarios ledger`, lines 583–671):
  written before implementation with the pinned tree links, row schema, guard
  invocation and output, coverage/ignored-witness commands, and contributor
  rules. Settled while writing:
  - `(rule, engine, source_file, source_test)` sorts numerically on `rule` and
    lexically on `engine` (`forge`, `phase`, `xmage`), `source_file`, and
    `source_test`.
  - The guard checks engine representation (each engine has at least one tested
    row) rather than a hardcoded total row count so future scenarios can be
    added without bumping a constant.
  - `tested` rows may reference an existing `cards::<set>::<fn>` test via the
    shared `referenced_test` helper when a card test already covers the
    scenario; new tests for mined scenarios still go in
    `tests/rules/cr_<section>_*.rs`.
  - Pass 5 verified the README examples against the ledger and removed the
    example's fixed skip count.
