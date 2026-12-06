# Close Oracle rulings for HOB and FIN 1-3

## Outcome & demo

Every built card in HOB (193 cards, 553 WotC rulings, 78 zero-ruling cards) and currently built FIN batches 1–3 (156 cards, 615 WotC rulings, 52 zero-ruling cards; union 344 cards, 1,168 rulings, 125 zero-ruling cards) has every WotC Oracle ruling recorded in `managym/tests/fixtures/oracle_rulings.jsonl` as `tested` (pointing to a witness that actually asserts the ruling), `out-of-scope` (with reason), or `needs` (with missing card/mechanic slugs), and every zero-ruling card recorded in `managym/tests/fixtures/oracle_rulings_none.txt`. Any rules divergence exposed by a ruling is verified against the Comprehensive Rules and Oracle text (never against other engines) and either fixed in this branch or tracked with a filed bug Task and `#[ignore = "<id>: <reason>"]` reproducing witness. HOB and FIN are added to `CLOSED_SETS` in `managym/tests/rules/oracle_rulings_ledger.rs`: a set is closed when every *built* card printed in it is audited, which is what the gate checks and what `rulings_census.py --set <set>` reports.

**Headless acceptance check (demo):**

```bash
(cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci \
  --ignore-default-filter --test rules_tests -E 'test(oracle_rulings)' --test-threads 2)
uv run --no-project python scripts/rulings_census.py --set vow --set fra --set hob --set fin
```

Both commands exit 0 with:
- `oracle_rulings_ledger_is_valid` passing with `CLOSED_SETS` including `("fin", 615)` and `("hob", 553)` (both verified against the live census at final sync).
- Live census reporting `missing rulings: 0`, `missing zero-ruling cards: 0`, `stale rows: 0` across `vow`, `fra`, `hob`, `fin`.
- All added/updated witness tests passing in debug via `uv run --no-sync python scripts/verify_plan.py run`.

## Source of truth & affected surfaces

- **Authoritative rules:** Comprehensive Rules + Oracle card text + Scryfall WotC rulings bulk snapshot (`scripts/rulings_census.py`, probed at snapshot `2026-12-06T10:00:32.711+00:00`). Never validate expected outcomes against another engine.
- **Canonical ledger files:**
  - `managym/tests/fixtures/oracle_rulings.jsonl` — sorted by `(card, published_at, ruling_hash)`. Identical `ruling_hash` across cards must share the exact same `summary` and classification (`status`, plus `reason` or `needs` when non-tested; `tested` rows may cite different witnesses).
  - `managym/tests/fixtures/oracle_rulings_none.txt` — sorted catalog keys with zero WotC rulings. Six scoped cards (`lea.forest`, `lea.island`, `lea.mountain`, `lea.plains`, `lea.swamp`, `ody.syncopate`) are already present; 119 remain to add (`73` HOB, `46` FIN).
  - `managym/tests/rules/oracle_rulings_ledger.rs` — offline CI guard (`oracle_rulings_ledger_is_valid`). Add `("fin", 615)` and `("hob", 553)` to `CLOSED_SETS` (alphabetical: `fin`, `fra`, `hob`, `vow`).
  - `managym/README.md#oracle-rulings-ledger` — updated in `write-docs` to list VOW, FRA, HOB, and built FIN cards as closed, include `--set hob --set fin` in the census example, note Commander as an `out-of-scope` reason, and clarify that `CLOSED_SETS` gates built cards (so batches adding cards to a closed set bump the pinned count).
  - `docs/development.md#card-batch-handoff-checks` — updated in `write-docs` so card-batch handoff guidance notes updating `CLOSED_SETS` when adding cards to an already closed set (such as FIN batches 4–7) as well as on upstream ruling changes.
- **Closed-set gate scope decision (FIN):** Pin `("fin", <live census count, 615 at the probe>)`. The gate has no notion of "fully built": it asserts that every card `cards_printed_in(set)` already returns is in the ledger and that the row count matches the pin. FIN 1–3 meets that after this Task. `card-implement` and `card-review` on main already require each card batch to classify its own cards' rulings and pass `rulings_census.py --set <set>`; pinning FIN makes CI enforce that for `MTG-714`, `MTG-710`, `MTG-715` and `MTG-713`, each of which audits its cards and bumps the one count. Leaving FIN ungated would let `MTG-714` (whose checkout predates the ledger) merge unaudited cards that no Task owns.
  - **Fallback at final sync:** if main by then contains built FIN cards outside this Task's audit (a batch merged first without rulings), do not absorb them. Leave `fin` unpinned, list those card keys in the PR summary as owed by their batch Task, and say so plainly in the closure report.
- **Witness test targets:**
  - `managym/cards/tests/cards/hob.rs` (`--test hob`, currently 193 tests) — HOB native cards.
  - `managym/cards/tests/cards/fin.rs` (`--test fin`, currently 239 tests) — FIN 1–3 native cards.
  - `managym/cards/tests/cards/ogw.rs` & `por.rs` (`--test n_r`) — `ogw.wastes` (3 rulings; `wastes_is_a_typeless_basic_land` already exercises Constructed unlimited copies and Limited basic-land station) and `por.wood_elves` (1 ruling).
  - `managym/cards/tests/cards/xln.rs` (`--test s_z`) — `xln.settle_the_wreckage` (4 rulings).
  - `managym/tests/rules/` (`--test rules_tests`) — engine-wide rules witnesses only (not card-specific).
- **Engine/card fix surfaces (conditional on divergences):** If a ruling exposes a real bug in `managym/src/`, `managym/state/`, or `managym/cards/src/{hob,fin,ogw,por,xln}.rs`, fix it directly in-branch (or file a bug Task and add an `#[ignore = "<id>: <reason>"]` witness if the fix requires an independent architectural change). Note that touching engine or card definitions requires checking observability/vocabulary tests, rebuilding the Python extension, and refreshing conformance/Academy receipts in place if hashes or traces move.
- **Absent / error states:**
  - A missing card or ruling fails `scripts/rulings_census.py` (nonzero exit) and, for `CLOSED_SETS`, fails `oracle_rulings_ledger_is_valid`.
  - A `needs` slug that matches a catalog card fails the census as stale; a card cannot appear in both `oracle_rulings.jsonl` and `oracle_rulings_none.txt`.
  - An ignored witness without `#[ignore = "<6-hex-id|MTG-n>: <reason>"]` fails `oracle_rulings_ledger_is_valid`; ignored witnesses are reported separately from active `tested` rows by the census.

## Probe findings (census breakdown)

From live snapshot `2026-12-06T10:00:32.711+00:00` (dumped to `.lf/scratch/hob_fin_missing.jsonl`):
- **Total missing:** 1,168 rows across 219 cards with rulings + 119 missing zero-ruling cards.
  - `hob`: 193 cards (115 with 553 rulings, 78 with none; 5 basics already in `oracle_rulings_none.txt`). Native: 548 rulings (`hob.*`); reprints: `por.wood_elves` (1), `xln.settle_the_wreckage` (4).
  - `fin`: 156 cards (104 with 615 rulings, 52 with none; 5 basics + `ody.syncopate` already in `oracle_rulings_none.txt`). Native: 612 rulings (`fin.*`); reprints: `ogw.wastes` (3).
- **Heavy deduplication:** The 1,168 rows collapse to **362 unique `ruling_hash`es**:
  - **54 rows (15 hashes)** are already classified in `oracle_rulings.jsonl` from VOW/FRA (Flashback x6, copy/modal/excess-damage/free-X=0/token-exile/informational note).
  - **839 additional rows (72 new shared hashes)** are mechanic boilerplate and multi-card shared rulings, most of which already have named witnesses in `managym/tests/fixtures/mechanic_rulings.jsonl` (HOB: 31 tested across Adventure, Amass, Hone, Landfall, Recruit, Storied; FIN: 38 tested + 2 Commander `out-of-scope` across Transforming DFC, Saga creatures/update, Meld, Flashback, Landfall, Town).
  - **275 rows** are new card-specific singletons (133 `hob`, 134 `fin`, 3 `ogw`, 1 `por`, 4 `xln`). Nine more single-row hashes are among the 15 already classified. 54 + 839 + 275 = 1,168.
- **Verified classification traps caught during probes:**
  - `ogw.wastes` (`40226c4b706f`): Limited basic-land station exclusion **is** modeled in `managym::format::limited::Limited` and already tested in `cards::ogw::wastes_is_a_typeless_basic_land` — classify `tested`, not `out-of-scope`.
  - `fin.zodiark_umbral_god` (`41cb1af55e44`), `fin.malboro` (`8bdb670eacfb`), `fin.jecht_reluctant_guardian` (`83b3cf8b3837`): mention turn order, but also state 2-player-testable simultaneous sacrifice / step ordering. Verify each against CR 101.4 instead of blanketing `out-of-scope`.
  - True `out-of-scope` candidates identified so far: Commander color identity (`12e5ee46b9dc` x29, `ca8d9280f6ba` x2), multiplayer player-leaving-the-game (`hob.celebrate_the_mountain_king` `02f6f39b5408`, `hob.dreaded_bat_cloud` `36da569a36cd`), informational note (`9a0874a0f948` x1, already in ledger).

## Boundaries & security

- **Resource limits:** Follow `managym/AGENTS.md`: run Cargo builds sequentially with `CARGO_BUILD_JOBS=2` and nextest with `--test-threads 2`; always validate in debug (`--profile ci`, 5-minute per-test timeout). Run `scripts/rulings_census.py` via `uv run --no-project python` to avoid triggering an accidental full maturin rebuild.
- **No `lf security-review` needed:** Pure rules tests, fixtures, and any local engine/card bug fixes; no auth, secrets, untrusted external ingestion, or outbound user data.

## What goes

- **Deletions:** None planned (unless an engine fix retires dead helper code, in which case delete it in the same commit). Clean up temporary `.lf/scratch/hob_fin_*` files only if desired after `build` (they are untracked scratch).
- **Exclusions:**
  - Unbuilt FIN cards (batches 4–7: `MTG-714`, `MTG-710`, `MTG-715`, `MTG-713`); each batch audits its own cards against the pinned gate.
  - Joining `mechanic_rulings.jsonl` and `oracle_rulings.jsonl` by `ruling_hash`, and storing each ruling once instead of once per carrying card (separate Task `81d2a5`; keep the row schema from main here).
  - Other built sets (`tla` -> `610f86`, `fdn` -> `f90b3f`, remaining sets -> `795ee9`).
  - Existing open CR 117.3c Task `8d3663` (already shipping in `#832`); if any HOB/FIN ruling hits CR 117.3c, reference `8d3663` with an ignored witness rather than duplicating the fix.

## Passes

### Pass 1a: Reprints and established rulings — done
`6b13a26bf2` added 149 rows (115 tested, 34 out-of-scope), including all 54 inherited rows and 8 reprint rulings, and 119 zero-ruling keys. The ledger guard and nine focused witnesses passed. The four-set census (2026-12-06T10:00:32.711+00:00) has no stale rows or missing zero-ruling cards and leaves 1,019 missing rulings in `.lf/scratch/hob_fin_remaining_pass1.jsonl`.

### Pass 1b(i): FIN double-faced rulings — done
`80b7007a6d` backed 203 rows (seven hashes across 27 transforming cards and two meld components) and updated the release-note references. Five focused FIN tests and both ledger guards passed. No rules code changed. The live four-set census leaves 816 missing rulings in `.lf/scratch/hob_fin_remaining_pass2.jsonl`, with no stale rows or missing zero-ruling cards.

### Pass 1b(ii): HOB Adventure rulings — done
`e0af744437` added 204 tested rows (12 hashes across all 17 HOB adventurers), strengthened the shared witnesses against the [HOB release notes](https://magic.wizards.com/en/news/feature/the-hobbit-release-notes) and CR 201.4f/716, and changed no rules code. Nine focused HOB witnesses, both ledger guards, and the mechanic schema test passed. The live four-set census leaves 612 missing rulings in `.lf/scratch/hob_fin_remaining_pass3.jsonl`, with no stale rows or missing zero-ruling cards. Keep both sets unpinned. Broader checks remain deferred.

### Pass 1b(iii): FIN Saga creature rulings — done
`ce892b5010` added 137 tested rows across nine hashes against the [FIN release notes](https://magic.wizards.com/en/news/feature/final-fantasy-release-notes) and CR 715.2–4. Four focused FIN tests, both ledger guards, the mechanic schema test, and targeted formatting passed. Shiva stays while any chapter is pending, including when the final chapter is countered while chapter II remains. No rules code changed. The live four-set census leaves 475 missing rulings in `.lf/scratch/hob_fin_remaining_pass4.jsonl`, with no stale rows or missing zero-ruling cards. Both sets remain unpinned and broader checks remain deferred.

### Pass 1b(iv): HOB Amass and Storied rulings — done
`fd3a3d0871` classified all 138 rows over 12 hashes against the [HOB release notes](https://magic.wizards.com/en/news/feature/the-hobbit-release-notes) and [CR 701.47 and 702.195](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt). The 124 tested rows cover Orc/Goblin coexistence when amassing Goblins, the chosen Army with zero counters, and Storied before the legend rule or zero-toughness death. The 14 Amass Orcs rows need an Orc Army producer/token, and the mechanic ledger now records the same gap. Seven focused HOB tests, both ledger guards, the mechanic schema test, and targeted formatting passed. No rules code changed. The live census leaves 337 rows in `.lf/scratch/hob_fin_remaining_pass5.jsonl`, with no stale rows or missing zero-ruling cards. Both sets remain unpinned. Broader verification is deferred.

### Pass 1b(v): FIN Town and HOB Recruit and Hone — done
`28ab449c6c` added 34 tested rows (16 Town, 10 Recruit, six Hone, two Bard the Bowman) against the [FIN release notes](https://magic.wizards.com/en/news/feature/final-fantasy-release-notes), [HOB release notes](https://magic.wizards.com/en/news/feature/the-hobbit-release-notes) and [CR 305.6, 117.2e, 701.70a and 122.1j](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt). Five focused witnesses, both ledger guards, the mechanic schema test, and formatting passed. No rules code changed. The live census leaves 303 rows (166 FIN, 137 HOB) in `.lf/scratch/hob_fin_remaining_pass6.jsonl`, with no stale rows or missing zero-ruling cards. Both gates remain unpinned and broader checks are deferred.

### Pass 1b(vi): FIN meld and HOB Uneasy Partings — done
`c4af623a53` added 21 tested rows against the FIN and HOB release notes and CR 201.4e, 202.3c, 401.4, 701.42 and 713. The real Uneasy Partings resolution proves both ends and both component orders, with no private order disclosed in the caster's decision, library facts or recent events. Twelve focused witnesses, both ledger guards, the mechanic schema test, and targeted formatting passed. The live four-set census leaves 282 missing rows (146 FIN, 136 HOB) in `.lf/scratch/hob_fin_remaining_pass7.jsonl`, with no stale rows or missing zero-ruling cards. No engine or card definition changes. Both gates remain unpinned and broader checks are deferred.

### Pass 1b(vii-a): Copied and repeated linked exile — done
`682eb04393` classified 13 rows (nine tested, four informational) against the [FIN notes](https://magic.wizards.com/en/news/feature/final-fantasy-release-notes), [HOB notes](https://magic.wizards.com/en/news/feature/the-hobbit-release-notes), and [CR 607.3 and 707.10–b](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt). Gogo keeps both chapter-I exiles linked, and Bifur and Wizard's Staff each cause a fixture pair to sum 1 + 4 without counting an unrelated card. Four focused behavioral tests, three ledger checks, and targeted formatting passed. The live census leaves 269 rows (140 FIN, 129 HOB) in `.lf/scratch/hob_fin_remaining_pass8.jsonl` with zero stale rows or missing zero-ruling cards. Both gates are still unpinned and broader checks are deferred.

### Pass 1b(vii-b): Cast triggers, copied entry, and flicker — done
`d573c239d9` classified 11 rows against the [FIN notes](https://magic.wizards.com/en/news/feature/final-fantasy-release-notes), [HOB notes](https://magic.wizards.com/en/news/feature/the-hobbit-release-notes), and [CR 117.4, 400.7, 506.4, 603.3, and 707.5](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt). Three behavioral tests, three ledger checks, and formatting passed. Gone Fishing leaves the old attacker's record, but the returned object is not an attacker and deals no combat damage. The four-set census leaves 258 rows in `.lf/scratch/hob_fin_remaining_pass9.jsonl` with zero stale rows or missing zero-ruling cards. Both gates remain unpinned and broader verification is deferred.

### Pass 1b(vii-c): Empty-hand discard, X, exile costs, and Ardyn — done
`ff1346dd7e` added 12 tested rows and fixed Ardyn's artifact retention against the [FIN release notes](https://magic.wizards.com/en/news/feature/final-fantasy-release-notes), [HOB release notes](https://magic.wizards.com/en/news/feature/the-hobbit-release-notes), and [CR 202.3e, 205.1a, 205.4b, 305.1–3, and 707.9b–d](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt). The pre-fix witness saw Creature plus Artifact; the repaired token and a Clone of it are both black 5/5 Demon creatures without Artifact. Eight focused behavior tests, three ledger checks, copy observation, three focused state tests, and targeted formatting passed. The live census leaves 246 missing rows (123 per set) in `.lf/scratch/hob_fin_remaining_pass10.jsonl`, with no stale rows or missing zero-ruling cards. Keep both gates unpinned and carry the Ardyn runtime change into Pass 4's extension, receipt, and fixture verification.

### Pass 1b(vii-d): Acquired exile links, Bard, and back-face entry — done
`fdf93a93d1` classified nine rulings against the [HOB notes](https://magic.wizards.com/en/news/feature/the-hobbit-release-notes), [FIN notes](https://magic.wizards.com/en/news/feature/final-fantasy-release-notes) and [CR 111.13, 201.5b, 607.5, 616.1, 701.27 and 712.11](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt). Thranduil's actual activations lose the old link, Bard does not double the resolving copy, and direct back-face entry does not transform. Esper Maduin's apparent failure was an unresolved entry-replacement choice. Seven focused behavioral checks, both ledger guards, and targeted formatting passed without runtime changes. The live census leaves 237 missing rows (119 FIN, 118 HOB) with no stale rows or missing zero-ruling cards. Both gates remain unpinned.

### Pass 1b(vii-e): Simultaneous departures and resource choices — done
`36e941fd1f` classified 23 rows (22 tested, one informational) against the [HOB notes](https://magic.wizards.com/en/news/feature/the-hobbit-release-notes), [FIN notes](https://magic.wizards.com/en/news/feature/final-fantasy-release-notes), and [CR 101.4, 603.3b, 603.10a, 603.12, 608.2e/h, and 614.6](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt). Lake-town draws one or two depending on trigger order, Sephiroth sees the other simultaneous sacrifices, Hades exiles the lethal spell but not the destruction spell, and Bolg gets one targeted trigger from its own sacrifice only. Seventeen focused card tests, both ledger guards, and targeted formatting passed without engine changes. The live census leaves 214 missing rows (108 FIN, 106 HOB), with no stale rows or missing zero-ruling cards. Both gates remain unpinned.

### Pass 1b(vii-f): Ability and spell copies — done
`64e1ebd4a7` classified all 12 Gogo/Cerberus rulings and three joined HOB rulings against the [FIN notes](https://magic.wizards.com/en/news/feature/final-fantasy-release-notes), [HOB notes](https://magic.wizards.com/en/news/feature/the-hobbit-release-notes), and [CR 700.2g and 707.10–c](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt). Focused FIN witnesses, the Oracle ledger guard, and targeted formatting passed without runtime changes. The four-set live census dropped from 214 to 199 missing rows (96 FIN, 103 HOB), with zero stale rows or missing zero-ruling cards. Both closure gates remain unpinned.

### Pass 1b(vii-g): Permanent-copy rulings — done
`076c276915` classified all 18 FIN permanent-copy rulings, Esper Terra IV, and both Fire Crystal cost rulings against the [FIN release notes](https://magic.wizards.com/en/news/feature/final-fantasy-release-notes) and [CR 202.3e, 601.2f, 605.1b, and 707.2–9](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt). Eleven focused behavior tests, the Oracle ledger guard, and formatting passed without runtime changes. The four-set census fell from 199 to 178 missing rows (75 FIN, 103 HOB), with no stale rows or missing zero-ruling cards. Both gates remain unpinned. Gift hash `4685de60e3fd` remains open for HOB, and the native extension and receipts remain deferred to Pass 4.

### Pass 2: Remaining HOB singletons & HOB closed-set gate
1. **Casting and cost slice done.** `d619c56255` classified 23 HOB rulings with nine focused witnesses and took the census from 178 to 155 missing. No runtime changes.
   **Gift, targeting, and Staff slice done.** `82636aa5ed` classified all 11 planned HOB rulings against the [HOB release notes](https://magic.wizards.com/en/news/feature/the-hobbit-release-notes) and [CR 115.3, 603.3d, 608.2b, 614, 702.174, and 707.10](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt). Six focused witnesses, the ledger guard, and formatting passed. Fork moved the promised Treasure to the wrong seat ([1, 0] instead of [0, 1]); the witness is ignored under local child Task `3acdbe` (Linear sync blocked by client/server protocol mismatch). The separate battlefield Clone witness passes. The live four-set census has 144 missing rows (69 HOB, 75 FIN), one ignored, no stale rows, and no missing zero-ruling cards. No runtime changes. Both gates remain unpinned and the native extension and receipt checks remain deferred to Pass 4.
   **Bard and Celebrate slice done.** `c2feb52abc` classified all ten rulings against the [HOB notes](https://magic.wizards.com/en/news/feature/the-hobbit-release-notes) and [CR 111.7–8, 122.2, 400.7, 603.7, 610.3 and 614.5](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt). Eight focused witnesses, the Oracle ledger guard, and targeted formatting passed. Anthem's immediate return saves a Soldier with lethal damage. The live census dropped from 144 to 134 missing (59 HOB, 75 FIN), with no stale rows or missing zero-ruling cards. No runtime edits or new divergences. Both gates remain unpinned and extension and receipt checks stay deferred to Pass 4.
   **Power, toughness, and Azog slice done.** `a46e4f005a` classified all eight rulings against the [HOB notes](https://magic.wizards.com/en/news/feature/the-hobbit-release-notes) and [CR 115.6, 514.2, 608.2h, 613.4b–c, 613.7, 701.47 and 704.5g](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt). Five focused witnesses, the Oracle ledger guard, and formatting passed. Azog does not add Goblin to an Army when no target is chosen, which distinguishes no amass from amass zero. The live census fell from 134 to 126 missing (51 HOB, 75 FIN), with no stale rows or missing zero-ruling cards. No runtime changes. Both gates remain unpinned, and extension and receipt checks stay deferred to Pass 4.
   **Exile-play slice done.** `d4cc29b0ca` classified all seven Gandalf, Inside Information, and Decree rulings against the [HOB notes](https://magic.wizards.com/en/news/feature/the-hobbit-release-notes) and [CR 107.3b, 117.1a, 118.8–9, 305.1–3, 601.2 and 601.3](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt). Seven focused card tests, the Oracle ledger guard, and formatting passed without runtime changes. The live census fell from 126 to 119 missing (44 HOB, 75 FIN), with no stale rows or missing zero-ruling cards. Both gates remain unpinned and broader checks are deferred.
   **Combat timing slice done.** `5d50c0ab29` classified all eight planned HOB rulings against the [HOB notes](https://magic.wizards.com/en/news/feature/the-hobbit-release-notes) and [CR 506.4a, 508.1c/m, 508.2a, 603.4 and 608.2a](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt). Six focused card tests, the Oracle ledger guard, and formatting passed without runtime changes. Wargling took an 11-power attack to 12 without arming the Were-Worm, the Rabbit rechecked power at resolution, and the Company dealt damage after both other Wolves left. The four-set live census fell from 119 to 111 missing (36 HOB, 75 FIN), with no stale rows or missing zero-ruling cards. Both gates remain unpinned and broader checks remain deferred.
   **Characteristics, duration, and mana-value slice done.** `463d211095` classified all eight planned HOB rulings against the [HOB release notes](https://magic.wizards.com/en/news/feature/the-hobbit-release-notes) and [CR 202.3e, 205.1a, 208.2a, 604.3, 611.2a/e, and 514.2](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt). Part in Friendship measures the revealed card in the library, not in hand. Seven focused tests, the Oracle ledger guard, and formatting passed without runtime changes. The live census fell from 111 to 103 missing (28 HOB, 75 FIN) with no stale rows or missing zero-ruling cards. Both gates remain unpinned and broader checks remain deferred.
   **Trigger timing, frequency, and choice slice done.** `4385b471d9` classified all eight planned HOB rulings against the [HOB release notes](https://magic.wizards.com/en/news/feature/the-hobbit-release-notes) and [CR 115.3, 117.2e, 121.2, 603.3c/603.5, and 700.2b](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt). Draws and casts before entry still counted, Belladonna's later triggers resolved without effect, and Gollum's exhausted trigger left only the cast spell on the stack. Seven focused tests, the Oracle guard, and formatting passed without runtime changes. The four-set live census fell from 103 to 95 missing (20 HOB, 75 FIN), with no stale rows or missing zero-ruling cards. Both gates remain unpinned and broader checks remain deferred.
   **Choice and visibility slice done.** Classified all eight rulings (An Unexpected Party, Elven Passage, Riddles in the Dark, Troop of Ponies) with four extended witnesses plus the `cr_205_3e` creature-type test; no runtime changes. Live census HOB 20→12 missing (FIN 75 unchanged). Both gates remain unpinned.
   **Next slice:** Audit the remaining 12 HOB rulings listed by `uv run --no-project python scripts/rulings_census.py --set hob` (Dain, Eagles' Rescue, Elvenking's Harper, Gollum the Abandoned, Great Gilded Boat, Key to the Side Door, Last Light of Durin's Day, Supper for Spiders, Thranduil's Company, Woodland Weavemaster, …), then pin HOB in `CLOSED_SETS`.
2. Reuse existing `cards::hob::*` tests only where they genuinely assert the ruling; add/extend focused tests in `managym/cards/tests/cards/hob.rs` (keeping `cards()` order) for every uncovered ruling.
3. Fix any HOB card/engine divergences (or file bug Task + ignored witness).
4. Add `("hob", 553)` to `CLOSED_SETS` in `managym/tests/rules/oracle_rulings_ledger.rs` (using the live census count) and name HOB as closed in `managym/README.md#oracle-rulings-ledger`.
5. Run `oracle_rulings_ledger_is_valid`, `--test hob --test n_r --test s_z`, and `uv run --no-project python scripts/rulings_census.py --set hob` -> 0 missing, 0 stale.

### Pass 3: Remaining FIN 1–3 singletons
1. Audit all remaining `fin.*` singleton rulings (134 new FIN singletons minus Pass 1) against CR and Oracle text.
2. Reuse existing `cards::fin::*` tests only where they genuinely assert the ruling; add/extend focused tests in `managym/cards/tests/cards/fin.rs` (keeping `cards()` order) for every uncovered ruling.
3. Fix any FIN card/engine divergences (or file bug Task + ignored witness).
4. Sync with main, re-run the live `--set fin` census, and add `("fin", <count>)` to `CLOSED_SETS` plus the README sentence (or take the fallback above if another batch merged unaudited FIN cards).
5. Run `oracle_rulings_ledger_is_valid`, `--test fin --test n_r`, and `uv run --no-project python scripts/rulings_census.py --set fin` -> 0 missing, 0 stale.

### Pass 4: Verification, receipt refresh (if needed), and closure report
1. Re-run fresh live census across all four audited sets:
   `uv run --no-project python scripts/rulings_census.py --set vow --set fra --set hob --set fin`
   Confirm 0 missing rulings, 0 missing zero-ruling cards, 0 stale rows, and exact `CLOSED_SETS` counts.
2. If any engine (`managym/src/`, `managym/state/`) or card definition (`managym/cards/src/`) changed:
   - Rebuild the native extension from `managym/` and install atomically.
   - Run observability/vocabulary checks and refresh conformance receipts (`./scripts/record-conformance`) and Academy fixtures (`uv run --extra dev python scripts/refresh_academy_fixtures.py`) in place if digests or traces changed.
3. Run `uv run --no-sync python scripts/verify_plan.py run`, `uv run --no-project python scripts/card_tests.py`, `cargo fmt --all -- --check`, and `cargo clippy --all-targets --all-features -- -D warnings`.
4. Compile the per-set counts table (built cards, WotC rulings, active tested, ignored witnesses, needs, out-of-scope, snapshot timestamp) and list every fixed or filed divergence for the PR summary.

## Review targets

Built review at `ba4a2f1603` (2026-12-06). Census is clean and both sets are pinned, but FIN was pinned over `needs` rows whose stated gap is false. Each target is checkable with `uv run --no-project python scripts/rulings_census.py --set fin` plus the named witness.

1. **Reclassify seven FIN `needs` rows the catalog can stage today.** For each, add or extend a witness in `managym/cards/tests/cards/fin.rs`, verify the expected outcome against CR and Oracle text, and move the row to `tested` (fix a divergence in-branch or file it with an `#[ignore = "<id>: <reason>"]` witness). Keep `needs` only with a reason that survives a grep of `managym/cards/src/`.
   - `fin.summon_bahamut 5692bceaf294` (X counts 0 for mana value): `m21.wildwood_scourge` is {X}{G} and already cast in this file; Mega Flare counts it as 1.
   - `fin.kuja_genome_sorcerer 5bd93f4cb50f` (assignment split before doubling): give Kuja or a Kuja Wizard token trample with `tmp.overrun` against a blocker.
   - `fin.kuja_genome_sorcerer c8065865a898` (doubled damage keeps its source): Kuja's own Wizard tokens are non-Kuja Wizard sources (`trance_kuja_doubles_wizard_damage_to_players` already doubles a token ping).
   - `fin.kuja_genome_sorcerer e4b1da5da2cd` (damaged player orders prevention vs doubling): prevention exists in `fdn`, `usg` and `hob`; use one that prevents a fixed amount or all, in both orders if the engine offers the choice.
   - `fin.dion_bahamuts_dominant a19dad3fe870` (flying without Knight): `Modification::SetCreatureTypes` is on built cards, or use a fixture modifier as other witnesses here do.
   - `fin.emet_selch_unsundered 329836653f36` (discard under Hades still counts as a discard): `TriggerCondition::Discards` is on built `fra` and `vow` cards.
   - `fin.clive_ifrits_dominant 7b8d69d51196` (your Aura on an opponent's permanent counts toward devotion): `roe.splinter_twin` is a red Aura.
2. **Run Pass 4.** The branch changed `managym/state/src/effect.rs`, `record_vocabulary.rs` and Ardyn's definition: rebuild the extension, refresh receipts and Academy fixtures if they move, run `verify_plan.py run`, `card_tests.py`, fmt and clippy, then write the closure counts table and divergence list (Ardyn fixed; Gift spell-copy `3acdbe` ignored).

The seven `clives-hideaway` rows and `job-select` are true gaps and stay.

**Review target 1 done (`61968cff30`).** All seven rows are `tested` (new witnesses in fin.rs). It exposed a real divergence, fixed in the same commit: Dion's flying static covered only Knights, so he lost his own flying after losing the type; it now has `This` plus `other_you_control(Knight)` scopes. Census: 2160 tested, 1 ignored, 26 needs, 47 out-of-scope, 0 missing/stale; ledger guard and all 292 fin tests pass. **Next: Pass 4 only** (extension rebuild; Dion's definition changed so refresh Academy fixtures and re-record receipts if they move; verify_plan.py run; card_tests.py; clippy; closure report). The prevention-order witness uses a permanent's controller (Daunting Defender), not a damaged player; no built card prevents damage to a player.

## Deferred findings

- **One ruling is stored once per carrying card** (concept review, 2026-12-06). After this Task the ledger is ~2,234 rows over ~700 rulings, with the same summary and classification repeated per card and policed by `same_classification` (Rust) and `ledger()` (Python). 43 of 46 shared tested hashes on main cite a single witness. A ruling table keyed by hash plus card→hash membership removes both guards. Belongs to `81d2a5`; recommend widening it and running it before `610f86`, `f90b3f` and `795ee9` add more rows. Estimated ~300 lines across guard, census and tests plus a mechanical fixture rewrite.
- **CR 205.1a subtype survival is written twice** (built review, 2026-12-06): `CopyException::SetTypes` in `managym/state/src/effect.rs` and `Modification::SetTypes` in `managym/src/flow/layers.rs` share only the subtype predicates. A shared "which subtypes survive" function is ~20 lines.
- **`needs` slugs are checked only against card keys**, so a false gap passes the census. Review is the only guard; consider with `81d2a5`.
- **Delete `.lf/scratch` before landing** (70 pass files).
- **The pinned count only catches deleted rows offline.** New WotC rulings on closed sets are found only by the live census, which CI does not run. Note, no change proposed.

### Pass 3a: FIN illegal-target slice — done
Added tests `an_illegal_target_cancels_the_whole_fin_spell_or_ability`, `light_of_judgment_targets_a_creature_with_no_equipment`, `sandworm_lets_the_controller_search_even_when_the_land_survives` and 11 tested rows (Aerith, Choco-Comet, Ignis 04903, Light x3, Sandworm x2, Sephiroth's Intervention, Y'shtola x2). Census fin: 75 → 64 missing. Ledger guard passes; no runtime changes. Helper: `.lf/scratch/add_rows.py <rows.json>` appends sorted rows (keys card, ruling_hash, test, summary; status/reason for non-tested). Run tests with `cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter -p managym-cards --test fin -E 'test(name)'` (no `timeout` on macOS).
**Next slice (64 missing):** 12 Clive hideaway/devotion rows (Clive's Hideaway unbuilt? check `fin.clive_ifrits_dominant` witnesses at fin.rs ~6743), "checks at trigger and resolution" rows (Emet-Selch, Exdeath, Fang/Vanille, Serah, Sidequest x3 Card Collection/Hunt the Mark/Raise a Chocobo), reflexive triggers (Eden, Prishe, Gilgamesh x2), Kuja x3, Summon sagas (Bahamut x3, Ramuh, G.F. Ifrit, Primal Odin, Titan, Emperor), Ultima x2, Esper Origins x5 finality, remaining singles (Balthier, Blitzball, Cargo Ship, Clash, Dion x2, Joshua, Pupu x2, Sazh, Serah, Suplex, Venat, Vincent, Vivi, Yshtola x2 more, Zenos).

### Pass 3b: Clive rows — done
12 Clive rows (4 tested via existing clive_* tests; 7 `needs: clives-hideaway`; 1 `needs: red-aura-or-siege`). Census fin 64 → 52. add_rows.py now supports `status: needs` with `needs: [slugs]`. Remaining 52: checks-at-trigger-and-resolution (Emet-Selch, Exdeath, Fang/Vanille, Serah, Sidequest x3), reflexive (Eden, Prishe, Gilgamesh x2), Kuja x3, Summon sagas, Ultima x2, Esper Origins x5, singles.

### Pass 3c/3d: trigger+resolution recheck — done
Tests `fin_intervening_if_triggers_recheck_their_condition_on_resolution` and `fin_graveyard_and_meld_triggers_recheck_their_condition_on_resolution` (7 rows). FIN missing 45. Next: reflexive (Eden, Prishe, Gilgamesh x2), Kuja x3, sagas, Ultima x2, Esper Origins x5, singles; then add ("fin", 615) to CLOSED_SETS.

**Pass 4 done (2026-12-06).** Extension rebuilt and installed; Academy fixtures (f4721fc4e7) and conformance receipts re-recorded. `verify_plan.py run` passes (after fixing the `managym::rules_tests` JUnit key for the Oracle ledger check and the HOB Recruit witness broken by the merged CR 117.3c priority change); card_tests and fmt pass. Local clippy 0.1.98 fails only in untouched state/src/ability.rs and card.rs (size/`not` lints), left to CI. Census (vow/fra/hob/fin, snapshot 2026-12-06T10:00:32.711+00:00): 890 cards, 2234 rulings; 2160 tested, 1 ignored, 26 needs, 47 out-of-scope; 0 missing/stale. HOB 193 cards/553: 532 tested, 1 ignored, 14 needs, 6 oos. FIN 156/615: 573 tested, 0 ignored, 8 needs, 34 oos. Divergences: Ardyn fixed; Dion flying fixed; Gift spell copy 3acdbe ignored.
