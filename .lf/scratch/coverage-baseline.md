# MTG-605 full-catalog ability coverage baseline

The first debug sweep used seed 24301 and capped each game at 128 chosen
commands. Both seats kept their opening hands. Each case placed its target
card in hand and five basics onto that player's battlefield. The opposing
deck contained only basic lands.

```sh
cargo run --locked --manifest-path managym/Cargo.toml --bin semantic_conformance -- \
  coverage --sets all --seed 24301 --max-commands 128 \
  --report target/semantic-conformance/ability-coverage.json \
  --failure-dir target/semantic-conformance/coverage-failures
```

The sweep played **1,795 games and 170,453 chosen commands** in **1,076.30 s**
on Apple Silicon. Peak RSS was **51.56 MiB** (54,067,200 bytes, macOS
`/usr/bin/time -l`). The report covered 1,795 front faces, 66 back faces and
2 meld results. There were **zero engine failures**.

| Ability kind | Resolved | Stacked only | Never reached | Applied | Never applied | Listed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Triggered | 604 | 1 | 528 | 0 | 0 | 0 |
| Activated | 250 | 4 | 284 | 0 | 0 | 0 |
| Spell | 213 | 1 | 237 | 0 | 0 | 0 |
| Mana | 8 | 0 | 29 | 0 | 0 | 0 |
| Triggered mana | 0 | 0 | 2 | 0 | 0 | 0 |
| Adventure | 7 | 0 | 11 | 0 | 0 | 0 |
| Omen | 6 | 0 | 7 | 0 | 0 | 0 |
| Prepared | 38 | 0 | 11 | 0 | 0 | 0 |
| Replacement | 0 | 0 | 0 | 118 | 82 | 0 |
| Static | 6 | 0 | 0 | 2 | 0 | 469 |
| Keyword | 0 | 0 | 0 | 0 | 0 | 625 |
| **Total** | **1,132** | **6** | **1,109** | **120** | **82** | **1,094** |

Of the 2,247 rows rated by resolution in the baseline, **50.38%** resolved
at least once. Triggered, activated and spell programs account for 1,049 of
the 1,109 unreached rows. The six stacked-only samples were Bloodtithe
Harvester, Fanatical Firebrand, Goblin Firebomb, Heartfire Immolator, Recoup
and Koh, the Face Stealer. The largest gap is getting programs onto the stack.
Pass 2 can start with opposing creatures and cards in graveyards, then compare
reach and completions under the same seed and decision cap.

The sweep began on the first working build. The committed code also checks
zone-list and slot counts in both directions, preserves mana provenance across
payment, and reports printed static prevention and entry replacements that
never applied. The sweep exposed two meld rows with blank catalog keys. The
report now uses their unique registered names. The table preserves the original
measurement. A second 128-command run on the final code remains unmeasured.

Resolution counts come from the existing frame completion boundaries.
A game-ending instruction can end rules processing before its enclosing
frame reaches that boundary.

## Verification

- The final build completed two full-catalog runs at one chosen command per
  game. All 1,863 definition and face pairs were unique. The reports matched
  after removing `elapsed_ms` (1.58 s and 0.89 s wall time).
- The diff verifier passed against `453df40d81` in **272.470 s** with a
  rebuilt debug Python extension. All 14 frozen traces and all 22 semantic
  conformance tests passed. The directed Rust checks exercised panic,
  invariant, watchdog and intervening-if behavior, hand and graveyard edits,
  and the meld inventory.
- The existing fuzz command completed six cases and 384 commands. All 20
  forced-decision and public-API checks passed in 3.19 s. Release digests
  remain in Pass 4.
