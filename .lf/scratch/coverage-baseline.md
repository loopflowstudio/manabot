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

## Pass 2 with creature, spell and graveyard targets

The player testing the card starts with two basics of each color. The
opponent starts with a Forest, Gray Ogre and Wall of Stone on the
battlefield and Giant Growth in hand. Each graveyard starts with a creature,
Divination and Unsummon. The policy and the per-game cap stayed the same.

At seed 24301 and a cap of 128, the five-card sample went from one resolved
program to five. Banishing Light, Counterspell, Recoup and Zombify joined
Lightning Bolt. The old and new builds played 606 and 477 commands,
respectively, with zero failures. The new debug executable took 2.91 s at
47.28 MiB peak RSS. The games run serially and the previous full sweep peaked
at 51.56 MiB, so the local retry is expected to use under 100 MiB.

### Four-set comparison

Both debug builds ran `coverage --sets fdn,jou,lea,ody --seed 24301
--max-commands 128 --case-timeout-ms 30000`. JOU, LEA and ODY contain the
five-card sample, and FDN adds 145 front faces with triggered, activated and
spell programs. Both reports contain the same 184 front faces in the same
order and the same 325 ability coordinates. The builds use different catalog
revisions, so their measured difference includes the intervening sync.

| Ability kind | Resolved before | Resolved after | Never reached before | Never reached after |
| --- | ---: | ---: | ---: | ---: |
| Triggered | 48 | 60 | 61 | 49 |
| Activated | 20 | 19 | 16 | 17 |
| Spell | 18 | 36 | 22 | 4 |
| Mana | 6 | 6 | 3 | 3 |
| **Total** | **92** | **121** | **102** | **73** |

The resolution rate rose from **47.42% to 62.37%** across the 194 rated rows.
Thirty-four rows gained a resolution and five lost one. Both runs had zero
failures and zero stacked-only rows. The original starts played 16,109
commands in 366.32 s at 50.25 MiB peak RSS. The enriched starts played 16,398
commands in 351.28 s at 53.02 MiB peak RSS. The paired reports are
`previous-four-sets.json` and `enriched-four-sets.json` under
`target/semantic-conformance/pass2/`.

### Full-catalog attempts

The first full run stopped after 590.44 s at 48.22 MiB peak RSS. Its 5 s
watchdog retained the 96th command in a Garruk, Curse Breaker case. The
receipt names game seed `3192351909986811421` and choice seed
`4970054928319282966`. Replay completed the run in 0.44 s and reported that
the hang no longer reproduced. The retry uses a 30 s watchdog with the same
seed and command cap. The initial receipt is at
`target/semantic-conformance/pass2/failures/case-0655-game-3192351909986811421-choice-4970054928319282966.json`.

The 30 s retry stopped at case 928 after 1,388.54 s and used 57.42 MiB peak
RSS. Its watchdog stopped on Krenko, Mob Boss's activation at step 125
(zero-based). Replay reproduced the same failure, action tape and checkpoint
in 206.56 s on `ec1172c34c`, with game seed `13732473917971466846` and choice
seed `1608331648875610703`. Neither sweep reached report generation.

```sh
cargo run --locked --manifest-path managym/Cargo.toml --bin semantic_conformance -- \
  replay target/semantic-conformance/pass2/retry-failures/case-0928-game-13732473917971466846-choice-1608331648875610703.json
```

The Krenko replay consumed 88.58 CPU seconds. A one-second sample repeatedly
showed `perform_turn_based_actions` rebuilding the layer board through
`characteristics` while collecting events. Inspect the per-permanent Saga
lore scan in `managym/src/flow/tick.rs` during triage. The profile is
`target/semantic-conformance/pass2/krenko-replay.sample`.

### Verification

The diff verifier passed against `1ce63ea612` in 1,489.303 s. It passed all
22 semantic conformance tests (including all 14 frozen traces), 307 rules
tests, 2,412 card tests, 40 vector tests and 234 Python tests. Rust formatting
and the focused CLI checks also passed. Verification overlapped the retry
on the shared host, so the measured wall times include scheduling delays.
