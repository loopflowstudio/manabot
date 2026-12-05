# MTG-605 full-catalog ability coverage baseline

## Pass 6 process CPU budget

Commit `cb4ca534a7` measures process CPU time on Unix and retains wall time
elsewhere. It checks coverage counts against rated printed rows. Generated
ward and vanishing triggers count at their printed static slot. A permanent
spell with no spell program does not produce a spell ability count.

The Pass 5 wall-clock receipt replayed all 123 actions and printed
`no longer times out (slowest step 122 (24265.70 ms CPU))`. The full
128-command Krenko case at the same seed hit a **process CPU timeout at
step 125** when activating permanent 14, Krenko, Mob Boss. It used
128.35 s user and 1.74 s system CPU over 270.26 s wall time, at 83.78 MiB
peak RSS. This is a later activation than the attacker-decline step that
ended Pass 5. The new receipt replay reported `reproduced timeout at step
123 (30031.39 ms CPU)` while declining attacker 805. The case still exceeds
the default CPU budget. [MTG-765](loopflow://manabot/task/MTG-765) records
both steps, the retained seeds and the debug replay commands.

```sh
result=target/semantic-conformance/pass6
cargo run --locked --manifest-path managym/Cargo.toml --bin semantic_conformance -- \
  coverage --cards m13.krenko_mob_boss --seed 24301 --max-commands 128 \
  --case-timeout-ms 30000 --report "$result/krenko.json" \
  --failure-dir "$result/krenko-failures"
cargo run --locked --manifest-path managym/Cargo.toml --bin semantic_conformance -- \
  replay "$result/krenko-failures/m13.krenko_mob_boss-game-11910297013155828095-choice-4748454771429313168.json"
```

The debug sweep keeps one game live. Prior sweeps and the isolated Krenko
case project under 128 MiB peak RSS for the serial all-catalog run. The
measurement host reported 40 GiB unused before the sweep.

Fourteen focused engine checks passed in 1.646 s (161.95 s including
build). They covered the injected timeout and starvation controls, tape
replay, partial report continuation keys, phantom rows and keyword
attribution. Rust formatting and `git diff --check` passed.

## Pass 5 key-seeded measurement

Commit `d268f4901a` ran the catalog at seed 24301 with a 128-command cap
and the 30-second watchdog. Both runs used the locked debug executable.

```sh
cargo run --locked --manifest-path managym/Cargo.toml --bin semantic_conformance -- \
  coverage --sets all --seed 24301 --max-commands 128 \
  --report target/semantic-conformance/pass5/ability-coverage.json \
  --failure-dir target/semantic-conformance/pass5/failures
```

The all-catalog run returned **928 cases and 86,535 commands** before the
watchdog stopped on Krenko, Mob Boss. It took **989.07 s** at **71.73 MiB**
peak RSS. The report contains the returned cases and
`"stopped_at": "m13.krenko_mob_boss"`. A second invocation selected just
the **914 untouched catalog keys** from the same inventory with
`--cards "$(cat target/semantic-conformance/pass5/remaining-cards.txt)"`.
It returned **84,301 commands with zero failures** in **749.26 s** at
**54.41 MiB** peak RSS. The report is
`target/semantic-conformance/pass5/remaining-coverage.json`.

The two reports cover **1,842 returned cases and 170,836 commands**.
Their union has 1,842 front faces and 66 back faces. The Krenko timeout
is recorded separately. The two keyless meld results remain unmeasured.
These totals supersede the positional-seed rate for the measured cards.
They include the new static ratings and each face's own case.

| Ability kind | Resolved | Stacked only | Never reached | Applied | Never applied | Listed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Triggered | 699 | 2 | 463 | 0 | 0 | 0 |
| Activated | 268 | 1 | 287 | 0 | 0 | 0 |
| Spell | 389 | 0 | 65 | 0 | 0 | 0 |
| Mana | 5 | 0 | 33 | 0 | 0 | 0 |
| Triggered mana | 0 | 0 | 2 | 0 | 0 | 0 |
| Adventure | 6 | 0 | 12 | 0 | 0 | 0 |
| Omen | 7 | 0 | 6 | 0 | 0 | 0 |
| Prepared | 42 | 0 | 7 | 0 | 0 | 0 |
| Replacement | 0 | 0 | 0 | 131 | 76 | 0 |
| Static | 5 | 0 | 28 | 3 | 8 | 448 |
| Keyword | 0 | 0 | 0 | 0 | 0 | 645 |
| **Total** | **1,421** | **3** | **903** | **134** | **84** | **1,093** |

**1,421 of 2,327** resolution-rated rows (**61.07%**) resolved at
least once. The stacked-only rows are Fanatical Firebrand's activation
and the triggers on Felidar Sovereign and Lantern of the Lost.

### Retained timeout

Krenko's case stopped at chosen step **122** (zero-based) while declining
attacker 1574. The game seed was `11910297013155828095` and the choice seed
was `4748454771429313168`. Replay hit the 30-second limit at step **115**
on the same seeds. The different step caused replay to report drift.
It took 110.93 s wall time and 15.93 s user CPU on the shared host.
A sample during an earlier token batch in that replay found repeated
`layer_board` debug validation in `check_triggers_for_event`. Profiling
the final attacker-decline step remains open in [MTG-765](loopflow://manabot/task/MTG-765).

```sh
cargo run --locked --manifest-path managym/Cargo.toml --bin semantic_conformance -- \
  replay target/semantic-conformance/pass5/failures/m13.krenko_mob_boss-game-11910297013155828095-choice-4748454771429313168.json
```

The receipt, sample, replay log and both sweep logs are under
`target/semantic-conformance/pass5/`.

### Verification

- Two `coverage --sets jou` runs at 128 commands matched after dropping
  `elapsed_ms`. Both returned four cases and 300 commands with zero
  failures and `resolved 4/6 rated`. The Dictate of Kruphix row matched
  across both runs, the all-catalog partial report, and
  `coverage --cards jou.dictate_of_kruphix`.
- Eleven focused engine checks passed in 1.494 s (207.02 s with build).
  They exercised watchdog subprocesses, partial report and failure replay,
  unused statics, copied attached activations and granted damage prevention.
  The native `fuzz` CLI smoke returned six cases and 384 commands. The archived
  Garruk v3 receipt parsed and reported that its old timeout did not reproduce.
- `uv run --no-sync python scripts/verify_plan.py run --base a570145c2c98b17b4ee6838b71dae435d57660f9`
  passed in **1,360.525 s** on `d268f4901a`. It passed 3 catalog, 351 rules,
  23 semantic conformance (including all 14 frozen traces), 2,412 card,
  40 vector and 234 Python checks. Two pre-existing rules tests were skipped.
- Rust formatting, `actionlint .github/workflows/ci.yml`, and
  `git diff --check` passed. The release Engine Budget comparison is left to CI.

## Earlier measurements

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

## Pass 3 catalog triage

The Saga-only change still reproduced Krenko's timeout at step 125 with the
same action tape and checkpoint. Two samples found the same repeated full
layer validation in attacker eligibility and in the permanent rows of viewer
observations. Commit `2e01418034` shares one layer read for the precombat
lore scan and holds an immutable `BoardScan` across each of the other scans.

The retained Krenko replay completed and reported that the timeout no longer
reproduced. It took 46.84 s wall time and 19.13 s CPU at 56.97 MiB peak RSS.
The Saga-only build took 228.70 s wall time and 73.64 s CPU before its
watchdog fired. The pass 2 build took 206.56 s wall time and 88.58 s CPU
before the same timeout. These are whole-case measurements on a shared host.
The replay logs and both samples are in `target/semantic-conformance/pass3/`.

### Completed full-catalog sweep

```sh
cargo run --locked --manifest-path managym/Cargo.toml --bin semantic_conformance -- \
  coverage --sets all --seed 24301 --max-commands 128 --case-timeout-ms 30000 \
  --report target/semantic-conformance/pass3/ability-coverage.json \
  --failure-dir target/semantic-conformance/pass3/failures
```

The enriched starts played **1,843 games and 169,765 commands** in
**1,355.57 s** at **59.73 MiB** peak RSS. The report has 1,843 front faces,
66 back faces and 2 meld results. There were **zero failures** and no new
receipts. Krenko's activation stacked and resolved 12 times in its case.

| Ability kind | Resolved | Stacked only | Never reached | Applied | Never applied | Listed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Triggered | 710 | 1 | 455 | 0 | 0 | 0 |
| Activated | 275 | 1 | 281 | 0 | 0 | 0 |
| Spell | 389 | 0 | 65 | 0 | 0 | 0 |
| Mana | 9 | 0 | 29 | 0 | 0 | 0 |
| Triggered mana | 1 | 0 | 1 | 0 | 0 | 0 |
| Adventure | 11 | 0 | 7 | 0 | 0 | 0 |
| Omen | 3 | 0 | 10 | 0 | 0 | 0 |
| Prepared | 38 | 0 | 11 | 0 | 0 | 0 |
| Replacement | 0 | 0 | 0 | 130 | 77 | 0 |
| Static | 8 | 0 | 0 | 3 | 6 | 475 |
| Keyword | 0 | 0 | 0 | 0 | 0 | 652 |
| **Total** | **1,444** | **2** | **859** | **133** | **83** | **1,127** |

Of 2,305 resolution-rated ability rows, **62.65%** resolved at least once.
Felidar Sovereign's trigger and Giant's Boulder's second activation were
the two stacked-only rows.
The first baseline's 50.38% used an earlier catalog and the original starts.
The four-set run above supplies the paired start comparison.

### Verification

- `cargo fmt --manifest-path managym/Cargo.toml --all -- --check` passed.
- `uv run --no-sync python scripts/verify_plan.py run --base fffc43b9af717ae047abdc06a89ac04778147a21`
  passed in 1,207.128 s. The receipt covers 3 catalog conformance tests,
  307 rules tests, 2,412 card tests, 61 native observation tests, 40 vector
  tests and 275 Python tests. The rules suite includes the Saga layer
  controls and seeded attacker-offer parity.
- `semantic_conformance check --root target/semantic-conformance/pass3/frozen-root`
  matched 14 frozen traces, 2,810 commands and 15 Phase rows in 62.00 s. The
  staged root uses the corpus manifest, `phase-overlap.json` and the active
  `evidence-hob-3-4-skip-empty-combat.json` as `evidence.json`. The first CLI
  check read the historical `evidence.json` and reported drift against it.
- Two full-inventory runs at one command per game produced identical reports
  after removing `elapsed_ms`. Their 1,911 card and face pairs and all printed
  ability coordinates match the 128-command report.

## Pass 4 CI gate and regression checks

Commits `1b6ab3923a` and `937b673cc9` add `coverage --sets jou` to Semantic
Kernel Conformance. CI uses seed 24301, a 128-command cap and a 30-second
watchdog. It logs the resolution rate and uploads
`semantic-conformance-ability-coverage` with the per-card JSON and any
failure receipts. Coverage gates on the CLI exit status.

The command extracted from `.github/workflows/ci.yml` completed four games
and 348 commands with zero failures. The log showed `resolved 4/6
resolution-rated abilities`. Two replacements applied and one keyword was
listed. The final invocation took 3.97 s including 1.32 s for the games.
The first smoke used 47.25 MiB peak RSS and replaced the previous local
report at the default output path. The completed full sweep remains under
`target/semantic-conformance/pass3/`.

- `actionlint .github/workflows/ci.yml`, Rust formatting and `git diff --check`
  passed.
- The final diff verifier passed in 112.187 s at pass base
  `e65e3fe8a94c363a7690c23bc2be7045bb8e2183`. It passed 3 catalog, 351 rules,
  40 vector and 234 Python checks. Two pre-existing rules tests were skipped.
- `semantic_conformance_tests` passed all 22 tests, including the 14 frozen
  traces, in 40.61 s including build. Five directed engine tests passed in
  1.72 s, covering the failure receipts, intervening-if counts and zone edits.
- `tests/env/test_skip_forced_decisions.py` and
  `tests/test_public_api_contract.py` passed all 20 tests in 15.13 s.

The release examples' short `--layers` runs peaked at 36.3 MiB for
`bench_steps` and 36.4 MiB for `bench_search`. Both workloads keep a bounded
number of games live as the seed and decision counts grow. The expected peak
for a serial run of either default workload is under 192 MiB on the local
host, which reported 96% memory free before the runs.

The locked release build took 239.51 s. The default `bench_steps` run took
2.38 s at 36.5 MiB peak RSS and matched the committed 512 games, 115,897 steps
and digest `3012881727928954212`. The default `bench_search` run took 55.26 s
at 37.0 MiB peak RSS and matched the three search digests
`16887867001761502607`, `4762082723140902459` and `5016026495055840944`.
Raw results are in `target/semantic-conformance/pass4/`. Paired timings and
artifact upload are checked by GitHub Actions.

## Pass 6 full catalog (seed 24301, 128 commands, 30 s CPU step budget)

Debug `semantic_conformance` at Pass 6 code (`cb4ca534a7`, `38b64238d4`),
2026-12-05, host load about 47. The catalog ran in two parts:

| Run | Cases | Commands | Elapsed | Stopped at | Failures |
| --- | ---: | ---: | ---: | --- | ---: |
| `--sets all` (`pass6/all.json`) | 928 | 86,535 | 615.2 s | `m13.krenko_mob_boss` | 1 |
| `--cards <not_run>` (`pass6/rest.json`) | 914 | 84,301 | 330.4 s | — | 0 |
| Union | 1,842 | 170,836 | 945.6 s | | 1 |

The only failure is Krenko, Mob Boss: a step timeout measured in CPU time,
already confirmed (replay in `pass6/all-failures/`). There are no
phantom-row failures, so the row check passes on the rest of the catalog.
Union of resolution-rated rows, summed from each report's `totals`:
1,421 resolved of 2,327 rated (61.07%), 903 `never_reached` (440 + 463) and
3 `stacked_never_resolved` (Fanatical Firebrand, Felidar Sovereign, Lantern
of the Lost). This matches Pass 5 exactly, as key seeding promises. The two
keyless meld rows are unmeasured because the second half ran with `--cards`.
(An earlier version of this section read 17/3 off the lengths of the
top-level per-kind ranking arrays; those count kinds, not rows.)
