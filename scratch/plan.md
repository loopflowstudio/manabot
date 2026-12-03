# MTG-676 · Bargain cost permissions

On `ac7e2ee22`, Archon's Glory could be cast with Teval's delve, but choosing to bargain made the engine price the same spell without delve. MTG-577 reported this in its review of `cfd9b8624`. The printed-sacrifice path used by Deadly Dispute also dropped casting permissions and any announced life cost.

## Rules and implementation

- At priority, `can_pay_priced_spell` gets the sacrifice predicate from the printed cost or Bargain, then checks candidates under the spell's mana permissions and life cost.
- `payable_with_help_and_life` builds one payment model and one set of obligations for the spell. Both priority and the announced payment use `PaymentModel::reserving_sacrifice` to try each permanent independently. The permanent may tap for mana or improvise before leaving, but its sacrifice can pay only once (CR 601.2g–h).
- Forage remains with MTG-675. Letting Forage and Delve use the same graveyard requires reserving the three cards exiled to forage.
- MTG-577 added Howling Moon. The regression board uses it for Bargain and an opposing Thalia, the Survivor to price Archon's Glory at {1}{W}.

## Directed coverage

- Archon's Glory with one Plains and Teval needs Hill Giant in the graveyard to pay Thalia's tax. Manual and automatic payment each offer Bargain and Decline, then record Howling Moon as sacrificed and Hill Giant as exiled. The same case cast via Iroh's flashback checks that the spell cannot exile itself (CR 601.2a).
- When a Treasure is the only white source, casting skips the Bargain offer. With a Plains and Ironheart granting improvise, the same Treasure can tap for {1} and then be sacrificed. Both contributions appear on the receipt.
- Deadly Dispute can sacrifice Gray Ogre and delve Hill Giant to pay {1}{B} with a single Swamp. The adjacent Dispute resolution test covers the draw and Treasure.

The implementation and realign passes ran `woe::archons` (6), `afr::deadly` (1), `tdm` (21) and `rules_tests cr_601` (7) before card-perf. The compress pass combines the hand and flashback witnesses and uses explicit payment actions.

## Card performance check — 2026-12-03

**Route `clean`.** Both default release benchmarks stayed within 0.1% of the branch base. The crowded Bargain board showed superlinear solver calls at priority and when building the sacrifice choices. The base produced the same counts at every size. This branch adds no cards. Further work on that inherited scaling belongs with engine-performance.

The base was `ac7e2ee22`, the merge base with `origin/main` when measured. The candidate used engine `0ce8ffd51` and stress recipe `e70192979`. Both builds used the same Apple M4 Max, rustc 1.98.1, locked dependencies and Cargo release profile. Each retired-instruction count comes from one invocation of the built binary under `/usr/bin/time -l`.

| Uninstrumented default workload | Base instructions | Candidate instructions | Change |
| --- | ---: | ---: | ---: |
| `bench_steps` | 36,244,193,279 | 36,225,386,273 | −0.0519% |
| `bench_search` | 627,811,813,649 | 628,310,285,951 | +0.0794% |

Both step runs completed 512 games and 117,146 steps, with zero caps and digest `14376018159429316568`. Search matched every decision's action count and each seed's full score digest. Each seed had 40 decisions and zero cap hits.

| Search seed | Simulations | Matching BLAKE3 score digest |
| ---: | ---: | --- |
| 1 | 8,640 | `e4955bc8b7e09297bcc86f3a6f9f391cfd81fe7333f1e1d431b4110d4c88fe8a` |
| 2 | 7,360 | `ae1e20eb60e423777d2105a57cc675bf4449fb3c791e428a69d4a62b38c8e087` |
| 3 | 6,784 | `70c447c18e3c0622f63a2b85a784b155b01e49eab6472a7e98e6d3478300cc64` |

Ran `bench_states` with `--features benchmark` on both revisions using the same two recipes, `--sizes 4,8,16 --layers actions,step:cast,step:choice`. All 33 rows matched on work counters and output. The combined digest was `fd77ddab0b210745a253e5258073efb6f1e7e81f91f8d22be3e823cf7326a687`.

| Payment-solver calls on both revisions | N = 4 | N = 8 | N = 16 |
| --- | ---: | ---: | ---: |
| `bargain-forage`, all measured checkpoints | 0 | 0 | 0 |
| `bargain-delve-crowded`, enumerate priority actions | 4 | 12 | 36 |
| Cast Archon's Glory and offer Bargain | 4 | 8 | 12 |
| Accept Bargain and offer targets | 0 | 0 | 0 |
| Select target and offer sacrifices | 8 | 32 | 96 |
| Select sacrifice and advance payment | 13 | 31 | 69 |

Selecting the sacrifice visited 6, 11 and 22 solver states. Selecting the target checked 4, 8 and 16 payment plans on each revision. On this board Treasures can also pay mana, so both revisions reach the same payment decisions. The directed tests above cover the case where only Delve pays the tax. On `bargain-forage`, where solver counters stayed at zero, candidate whole-process counts including harness setup were 119,089,954, 124,062,311 and 132,690,978 instructions.

## Compress handoff · 2026-12-03

Tested `076af9e8e`. The Treasure regression also checks a second candidate on the same board. Reserving Elemental Bond for Bargain leaves the previously considered Treasure available to pay for white mana.

| Check | Passed |
| --- | ---: |
| `cargo check -p managym-cards` | yes |
| Archon's Glory, Deadly Dispute, TDM and CR 601 | 5 + 1 + 21 + 7 |
| Native conformance, catalog Scryfall and engine state edits | 3 + 10 + 23 |
| Text observation (`label or every_observed_field`) | 14 |
| Policy input scales | 14 |

The Rust tests ran together with two Cargo build jobs. The Python checks used a CPython 3.13 extension built from the tested source with the development profile. Release measurements above apply to the recorded pre-compress revisions.

## Publication check · 2026-12-03

Synced with `main` at `d351e71a3`, which registered Howling Moon. The regression now uses that card. All 82 selected Rust tests passed, covering Archon's Glory, Deadly Dispute, sacrifice reservation, TDM, Crimson Vow and CR 601. `cargo fmt --all -- --check` and `git diff --check` passed.
