# MTG-565 · Waterbend {20} at priority

## Evidence

Base `9187912ab`, Apple M4 Max, arm64 macOS, release. Both constructed states use transformed Avatar Kuruk, Spirit tokens, Islands and Swamps. A Swamp in hand adds exactly one source. Unsummon keeps the acting seat at priority after the land drop. Both use manual payment, floats off and the harness's open decklists. The only difference between the states is opposing Ozai, the Phoenix King.

The training report timed action 122 at 25.23 s on `c61dad81c9fa`. The R2 key `manabot/jobs/fdn_vs_fdn_tla/fdn-tla@40902/out/game-journals/vector-0.snapshot.json` now has update 545 and stream 231 has seed 200893. The update-309 attempt in `out/game-attempts/0000.jsonl` matches stream 231, seed 135101, 149 valid samples and the reported decks. Its action array is empty. Ozai is in the opponent's main deck. The sampled position is a constructed reproduction of the scaling, and the battlefield at action 122 remains unverified.

On the plain board at 17, 18, 19, 20, 24 and 25 sources, the median land step took 13.4–20.5 µs. Every land step rebuilt two boards. The native action count rises from three to four at 20 sources. The combined `--sizes 17,18,19,20,24,25 --layers actions,step:land` digest is `7b205a7d61a06442eff2f4879acbb7f3af5e3329bfd00eef22de8eaecba56d8c`.

On the Ozai board the extra activation also appears at 20. A release CPU sample of the 8–10-source Ozai workload captured 336 samples on the cold priority-actions call path. All 336 passed through `activation_x_payable → PaymentModel::payable → CoupledPayment::plan`; 330 were under the recursive `CoupledSearch::visit`. The instrumented pure solver reported zero search calls. Its counter misses this native recursion.

| Sources before playing the Swamp | Ozai cold actions, ms | Ozai land step, ms | Board rebuilds, actions / land step | Whole two-layer run, retired instructions |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 6.037 | 8.107 | 517 / 1,288 | 445,268,061 |
| 9 | 24.358 | 16.918 | 1,029 / 2,568 | 926,438,091 |
| 10 | 57.144 | 364.888 | 2,566 / 6,153 | 2,024,312,172 |
| 20 | 0.582 | 0.677 | 22 / 26 | — |
| 25 | 0.547 | 0.606 | 26 / 30 | — |

Times are harness medians of three under variable host load. Retired instructions came from separate, single-size runs with both layers. The unpaid samples already establish the growth. The 20- and 25-source runs exercise the successful witness.

## Release budget controls

Both runs used the default CI workloads, built with `cargo build --locked --release --manifest-path managym/Cargo.toml --example bench_steps --example bench_search` and timed directly with `/usr/bin/time -l`. The engine source is identical in these two arms. The base readings were retained from this Task's first run on the same Mac. The host rebooted between runs. Elapsed time varied in opposite directions under load, while retired instructions differed by less than 0.15% in each workload.

| Workload | Base wall seconds | Benchmark branch wall seconds | Base instructions | Benchmark branch instructions |
| --- | ---: | ---: | ---: | ---: |
| Steps, 512 games | 6.59 | 10.17 | 37,156,734,217 | 37,208,950,092 |
| Search, seeds 1–3 | 295.65 | 264.18 | 637,593,928,345 | 636,935,990,742 |

Both arms took 119,453 steps with digest `9897414478134187774` and zero capped games. All three search seeds matched on both digests, with zero cap hits.

| Search seed | Simulations | Behavior digest | Full-score BLAKE3 |
| ---: | ---: | --- | --- |
| 1 | 6,208 | `16432375288198849020` | `fce1ff1c43860be466c127abf8718892f1f259dfabddd61610690e4f901e0e45` |
| 2 | 7,424 | `12945150739141146268` | `9cb664ca026aa6b3aeaedb9501da07ad3869149193dccdb11d45e1e72039a9d2` |
| 3 | 6,976 | `200128212830785895` | `6711509b8cffc602a4ef32b333b83b659132e89c8d44b75025062289becefc7c` |

## One implementation slice

**Reject impossible fixed-source Waterbend payments before branching on taps.** On the sampled failure, the layer board reads unspent mana because Ozai's flying and indestructible depend on his controller's pool. The combined arithmetic profile treats taps as ordered. The coupled search then tries native payment transitions over distinct tapped subsets. On this board each source contributes at most one unit, even across those transitions.

At the coupled planner's entry, prove a ceiling for the simple generic Waterbend obligation only where tap eligibility, fixed output and available supply cannot increase during payment. Reuse the direct payment model's per-permanent contribution and include spendable pooled mana. A permanent that can both produce mana and waterbend contributes the larger of the two. Make the proof cover the measured keyword-only condition and both seats. Account for dependencies that could change supply, including conditional mana grants that are inactive at entry, extra mana triggers, changing controllers/types and untaps. Fall through to the existing exact planner when the proof is unavailable. A certified shortfall removes every recursive visit below the root. Preserve first witnesses, offer ordering, observation capacities, native skipping and cache/debug invariants.

**Focused checks.** First repeat the small Ozai cells below and match their full digests. Add a deterministic debug regression for the number of coupled states or board builds at rejection. Then run both recipes at 18, 19, 20 and 25 sources on the change. The target is a sub-millisecond median land step, including 18→19 rejection and 19→20 admission, with no exponential growth in work. Confirm every legal offer and the first witness on payable boards. Keep the same-seat conditional mana grant and genuine tap-dependent mana tests, including `mana_upfront_fee_can_remove_the_activated_ability` and `coupled_help_tap_enables_the_mana_for_a_colored_pip`. Run the debug payment and benchmark fixture tests with existing cache assertions enabled, then repeat the uninstrumented release budgets.

```sh
cargo run --release --features benchmark --example bench_states --manifest-path managym/Cargo.toml -- kuruk-waterbend-ozai --sizes 8,9,10 --layers actions,step:land
cargo run --release --features benchmark --example bench_states --manifest-path managym/Cargo.toml -- kuruk-waterbend-ozai --sizes 20,25 --layers actions,step:land
```

Reference BLAKE3 digests for those commands, in order, are `d1238a16e791d3f2d732bd6117ab5c4653fb1079b2d11ce6f62da8b9ab9c692b` and `e0a22206f97481026c1bcd6fb614dcf232e5e3571fbbe97ae821acef37e4d621`. They fold the offers, first payment witnesses and post-step state.

## Implementation measurements

`7b093555d` rejects a generic Waterbend shortfall before the coupled planner forks. The arithmetic counts spendable pooled mana and the larger of each available tap's two contributions. Only a shortfall prompts inspection of the underlying abilities on both seats. Unknown interactions keep the ordered search.

On the same M4 Max, the three release reference digests above matched exactly. The added Ozai 18,19 run had digest `727ece186c5396946c023991ff18299cd39b670fae580145349a4f2464d2f36b`. Cold priority offered three actions below 20 and four from 20 onward on both boards. The plain board took 28–44 µs per land drop across the six measured sizes, with two board rebuilds each.

| Ozai sources before land | Cold actions, ms | Land step, ms | Board rebuilds, actions / land step |
| ---: | ---: | ---: | ---: |
| 8 | 0.051 | 0.039 | 5 / 8 |
| 9 | 0.018 | 0.037 | 5 / 8 |
| 10 | 0.021 | 0.051 | 6 / 9 |
| 18 | 0.118 | 0.163 | 10 / 13 |
| 19 | 0.112 | 0.420 | 10 / 24 |
| 20 | 0.397 | 0.506 | 22 / 26 |
| 25 | 0.524 | 0.605 | 26 / 30 |

The separate single-size Ozai run at 10 sources retired 74,057,399 instructions across both layers, down 96.3% from 2,024,312,172. The payable 20- and 25-source cells kept the original board rebuild counts.

All 78 focused payment tests passed with debug assertions, including a zero-state rejection for a permanent with two uses for its tap, admission when the pool covers the last unit, and an initially absent mana grant that becomes available during payment. The Kuruk land-drop and layer payment fixtures passed. Two other `bench_states` self-tests failed with identical values in the retained pre-implementation release test binary and the candidate debug binary. The Lathril fixture expected nine intermediate tap decisions and observed zero. The duplicate-convoke fixture expected four tap offers and observed one.

The uninstrumented release controls reproduced all recorded digests, simulation counts, and zero cap hits. The 512 games ran 119,453 steps in 5.65 wall seconds with 37,246,004,266 retired instructions (+0.10% against the benchmark branch before implementation). Search took 100.50 wall seconds with 635,706,980,421 retired instructions (−0.19% on the same comparison). Host load varied between runs. The demonstrated reduction in work is on the unpayable Kuruk board.

## Decision pass 1

On the retained same-Mac uninstrumented release controls, the small instruction changes (+0.10% steps, −0.19% search against `fe59fa0f7`) and identical digests support a gain confined to the constructed workload. A two-second CPU sample of candidate `bench_steps` collected 1,521 main-thread stacks. Its leading leaves included allocation and battlefield ordering. No sampled frame named the new shortfall check. The run again finished with 119,453 steps, the reference digest and zero caps. All 78 debug payment tests, the Kuruk land-drop fixture and the payment fixture that checks the root survives a fork passed again.

At 32, 48 and 64 sources on the payable Ozai board, land steps rebuilt 38, 54 and 70 boards. Across the actions and land-step layers the extra retired instructions above the same-size setup-only run were 27.5M, 46.7M and 74.0M respectively. Doubling the board from 32 to 64 cost 2.7× the instructions. This residual superlinear work is on the successful witness path. The 18–25-source target and the unpayable search are the scope of this fix.

**Iterate for Gran-Gran.** The stall report names Gran-Gran on the acting seat. The committed fixture uses Spirits for all creatures beside Kuruk. In a temporary copy of the release harness, one Gran-Gran replaced one Spirit at the same position in the recipe (immediately after the lands, before the remaining Spirits). The candidate engine and both source counts stayed the same. With Gran-Gran alone the land step still rebuilt two boards. With opposing Ozai the substitution restored the pre-fix growth.

| Sources before land | Cold action rebuilds | Land-step rebuilds | Land-step median, ms |
| ---: | ---: | ---: | ---: |
| 8 | 517 | 1,288 | 8.85 |
| 9 | 1,029 | 2,568 | 30.01 |
| 10 | 2,566 | 6,153 | 74.18 |

The 10-source Ozai run retired 1,976,223,353 instructions across both layers. At 11 sources the land step rebuilt 12,297 boards. A one-second CPU sample captured 701 main-thread stacks, including 430 on one recursive `CoupledSearch::visit` branch. Both recipes still offered four actions at 20 and 25. For the two recipes together, the actions and land-step digest was `2abde873c2c5d56973906193249d40b75a98939d64d9a3f6ffa9aa196e96b7b5` at sizes 8,9,10 and `0012e0e2c4a3d940d25df291beed5ee554b4c7c359506d91f3e86015139fca48` at 20,25. The missing update-309 action array still prevents direct verification of the original stall.

`gran_gran` in `managym/cards/src/tla.rs` gives the card `StaticAbility::SpellsCostLess`. This changes the price of noncreature spells and cannot supply mana for Kuruk's already priced activation. The wildcard arm in `fixed_waterbend_sources` rejects that rule even with an empty graveyard. On the next pass, cover this rule in `managym/src/flow/mana/coupled.rs` while preserving the exact fallback for rules that can change supply. Retain a representative Gran-Gran board in `managym/examples/bench_states.rs` and a zero-search shortfall assertion in `managym/src/flow/mana/tests/manual_payment/coupled_boards.rs`. Match the digests, then verify sub-millisecond release land steps at 18→19 and 19→20 with the debug payment checks intact.

## Gran-Gran implementation

`1b3c151c5` admits `SpellsCostLess` in the fixed-source check. The spell cost is settled before payment, so the discount cannot increase supply. Both Kuruk recipes now use one creature slot for Gran-Gran when a slot is available beside Kuruk. The payment regression counts Gran-Gran alongside a dual-use source and checks both the shortfall and the first payable pool.

On the same M4 Max, `3637b506f` with the retained Gran-Gran recipe reproduced the 10-source Ozai land step at 129.584 ms and 6,153 board rebuilds. With the fix it took 0.090 ms and nine rebuilds. The complete 10-source actions and land run retired 74,076,895 instructions, down 96.3% from 1,981,484,357.

| Sources before land | Plain land, ms | Ozai land, ms | Ozai board rebuilds, actions / land |
| ---: | ---: | ---: | ---: |
| 8 | 0.030 | 0.081 | 5 / 8 |
| 9 | 0.025 | 0.076 | 5 / 8 |
| 10 | 0.024 | 0.090 | 6 / 9 |
| 18 | 0.052 | 0.151 | 10 / 13 |
| 19 | 0.032 | 0.187 | 10 / 24 |
| 20 | 0.070 | 0.493 | 22 / 26 |
| 25 | 0.040 | 0.560 | 26 / 30 |

Both recipes, using `--layers actions,step:land`, matched the synced baseline on the combined digest of offers, payment witnesses and state. Sizes 8,9,10 produced `7403b5b0e8614e8d54948bd8aa368f9a6ccc864d4390dacf7015aba2416456c7` and sizes 20,25 produced `479bfbdef2c149136a38143e05430906899175633c6fa66021c61e076b168f88`. The two pre-sync digests recorded in Decision pass 1 already differed on the synced engine before the fix. The sync added card definitions, and the state digest includes the full catalog digest. At 18,19 the candidate digest was `860bf2e1546c3f4ed97fd6c55994d8c5495adbd94bcc7aeb63c84737f5fabae7`. The original training replay remains unavailable.

All 82 debug payment tests passed, including the zero-state shortfall and the tap-dependent mana cases. The layer payment oracle and all three benchmark fixture tests passed on the synced branch. The Kuruk fixture checked the legal exhaust offer before and after the land drop.

The uninstrumented release controls on the synced base and candidate matched the step digest, all three search behavior and full-score digests, action counts, simulations and zero caps recorded above. Under varying host load, 512 games took 13.85 / 20.46 wall seconds and retired 37,038,677,475 / 37,035,881,861 instructions (base / candidate, −0.008%). Search took 398.23 / 386.89 wall seconds and retired 633,812,598,920 / 634,210,860,098 instructions (+0.063%).

## Decision pass 2

The Gran-Gran change met pass 1's target on the retained recipes. An independent release run of the 18→19 and 19→20 Ozai land drops took 0.368 and 0.423 ms and reproduced the threshold digest above. All 82 debug payment tests, three benchmark fixture tests and the layer payment test passed again. The payable land steps at 32, 48 and 64 still rebuilt 38, 54 and 70 boards, consistent with the superlinear cost of constructing the witness measured in pass 1.

The synced uninstrumented controls above show less than 0.1% change in retired instructions in either workload. A two-second CPU sample of candidate `bench_steps` found layer evaluation, observation construction and trigger indexing among the leading leaves. No frame named either new shortfall function. The profiled run reproduced all 119,453 steps, digest `9897414478134187774` and zero capped games. The longer step wall time under contention has no corresponding increase in measured work.

**Iterate for Ty Lee's untap restriction.** The stall report names Ty Lee, Chi Blocker. In a temporary release harness on `1fa520b10`, Ty Lee took the first Spirit slot after Gran-Gran. The opposing seat had one tapped creature, Gray Ogre or Ozai. On each board I toggled the resolved `DoesntUntap` record on that creature, with duration `WhileYouControlSource` and Ty Lee as its exact source. This holds the cards, available taps and acting seat constant. The missing update-309 actions leave the historical target and effect unknown.

| Sources before land | Ozai land rebuilds without / with the effect | Ozai land median with the effect, ms |
| ---: | ---: | ---: |
| 8 | 8 / 1,288 | 14.41 |
| 9 | 8 / 2,568 | 33.44 |
| 10 | 9 / 6,153 | 73.40 |

At 10 sources, the complete Ozai actions and land-step run retired 75,035,498 instructions without the effect and 2,074,878,723 with it. The Gray Ogre board rebuilt two boards per land step in both arms. With the effect at 12 sources, the Ozai land step rebuilt 28,682 boards. A one-second CPU sample had 470 stacks on one priority-actions path, 465 of them in `CoupledSearch::visit`. Both boards offered three actions at 8–10 and four at 20 and 25 in both arms. With the effect active, the combined two-recipe `actions,step:land` digests were `0f15fbcbd3b776de7e5bf43e9e196d0492b1e30ccd3a871cd48a847ad80cb285` (8,9,10) and `8fb5848b520b88e2c1b99b1616d7e1536936d7a70753c8edd1c674dad1fecb8f` (20,25).

The opening `game.state.effects.is_empty()` in `fixed_waterbend_sources` sends this position to ordered search. Ty Lee's record only applies during the untap step. In `managym/src/flow/mana/coupled.rs`, allow that record in the fixed-source proof while preserving the fallback for effects that can change supply. Exercise the active record in `managym/examples/bench_states.rs` and `managym/src/flow/mana/tests/manual_payment/coupled_boards.rs`. Require zero coupled visits on the shortfall, matching offers and first witnesses, and sub-millisecond land steps at 18→19 and 19→20.

## Ty Lee implementation

`081dff8b7` checks every continuous effect on a potential Waterbend shortfall. The debug payment test rejected an unpaid cost with zero coupled visits while `DoesntUntap` was active. Adding one pooled mana paid the cost. Adding a second effect that granted a mana ability also paid it with the pool empty. All 82 payment tests, the layer payment oracle and all three benchmark fixture tests passed.

Both release recipes retain the constructed opposing target from decision pass 2. The debug fixture confirmed that target stayed tapped under Ty Lee’s restriction across the land drop and that Kuruk’s exhaust was offered from 20 sources. The original update-309 replay remains unavailable.

| Sources before land | Gray Ogre land, ms | Ozai land, ms | Ozai board rebuilds, actions / land |
| ---: | ---: | ---: | ---: |
| 8 | 0.043 | 0.076 | 5 / 8 |
| 9 | 0.027 | 0.073 | 5 / 8 |
| 10 | 0.013 | 0.085 | 6 / 9 |
| 18 | 0.043 | 0.062 | 10 / 13 |
| 19 | 0.015 | 0.168 | 10 / 24 |
| 20 | 0.042 | 0.429 | 22 / 26 |
| 25 | 0.037 | 0.839 | 26 / 30 |

On the same M4 Max, the single-size Ozai actions and land-step run at 10 sources fell from 2,074,878,723 to 74,696,232 retired instructions (−96.4%). The two-recipe offer, first-witness and state digests matched both decision-pass references at 8,9,10 and 20,25. The 18,19 run produced `a23c3342f0a6db0043d692fe0b79cddbd65c2e94ea1b2a8f3b7b4f7aa7e07b21`.

The sync from `1b3c151c5` to `997901520` left the Rust sources, manifests, lockfile and examples identical, so the comparison uses the retained same-Mac control from the Gran-Gran pass. The uninstrumented 512-game run retired 36,982,942,670 instructions (−0.14%) in 6.45 wall seconds. It reproduced 119,453 steps, digest `9897414478134187774` and zero capped games. Search retired 633,140,329,702 instructions (−0.17%) in 191.46 wall seconds. All three seeds matched the reference simulation counts, behavior and full-score digests, with zero cap hits.

## Decision pass 3

Pass 2 asked whether an active Ty Lee untap restriction could preserve the Waterbend ceiling and the first payable witness. With the restriction active, the candidate's Ozai land steps took 0.240 ms at 18→19 and 0.530 ms at 19→20 in an independent two-recipe run. A separate sweep sampled every starting size from 17 through 25. Its slowest median was 0.452 ms at 19→20. At ten sources the earlier matched run reduced land-step board rebuilds from 6,153 to nine and retired 96.4% fewer instructions across both layers.

The retained pre-fix executable completed the same 18,19 comparison with digest `a23c3342f0a6db0043d692fe0b79cddbd65c2e94ea1b2a8f3b7b4f7aa7e07b21`, matching the candidate exactly. Under contention the pre-fix Ozai land step took 107.44 s at 18→19 and 0.832 ms at 19→20. Rebuilds fell from 2,621,453 to 13 on rejection and stayed at 24 on admission. Cold priority actions at 18 and 19 fell from 1,179,658 and 2,359,306 rebuilds to ten each. All 624 stacks in a one-second pre-fix sample were in `CoupledSearch::visit` during priority refresh at 18 sources.

At 8, 10, 20 and 25 sources, both recipes' acting-player observations, continuations and decision captures matched the retained pass-2 executable byte for byte with the effect active (SHA-256 of the eight `--recipes` rows, `7d48b81045d2e4f427f9e0ab3909bf6fc5b8c0bca7b0ce11379d637f096b1ac2`). The actions and step digests above also cover offer order, first witnesses and the post-land state. The historical update-309 action array is still missing, so these timings apply to the constructed positions.

The same-Mac release controls preserved the step and search identities. A second 512-game run under contention took 33.04 s and retired 37,103,486,757 instructions (+0.18% against the retained pre-Ty Lee control). A separate two-second CPU profile collected 1,300 main-thread samples. Leading leaves included `ManaCost::with_x`, copying memory and building permanent observations. Neither shortfall function appeared by name in the stacks. The controls show no material change in work per step or search simulation.

The successful witness still costs more on larger boards. At 32, 48 and 64 sources, actions plus the land step retired 32.4M, 50.1M and 75.6M instructions above the corresponding setup-only runs. Land steps rebuilt 38, 54 and 70 boards, as in passes 1 and 2. Doubling from 32 to 64 cost 2.33× the work. This remains an engine-performance follow-up for constructing successful payment witnesses beyond the 18–25-source target.

All 82 debug payment tests, three benchmark fixture tests and the layer payment fork test passed again. The shortfall test recorded zero coupled visits with the untap restriction active. A coexisting grant of a mana ability still made the same cost payable. The benchmark fixture checked the opposing target's restriction across the land drop and the presence of Kuruk's exhaust at twenty sources.

**Advance.** The measured exponential rejection is gone, the threshold digests match on both sides of twenty, and the release controls show no regression requiring another optimization pass.

## Compress check

After consolidating direct payment arithmetic and moving Kuruk setup behind the benchmark feature, all 82 debug payment tests and the Kuruk land-drop test passed. The debug harness reproduced the eight-row capture SHA-256 and the 18,19 actions and land-step digest from decision pass 3.
