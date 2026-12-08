# Native heuristic attack planning and timing

Keep `native-v4`. Of eleven changes to attack planning, combat triggers, and
spell timing, only reserving mana for a reactive spell showed a training gain,
in TLA. Its held-out win rate was **49.20% in TLA** and **49.95% in FDN**.
Both 95% intervals include 50%.

## Held-out confirmation

| Format | Wins–losses | Score (95% interval) | Distinct pools sampled |
| --- | ---: | ---: | ---: |
| TLA | 927–957 | 49.20% (48.30%–50.05%) | 572 of 873 |
| FDN | 941–943 | 49.95% (49.20%–50.69%) | 721 of 1,655 |

Each comparison against `native-v4` used 471 closed-deck deals per format.
Each deal drew two distinct trophy pools and crossed decks and seats over
four games. The benchmark sampled pool pairs with replacement, skipped forced
decisions, and considered the first 64 actions. The bootstrap resampled whole
deals, so the intervals are conditional on these pools. The 3,768 held-out
games used benchmark seeds separate from the standing trophy panel.

The rule penalized main-phase plays that would leave too little mana for a
payable counterspell, removal spell, trick, or flash creature. In TLA, the
candidate cast 40.4% of its held instant-speed offers before its next turn,
versus 40.8% for the control. In FDN, conversion rose to 47.6% from 46.5%.
The candidate declared 39.38% of offered attackers in TLA against 39.84%
for the control, and 45.00% in FDN against 44.66%. The share of committed
attackers lost for nothing stayed within 0.04 percentage points in both
formats. These aggregate probes do not isolate what happened in positions
where the mana penalty changed the choice. A future timing experiment should
measure whether the opponent gave the reserved spell a target and whether
the opportunity repaid the board development it displaced.

Mean in-process selector time was 1.70 µs versus 1.67 µs in TLA and
1.85 µs versus 1.80 µs in FDN. The candidate p99 was 51.04 µs and
50.04 µs respectively. These Rust timings exclude the Python binding.
The run took 20.77 seconds wall time and peaked at 217 MiB RSS on local CPU.
The Forge 2.0.16 transfer check required a confirmed candidate. The
experiment supplies no comparison against Forge or trained policies.

## Training screen

We tested each rule alone on the same training deals. Only `open_mana` had
a 95% interval entirely above 50% in either format, so we selected it for
held-out play.

| Lever | TLA score (95% interval) | FDN score (95% interval) |
| --- | ---: | ---: |
| `reply_losses` | 50.05% (49.10%–51.01%) | 50.37% (49.42%–51.33%) |
| `attack_ties` | 50.21% (49.89%–50.58%) | 49.84% (49.63%–50.05%) |
| `wide_search` | 49.52% (49.04%–50.00%) | 49.73% (49.20%–50.27%) |
| `combat_triggers` | 49.95% (49.84%–50.00%) | 50.27% (50.00%–50.58%) |
| `trick_timing` | 49.84% (49.15%–50.53%) | 50.00% (49.68%–50.32%) |
| `removal_timing` | 48.62% (47.51%–49.73%) | 50.00% (48.89%–51.11%) |
| `own_end_step` | 50.00% (50.00%–50.00%) | 50.05% (50.00%–50.16%) |
| `sweeper_patience` | 49.95% (49.84%–50.00%) | 50.05% (50.00%–50.16%) |
| `flash_ambush` | 49.47% (48.67%–50.21%) | 50.16% (49.36%–50.96%) |
| `open_mana` | 50.96% (50.11%–51.75%) | 49.79% (49.04%–50.58%) |
| `doomed_sacrifice` | 50.00% (50.00%–50.00%) | 50.00% (50.00%–50.00%) |

`doomed_sacrifice` changed no observed action across 3,768 training games.
The candidate went 942–942 in both formats and matched the control's
behavior probes. `own_end_step` and `sweeper_patience` each left the win–loss
margin within two games per format (deal-level score standard deviation at
most 0.012). These results bound the rules' value per game on these pools.
Their effect in positions where they apply remains unmeasured.

On TLA, delaying removal increased the share of spells cast on the
opponent's turn from 3.2% to 6.6%, while scoring 48.62%. Wider attack
search declared fewer offered attackers in both formats, down from
38.87% to 38.49% in TLA and from 46.41% to 45.81% in FDN.

The 41,448 training games covered 888 distinct TLA pools and 907 distinct
FDN pools per rule. The 128-game pilot peaked at 221 MiB RSS. The full screen
took 277 seconds and peaked at 297 MiB. All training and held-out games ran
serially on local CPU with zero draws and USD 0 in rental spend.

## Reproduction

The training and held-out runs reused one release binary built at
`101961109a26245632b1449b05b954baed58b09e` on an Apple M4 Max.
Its SHA-256 was
`b5b20bb3c4dce2aca97eb30e84e9678ac6ebed6735552cb1c9d2b8a0baacc597`.
The TLA and FDN corpus files matched the digests in
[`experiments/data.manifest.json`](../data.manifest.json) at that revision.
With those corpora available, run from that revision's checkout root.

```sh
CARGO_BUILD_JOBS=2 cargo run --release --example bench_heuristic --manifest-path managym/Cargo.toml -- \
  --split held_out --deals 471 --sets tla,fdn --levers open_mana
```

| Format | Held-out schedule seed | Action digest |
| --- | ---: | --- |
| TLA | 5532002 | `fe74258f21a5772b346b958f8e7831c7741a9a97dd2ac57cd1dd63cd214f6a8d` |
| FDN | 5532004 | `bf39d0e9b1426843a5edee942710a4ecbdfa5ea0ce4ff7b9960eeede02a6b2b7` |
