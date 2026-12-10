# Can a deck prior recognize an archetype in a new set?

**Keep the color bridge for zero-shot deck prediction.** A color readout by
itself did not improve pooled deck likelihood on TLA. Using the readout to
redistribute probability among legal cards with printed pips did. Across four
held-out Limited sets, `color-bridge` was the best zero-shot arm by pooled
likelihood. It closed **35.5%–48.8%** of the gap to target-native training and
**40.9%–50.5%** of the nonbasic gap.

| Held-out set | Pools | Optimizer seeds | Pooled Δ vs `format` (nats/draw) | Pooled gap closed | Nonbasic gap closed |
| --- | ---: | ---: | ---: | ---: | ---: |
| TLA | 873 | 2 | −0.304 | 35.5% | 40.9% |
| FDN | 1,655 | 1 | −0.403 | 48.8% | 49.6% |
| VOW | 1,070 | 1 | −0.415 | 46.6% | 50.5% |
| FRA | 573 | 1 | −0.337 | 42.2% | 44.0% |

That is 4,171 distinct held-out pools, with the same 873 TLA pools scored
in both seeds. These are uniform reveals from offline trophy decks, not
observations from closed-decklist play. TLA development decks informed
checkpoint selection but never the source fits or final scores. Etude
attributed **7.280868 CU (USD 0.728087)** to the five completed run IDs,
including their retries, and **20.055401 CU (USD 2.005540)** to the full
discovery campaign. These are launcher estimates, not settled charges.

## What transferred

**A readout needs a route into card probabilities.** On TLA, `color`, `b1`,
and `b2` closed −2.1%, 0.0%, and −1.7% of the pooled gap. They made modest
nonbasic gains, but basic prediction worsened enough to wipe them out.
Adding the pip bridge to the color arm cut 0.322 nats/draw, and adding slot
bridges to B1 and B2 also improved on their unbridged counterparts. This
ablation supports direct logit bridging as the lever. The arms were trained
and selected independently, so it does not isolate the effect of switching
the bridge on at inference or of changing the normalization by itself.

**Keep the factorization for curriculum, not as the default deck prior.**
`b2-slot`, which separates color from type and mana value, beat the joint
`b1-slot` arm by 0.188–0.353 nats/draw in all four folds. It also recovered
more of the target deck's pip profile than `b1-slot` in every run at 16
reveals. But the simpler `color-bridge` still beat it by 0.024–0.061
nats/draw. Use the factored Color × Macro readout as the starting point for
E3 curriculum cells (Slice 6), and test whether those cells improve
competency and transfer before using them as gates.

**More member dropout trades basics for nonbasics.** On TLA, 50% dropout
beat 20% B2-slot dropout by 0.0655 nats/nonbasic. It also beat the color
bridge at every measured reveal count on nonbasics, but lost to it on
pooled IWAE in both seeds. The B2-slot dropout contrast on pooled IWAE was
−0.0036 [−0.0086, +0.0014] nats/draw. A sampler has to get lands and spells
right together.

**Benchmark the remaining gap before adding complexity.** The color
bridge still leaves 51.2%–64.5% of the pooled gap to the target-native
reference (0.4230–0.5516 nats/draw across folds). Use this as the baseline
for the pretrained Scene/JEPA card encoder comparison (MTG-792).
Within-color card quality, role and synergy are plausible targets for that
work. E0 does not identify how much of the remaining gap each explains.
Revisit the prior when an encoder closes more of the gap without trading
away basic prediction, repeats across optimizer seeds, and improves
belief from live reveals. Live self-play remains single-format.

## How the comparison worked

Each union fit trained on decks from the other three sets, using a common
card axis and balanced source replay. The target card file was known, but
its deck count in the union fit was zero. Source member dropout (20% unless
noted) withheld empirical member counts and card ID residuals, giving the
semantic-only path training examples. The `target-native` reference used
target training decks and no member dropout. Uniform and target-trained
EM (64) are extra TLA references.

| Arm | Configuration |
| --- | --- |
| `format` | Semantic format vector and per-member priors, no archetype readout |
| `color` / `color-bridge` | Five-color pip profile with trunk feedback, plus direct card-logit compatibility in the bridged arm |
| `b1` / `b1-slot` | Joint 16-prototype readout, plus a 109-way card slot distribution in the bridged arm |
| `b2` / `b2-slot` | Explicit color profile and eight macro prototypes, plus a factored color × type × mana value card slot distribution in the bridged arm |
| `b2-slot-md50` | B2-slot with 50% member dropout |
| `target-native` | Single-format fit on target training decks |

Slots cross WUBRG plus colorless with creature, instant/sorcery or other
spells and six mana-value buckets (≤1, 2, 3, 4, 5, ≥6). Multicolor spells
contribute by pip fraction, nonbasic lands get their own slot, and basics
are excluded. Slot supervision adds a KL loss on deck slot frequencies.
The color bridge adjusts legal nonbasics with pips, and slot bridges adjust
all legal nonbasics. Subtracting the change in the eligible group's
`logsumexp` preserves its total mass at fixed inputs and weights. This
does not guarantee the same basic-land likelihood across separately fitted
arms.

Fits used 3,000 steps, batch size 128, two prefixes per row and cosine
decay. Checkpoint selection scored steps 1k, 2k and 3k with four sampled
orders. The TLA panel used 300 of 900 reserved target development pools.
Rotation union arms selected on source validation only (at most 200 pools
per source), while rotation native references selected on in-domain
validation. All rotation arms selected 3k. On TLA the baseline selected
1k/2k for s0/s1, the color bridge 3k/2k and the native reference 3k/3k.

Final scoring reopened only the chosen checkpoints and used eight sampled
orders on the fresh `mtg-282-held-out-v1` pools at nested uniform reveals
of 0, 4, 8, 12, 16, 20 and 28 cards. TLA has two optimizer seeds, FDN, VOW
and FRA have one each. TLA is zero-shot for target training decks but not
for model selection. The rotation union arms use no target development
decks either.

## Held-out scores

Lower is better. IWAE and order KL are nats per remaining draw. Basic and
Nonbasic divide each contribution by its own remaining draw count.
First-draw CE uses the summed observed residual fraction of the corresponding
class as its denominator. Uniform and EM store exact ordered losses
with no class decomposition. The EM reference is
trained on target decks and is not a zero-shot arm.

Deltas compare to `format`. Gap closed is `(format − arm) / (format −
target-native)` using the matching score. The 95% intervals use
`paired_bootstrap_delta` with 2,000 resamples of paired pools, keeping all
reveal counts together. The TLA mean averages the two seed losses within
each pool before resampling. Intervals quantify draft variation, not seed
variation.

### TLA (873 pools, two-seed mean)

| Arm | IWAE | Basic | Nonbasic | Order KL | Basic CE | Nonbasic CE | Δ IWAE [95% CI] | Δ Nonbasic [95% CI] | IWAE gap closed | Nonbasic gap closed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `format` | 4.5335 | 1.8541 | 6.1538 | 0.0079 | 2.0492 | 6.3315 | — | — | 0.0% | 0.0% |
| `color` | 4.5511 | 2.0150 | 6.0781 | 0.0117 | 2.3750 | 6.1894 | +0.0176 [+0.0124, +0.0223] | -0.0757 [-0.0835, -0.0680] | -2.1% | 5.8% |
| `b1` | 4.5334 | 1.9274 | 6.1064 | 0.0095 | 2.1867 | 6.2422 | -0.0001 [-0.0024, +0.0022] | -0.0474 [-0.0511, -0.0436] | 0.0% | 3.6% |
| `b2` | 4.5484 | 2.0353 | 6.0620 | 0.0112 | 2.3544 | 6.1937 | +0.0149 [+0.0095, +0.0197] | -0.0917 [-0.0993, -0.0842] | -1.7% | 7.0% |
| `color-bridge` | 4.2293 | 1.8984 | 5.6188 | 0.0194 | 2.1244 | 5.9250 | -0.3041 [-0.3142, -0.2943] | -0.5350 [-0.5517, -0.5185] | 35.5% | 40.9% |
| `b1-slot` | 4.4590 | 1.9507 | 5.9668 | 0.0130 | 2.1783 | 6.1651 | -0.0745 [-0.0846, -0.0643] | -0.1870 [-0.2023, -0.1719] | 8.7% | 14.3% |
| `b2-slot` | 4.2714 | 1.9585 | 5.6495 | 0.0196 | 2.1692 | 5.9839 | -0.2621 [-0.2735, -0.2511] | -0.5043 [-0.5221, -0.4865] | 30.6% | 38.5% |
| `b2-slot-md50` | 4.2678 | 2.0629 | 5.5840 | 0.0172 | 2.3451 | 5.8750 | -0.2657 [-0.2767, -0.2548] | -0.5698 [-0.5873, -0.5515] | 31.0% | 43.5% |
| `target-native` | 3.6777 | 1.7478 | 4.8441 | 0.0061 | 1.9545 | 5.0635 | -0.8557 [-0.8679, -0.8440] | -1.3096 [-1.3291, -1.2905] | 100.0% | 100.0% |
| Uniform | 5.8493 | — | — | — | — | — | — | — | — | — |
| EM (64) | 3.7525 | — | — | — | — | — | — | — | — | — |

### FDN (1,655 pools, s0)

| Arm | IWAE | Basic | Nonbasic | Order KL | Basic CE | Nonbasic CE | Δ IWAE [95% CI] | Δ Nonbasic [95% CI] | IWAE gap closed | Nonbasic gap closed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `format` | 4.3466 | 1.7272 | 5.9788 | 0.0086 | 1.9988 | 6.1253 | — | — | 0.0% | 0.0% |
| `color-bridge` | 3.9432 | 1.6965 | 5.3334 | 0.0134 | 1.9467 | 5.6472 | -0.4034 [-0.4103, -0.3968] | -0.6454 [-0.6561, -0.6350] | 48.8% | 49.6% |
| `b1-slot` | 4.1976 | 1.7180 | 5.7379 | 0.0111 | 1.9554 | 5.9620 | -0.1490 [-0.1562, -0.1416] | -0.2408 [-0.2525, -0.2288] | 18.0% | 18.5% |
| `b2-slot` | 3.9858 | 1.6959 | 5.4014 | 0.0145 | 1.9363 | 5.7388 | -0.3608 [-0.3687, -0.3529] | -0.5774 [-0.5893, -0.5655] | 43.7% | 44.3% |
| `target-native` | 3.5202 | 1.6635 | 4.6765 | 0.0065 | 1.8801 | 4.8898 | -0.8264 [-0.8348, -0.8179] | -1.3023 [-1.3161, -1.2887] | 100.0% | 100.0% |

### VOW (1,070 pools, s0)

| Arm | IWAE | Basic | Nonbasic | Order KL | Basic CE | Nonbasic CE | Δ IWAE [95% CI] | Δ Nonbasic [95% CI] | IWAE gap closed | Nonbasic gap closed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `format` | 4.2737 | 1.7203 | 6.0304 | 0.0080 | 1.9208 | 6.2175 | — | — | 0.0% | 0.0% |
| `color-bridge` | 3.8591 | 1.7270 | 5.3168 | 0.0121 | 1.9376 | 5.6358 | -0.4146 [-0.4230, -0.4063] | -0.7137 [-0.7268, -0.7006] | 46.6% | 50.5% |
| `b1-slot` | 4.1689 | 1.7412 | 5.8339 | 0.0107 | 1.9457 | 6.0617 | -0.1048 [-0.1173, -0.0925] | -0.1965 [-0.2170, -0.1765] | 11.8% | 13.9% |
| `b2-slot` | 3.9203 | 1.7365 | 5.4132 | 0.0125 | 1.9554 | 5.7237 | -0.3534 [-0.3632, -0.3437] | -0.6173 [-0.6324, -0.6022] | 39.8% | 43.7% |
| `target-native` | 3.3847 | 1.5900 | 4.6184 | 0.0062 | 1.8138 | 4.8324 | -0.8890 [-0.9039, -0.8749] | -1.4120 [-1.4369, -1.3881] | 100.0% | 100.0% |

### FRA (573 pools, s0)

| Arm | IWAE | Basic | Nonbasic | Order KL | Basic CE | Nonbasic CE | Δ IWAE [95% CI] | Δ Nonbasic [95% CI] | IWAE gap closed | Nonbasic gap closed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `format` | 4.5384 | 1.9390 | 6.0483 | 0.0100 | 2.1642 | 6.1727 | — | — | 0.0% | 0.0% |
| `color-bridge` | 4.2016 | 1.8951 | 5.5259 | 0.0187 | 2.0901 | 5.8436 | -0.3367 [-0.3526, -0.3220] | -0.5224 [-0.5467, -0.4995] | 42.2% | 44.0% |
| `b1-slot` | 4.5788 | 1.9620 | 6.0930 | 0.0137 | 2.1951 | 6.2508 | +0.0404 [+0.0242, +0.0559] | +0.0447 [+0.0206, +0.0686] | -5.1% | -3.8% |
| `b2-slot` | 4.2258 | 1.9290 | 5.5453 | 0.0181 | 2.1152 | 5.8697 | -0.3126 [-0.3277, -0.2982] | -0.5030 [-0.5273, -0.4809] | 39.2% | 42.3% |
| `target-native` | 3.7400 | 1.8139 | 4.8598 | 0.0068 | 2.0298 | 5.0623 | -0.7984 [-0.8122, -0.7838] | -1.1885 [-1.2114, -1.1649] | 100.0% | 100.0% |

### TLA nonbasic likelihood by reveal count

Mean across both seeds, in nats per remaining nonbasic. The bridge improves
over the format prior even at K=0 (−0.555 nats/nonbasic), before any card
has been revealed. That improvement includes changes to the learned prior
and does not show successful inference of the particular deck's colors at
K=0.

| Arm | 0 | 4 | 8 | 12 | 16 | 20 | 28 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `format` | 6.1975 | 6.1770 | 6.1582 | 6.1430 | 6.1306 | 6.1120 | 6.0682 |
| `b1-slot` | 5.9967 | 5.9770 | 5.9669 | 5.9581 | 5.9560 | 5.9447 | 5.9149 |
| `color-bridge` | 5.6425 | 5.6233 | 5.6171 | 5.6118 | 5.6113 | 5.6038 | 5.5873 |
| `b2-slot` | 5.6822 | 5.6560 | 5.6474 | 5.6392 | 5.6370 | 5.6283 | 5.6103 |
| `b2-slot-md50` | 5.6075 | 5.5884 | 5.5802 | 5.5763 | 5.5791 | 5.5710 | 5.5520 |
| `target-native` | 4.8971 | 4.8510 | 4.8386 | 4.8315 | 4.8259 | 4.8133 | 4.7797 |

### Direct arm contrasts

Negative favors the first arm. Intervals describe the same pool bootstrap
as above, now paired directly between the two arms.

| Fold | Contrast | Δ pooled IWAE [95% CI] | Δ nonbasic [95% CI] |
| --- | --- | ---: | ---: |
| TLA | `b2-slot` − `b1-slot` | -0.1875 [-0.1968, -0.1780] | -0.3173 [-0.3325, -0.3017] |
| TLA | `color-bridge` − `b2-slot` | -0.0421 [-0.0465, -0.0374] | -0.0307 [-0.0372, -0.0235] |
| TLA | `color-bridge` − `color` | -0.3218 [-0.3327, -0.3111] | -0.4593 [-0.4768, -0.4414] |
| TLA | `b1-slot` − `b1` | -0.0744 [-0.0848, -0.0642] | -0.1396 [-0.1556, -0.1244] |
| TLA | `b2-slot` − `b2` | -0.2769 [-0.2883, -0.2656] | -0.4126 [-0.4322, -0.3942] |
| TLA | `b2-slot-md50` − `b2-slot` | -0.0036 [-0.0086, +0.0014] | -0.0655 [-0.0735, -0.0576] |
| FDN | `b2-slot` − `b1-slot` | -0.2118 [-0.2197, -0.2042] | -0.3365 [-0.3481, -0.3254] |
| FDN | `color-bridge` − `b2-slot` | -0.0426 [-0.0467, -0.0385] | -0.0680 [-0.0746, -0.0614] |
| VOW | `b2-slot` − `b1-slot` | -0.2486 [-0.2578, -0.2396] | -0.4207 [-0.4357, -0.4063] |
| VOW | `color-bridge` − `b2-slot` | -0.0612 [-0.0660, -0.0562] | -0.0964 [-0.1046, -0.0879] |
| FRA | `b2-slot` − `b1-slot` | -0.3530 [-0.3644, -0.3414] | -0.5478 [-0.5662, -0.5295] |
| FRA | `color-bridge` − `b2-slot` | -0.0241 [-0.0309, -0.0176] | -0.0194 [-0.0298, -0.0093] |

<details>
<summary>TLA pooled scores for each optimizer seed</summary>

#### Seed 0

| Arm | IWAE | Basic | Nonbasic | Order KL | Basic CE | Nonbasic CE | Δ IWAE [95% CI] | Δ Nonbasic [95% CI] | IWAE gap closed | Nonbasic gap closed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `format` | 4.5360 | 1.8430 | 6.1661 | 0.0070 | 2.0359 | 6.3486 | — | — | 0.0% | 0.0% |
| `color` | 4.5354 | 1.9662 | 6.0817 | 0.0121 | 2.3296 | 6.2057 | -0.0007 [-0.0068, +0.0050] | -0.0844 [-0.0936, -0.0758] | 0.1% | 6.4% |
| `b1` | 4.5324 | 1.9735 | 6.0790 | 0.0081 | 2.2590 | 6.2068 | -0.0037 [-0.0064, -0.0009] | -0.0871 [-0.0918, -0.0826] | 0.4% | 6.6% |
| `b2` | 4.5367 | 2.0451 | 6.0378 | 0.0109 | 2.3021 | 6.2163 | +0.0007 [-0.0055, +0.0065] | -0.1283 [-0.1371, -0.1203] | -0.1% | 9.7% |
| `color-bridge` | 4.2314 | 1.8533 | 5.6487 | 0.0199 | 2.0833 | 5.9443 | -0.3047 [-0.3159, -0.2931] | -0.5174 [-0.5350, -0.4992] | 35.5% | 39.1% |
| `b1-slot` | 4.4806 | 1.9661 | 5.9923 | 0.0129 | 2.2154 | 6.1837 | -0.0555 [-0.0677, -0.0432] | -0.1738 [-0.1912, -0.1568] | 6.5% | 13.1% |
| `b2-slot` | 4.2719 | 1.9767 | 5.6385 | 0.0200 | 2.2075 | 5.9377 | -0.2642 [-0.2760, -0.2522] | -0.5276 [-0.5457, -0.5087] | 30.8% | 39.9% |
| `b2-slot-md50` | 4.2673 | 2.1097 | 5.5517 | 0.0190 | 2.3617 | 5.8673 | -0.2688 [-0.2816, -0.2562] | -0.6144 [-0.6331, -0.5952] | 31.3% | 46.4% |
| `target-native` | 3.6780 | 1.7514 | 4.8424 | 0.0061 | 1.9774 | 5.0492 | -0.8580 [-0.8702, -0.8461] | -1.3237 [-1.3426, -1.3049] | 100.0% | 100.0% |

#### Seed 1

| Arm | IWAE | Basic | Nonbasic | Order KL | Basic CE | Nonbasic CE | Δ IWAE [95% CI] | Δ Nonbasic [95% CI] | IWAE gap closed | Nonbasic gap closed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `format` | 4.5309 | 1.8652 | 6.1415 | 0.0088 | 2.0625 | 6.3144 | — | — | 0.0% | 0.0% |
| `color` | 4.5669 | 2.0638 | 6.0745 | 0.0112 | 2.4204 | 6.1731 | +0.0360 [+0.0295, +0.0422] | -0.0670 [-0.0778, -0.0560] | -4.2% | 5.2% |
| `b1` | 4.5344 | 1.8813 | 6.1339 | 0.0109 | 2.1145 | 6.2776 | +0.0035 [+0.0001, +0.0069] | -0.0076 [-0.0133, -0.0017] | -0.4% | 0.6% |
| `b2` | 4.5600 | 2.0254 | 6.0863 | 0.0114 | 2.4067 | 6.1710 | +0.0290 [+0.0224, +0.0351] | -0.0552 [-0.0660, -0.0444] | -3.4% | 4.3% |
| `color-bridge` | 4.2273 | 1.9436 | 5.5889 | 0.0188 | 2.1656 | 5.9057 | -0.3036 [-0.3149, -0.2926] | -0.5526 [-0.5702, -0.5356] | 35.6% | 42.7% |
| `b1-slot` | 4.4374 | 1.9352 | 5.9413 | 0.0131 | 2.1412 | 6.1465 | -0.0936 [-0.1037, -0.0839] | -0.2002 [-0.2158, -0.1847] | 11.0% | 15.5% |
| `b2-slot` | 4.2710 | 1.9403 | 5.6604 | 0.0193 | 2.1310 | 6.0302 | -0.2600 [-0.2719, -0.2485] | -0.4811 [-0.5005, -0.4620] | 30.5% | 37.1% |
| `b2-slot-md50` | 4.2684 | 2.0161 | 5.6163 | 0.0154 | 2.3285 | 5.8826 | -0.2626 [-0.2736, -0.2519] | -0.5252 [-0.5432, -0.5075] | 30.8% | 40.5% |
| `target-native` | 3.6775 | 1.7441 | 4.8459 | 0.0061 | 1.9317 | 5.0777 | -0.8535 [-0.8670, -0.8408] | -1.2956 [-1.3167, -1.2756] | 100.0% | 100.0% |

</details>

## What the archetype readouts saw

The attempt logs report these diagnostics at 16 reveals. Pip R² is on
target held-out pools. The prefix baseline shrinks revealed pip shares
toward the source mean using eight pseudo-reveals. Effective prototypes
are the exponential entropy of mean weights across source development
and target pools. Cross-set correlation compares centered, prototype-weighted
profiles between source and target. Set NMI measures how well the most
likely prototype identifies the set. K-means NMI uses true deck profiles
as a reference at the same prototype count.

B2-slot used 7.16–7.42 effective prototypes out of eight with profile
correlation of 0.80–0.90 at K=16. Its assignments retained more set
information than B1-slot and the true-profile reference. B1-slot actually
had higher profile correlation in four of the five runs at this reveal
count. Factoring earned its place by improving pip and deck prediction
over B1-slot, not by making set identity disappear.

| Fold | Seed | Arm | Pip R² (K=16) | Prefix pip R² | Effective prototypes (K=16) | Cross-set correlation | Set NMI | k-means NMI |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TLA | 0 | `color` | 0.3530 | 0.8431 | — | — | — | — |
| TLA | 0 | `b1` | 0.1688 | 0.8431 | 12.1916 | 0.7660 | 0.1266 | 0.0753 |
| TLA | 0 | `b2` | 0.4321 | 0.8431 | 7.3429 | 0.9005 | 0.1535 | 0.0718 |
| TLA | 0 | `color-bridge` | 0.7787 | 0.8431 | — | — | — | — |
| TLA | 0 | `b1-slot` | 0.5947 | 0.8431 | 9.6653 | 0.9210 | 0.0547 | 0.0753 |
| TLA | 0 | `b2-slot` | 0.7749 | 0.8431 | 7.1644 | 0.8966 | 0.2081 | 0.0718 |
| TLA | 0 | `b2-slot-md50` | 0.6907 | 0.8431 | 6.1433 | 0.8787 | 0.1733 | 0.0718 |
| TLA | 1 | `color` | 0.5229 | 0.8431 | — | — | — | — |
| TLA | 1 | `b1` | 0.4580 | 0.8431 | 13.2751 | 0.9050 | 0.1263 | 0.0753 |
| TLA | 1 | `b2` | 0.5158 | 0.8431 | 7.8728 | 0.8481 | 0.1491 | 0.0718 |
| TLA | 1 | `color-bridge` | 0.7735 | 0.8431 | — | — | — | — |
| TLA | 1 | `b1-slot` | 0.4728 | 0.8431 | 8.2583 | 0.8791 | 0.0799 | 0.0753 |
| TLA | 1 | `b2-slot` | 0.7825 | 0.8431 | 7.2785 | 0.8840 | 0.1667 | 0.0718 |
| TLA | 1 | `b2-slot-md50` | 0.7543 | 0.8431 | 7.2713 | 0.9317 | 0.1743 | 0.0718 |
| FDN | 0 | `color-bridge` | 0.8487 | 0.8455 | — | — | — | — |
| FDN | 0 | `b1-slot` | 0.6495 | 0.8455 | 8.1189 | 0.8986 | 0.0202 | 0.0598 |
| FDN | 0 | `b2-slot` | 0.8497 | 0.8455 | 7.3796 | 0.8924 | 0.1644 | 0.0454 |
| VOW | 0 | `color-bridge` | 0.8414 | 0.8408 | — | — | — | — |
| VOW | 0 | `b1-slot` | 0.6757 | 0.8408 | 9.1599 | 0.9552 | 0.0660 | 0.0876 |
| VOW | 0 | `b2-slot` | 0.8355 | 0.8408 | 7.4200 | 0.8624 | 0.2155 | 0.0806 |
| FRA | 0 | `color-bridge` | 0.7778 | 0.8348 | — | — | — | — |
| FRA | 0 | `b1-slot` | 0.6023 | 0.8348 | 8.2353 | 0.9238 | 0.0279 | 0.0987 |
| FRA | 0 | `b2-slot` | 0.7663 | 0.8348 | 7.2555 | 0.8032 | 0.2046 | 0.1051 |

## Discovery and cost

The bundled v1 attempt stopped after roughly 4.5 of 36 planned fits.
Its paired 2k-step matrices on 900 TLA **dev** pools measured 4.5059
nats/draw for `format` versus 4.7829 for the pooled `flat` prior (−0.2770).
The unbridged color and factored readouts still sent 39–44% of nonbasic mass
off-color in the early dev screen. These readings motivated the bridge.
They are separate from the four-set held-out comparison.

The v2 mean-centered bridge improved TLA nonbasic likelihood with
`b2-slot` versus `color-bridge` (5.6311 vs 5.6507) but worsened basic
likelihood (1.9940 vs 1.8877) across two completed seeds. Mean-centering a
bonus does not conserve eligible-card mass. V3 corrected that and used
separate positive color and type/mana-value scales for B2-slot.

The early v3 bundled rotation finished FDN but timed out on VOW, and its
retry tried to replace a registered checkpoint. TLA's first v3 attempts
also stopped before full scoring. Splitting jobs by target and reusing
milestone artifacts let the five comparison runs finish. The comparison
excludes the partial rotation. Its costs remain part of discovery.

| Etude experiment / run | Attempts | Outcome | Attributed CU | Attributed USD |
| --- | ---: | --- | ---: | ---: |
| `cross_set_deck_belief/e0-tla@0` | 1 | stopped | 1.861989 | 0.186199 |
| `cross_set_deck_belief/e0-tla-s0@0` | 2 | succeeded | 2.262163 | 0.226216 |
| `cross_set_deck_belief/e0-tla-s1@0` | 2 | succeeded | 2.275795 | 0.227579 |
| `cross_set_deck_belief/e0-tla-s2@0` | 2 | failed | 2.200191 | 0.220019 |
| `cross_set_deck_belief/e0-tla-s3@0` | 2 | failed | 2.201001 | 0.220100 |
| `cross_set_deck_belief_v3/e0-rotate-s0@0` | 2 | failed | 1.973393 | 0.197339 |
| `cross_set_deck_belief_v3/e0-tla-s0@0` | 3 | succeeded | 2.524362 | 0.252436 |
| `cross_set_deck_belief_v3/e0-tla-s1@0` | 3 | succeeded | 2.497567 | 0.249757 |
| `cross_set_deck_belief_v3/e0-fdn-s0@0` | 1 | succeeded | 0.565460 | 0.056546 |
| `cross_set_deck_belief_v3/e0-vow-s0@0` | 2 | succeeded | 1.075862 | 0.107586 |
| `cross_set_deck_belief_v3/e0-fra-s0@0` | 1 | succeeded | 0.617618 | 0.061762 |
| **Completed v3 comparison** | 10 | — | **7.280868** | **0.728087** |
| **Full discovery, including completed v3** | 21 | — | **20.055401** | **2.005540** |

Totals use unrounded Etude launcher `units` and `usd` at the run level,
not job caps or a reconstruction from hours on a shared G4. The v1
subtotal is 1.861989 CU (USD 0.186199), v2 including the two failed seeds
is 8.939151 CU (USD 0.893915), and all v3 including the partial rotation
is 9.254261 CU (USD 0.925426). R2 outcome and attempt records verify run
state, retries and revisions, but do not expose invoice charges.

## Reproducing the readout

The run addresses in the cost table are relative to `r2://manabot/jobs/`.
Use Etude SDK 0.5.3 with S3 storage. The completed runs have
`outcome.json` state `finished`. Attempt writers tie the v3 comparison
to the mass-conserving bridge at `4e08440369` and the per-target jobs at
`f9511b1709`. V1 used `0aed41b1d2` and v2 used `8c85d9909f`.

Each learned score matrix is at
`out/<target>/held-out/<target>/<arm>/seed-<optimizer-seed>.npz` under its
run root. TLA's Uniform and EM scores are in `exact.npz` beside the arm
directories. V1 dev scores are in `out/tla/dev/tla/{flat,format}/seed-0.npz`.
Pair arrays on pool ID and reveal count before dividing losses by draw
counts. The published diagnostics come from the `revealed-only` rows in
the R2 attempt logs. Etude also retains the selected checkpoint,
scores, pairs and diagnostics in the `eval/checkpoint_selection`,
`eval/score_rows`, `eval/paired_deltas` and
`eval/archetype_diagnostics` tables.

The [experiment declaration](../cross_set_deck_belief.py) includes a
bounded synthetic CPU smoke for the fit, checkpoint and readout path.

```sh
uv run --extra artifacts python -m experiments.cross_set_deck_belief --smoke
```

For new comparisons, the per-target jobs cap each run at USD 0.75 and
three attempts, with time limits of 2.5 hours for TLA and 1.5 hours per
rotation set. Quote against the intended source revision on a packed
`colab-g4-s8` host with sufficient lease time.

```sh
uv run etude launch experiments/cross_set_deck_belief.py --revision <COMMIT> \
  --rent colab-g4-s8 --source r2://manabot/jobs --quote
```
