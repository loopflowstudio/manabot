# Does search help the champion against Forge?

End-of-turn search raised u1868's score against Forge from 53% to 65% on
Foundations trophy decks. The paired gain was **12 percentage points**
across 50 deals [95% interval 2 to 22 pp]. The same search gained 11 pp
against live native-v4 and 4 pp when choosing from rebuilt positions.
In Forge, search played 1.49 games per minute versus 9.16 for raw open.
On Avatar trophy decks, search scored 60% against Forge versus 53% for
raw open, a gain of 7 pp [−2, +16] on matched openings. That comparison
also includes the controller fix used by the recovered search run.
Keep end-of-turn search as the strength arm for Forge comparisons and
raw open as its baseline. On Avatar the search gain was larger inside
Managym, at 19 pp live and 18 pp rebuilt against native-v4.
Across 30 random-pool deals, search scored 63.3% against Forge versus
51.7% for raw open, a gain of 11.7 pp [1.7, 23.3]. The random-pool Forge
search includes an observation fix. The 2,880 games in the clean trophy
and random-pool matrices all finished within the clock.

## Trophy deck results

Each cell schedules 50 trophy decks, with the policy playing both seats. Scores
include half a point for a terminal draw. Square brackets give Wilson 95%
intervals. The paired comparisons below resample whole deals when both seats
finish and their opening digests agree across arms.

| Set | Policy | Forge AI | Native-v4 live | Native-v4 rebuilt |
| --- | --- | ---: | ---: | ---: |
| FDN | Native-v4 | 41% [31.9, 50.8] | 50% [40.4, 59.6] | 49% [39.4, 58.7] |
| FDN | u1868 raw, closed | 61.5% [51.7, 70.4] | 67% [57.3, 75.4] | 66% [56.3, 74.5] |
| FDN | u1868 raw, open | 53% [43.3, 62.5] | 68% [58.3, 76.3] | 66% [56.3, 74.5] |
| FDN | u1868 end-of-turn, open | 65% [55.3, 73.6] | 79% [70.0, 85.8] | 70% [60.4, 78.1] |
| TLA | Native-v4 | 44% [34.7, 53.8] | 48% [38.5, 57.7] | 37% [28.2, 46.8] |
| TLA | u1868 raw, closed | 55% [45.2, 64.4] | 72% [62.5, 79.9] | 59% [49.2, 68.1] |
| TLA | u1868 raw, open | 53% [43.3, 62.5] | 60% [50.2, 69.1] | 53% [43.3, 62.5] |
| TLA | u1868 end-of-turn, open | 60% [50.2, 69.1] | 79% [70.0, 85.8] | 71% [61.5, 79.0] |

Against Forge on FDN, end-of-turn search gained **12 pp [2, 22]** over
matched raw open. Both seat legs reproduced their pre-mulligan openings
across all 50 deals. All 100 search games finished without a timeout.
Against native-v4, search gained **11 pp [4, 19]** live and **4 pp [−3, 12]**
rebuilt, each on 50 matched deals. Rebuilding cost 9 pp [3, 15] with search
and 2 pp [−2, 6] with raw open. The paired change in the rebuilt-minus-live
gap was −7 pp [−14, 0]. All 200 native search games finished within the clock.

Against Forge on TLA, all 100 search games finished within the clock and
matched the pre-mulligan openings of the raw-open control. The paired
**+7 pp [−2, +16]** compares search with controller-correct battlefield
indexing against raw open from before the fix. Pairing accounts for the
opening deal. The revision difference limits attribution to search alone.

Against native-v4 on TLA, search gained **19 pp [12, 26]** live and
**18 pp [10, 26]** rebuilt on 50 matched deals each. Reconstruction cost
8 pp [1, 16] with search and 7 pp [−1, 15] with raw open. The paired change
in the rebuilt-minus-live gap was −1 pp [−11, +9]. Thus the larger native
search gain on TLA carried through the native reconstruction control.
The Forge reconstruction and opponent differ from this control, and the
comparison cannot assign Forge's smaller gain to either one. All 2,400
games in the trophy matrix finished within the clock.

All 1,800 baseline games finished within the clock. One FDN raw-closed game
against Forge ended in a draw. Against Forge, opening decklists moved raw
scores by −8.5 pp [−18.5, +1.0] on FDN and −2 pp [−11, +7] on TLA. Both
comparisons use 50 matched pre-mulligan deals. The native disclosure intervals
are unpaired because the native digest includes the disclosure setting.

| Set | Raw open minus raw closed, native live | Native rebuilt | Raw-open rebuilt minus live |
| --- | ---: | ---: | ---: |
| FDN | +1 pp [−11.8, +13.8] | 0 pp [−12.9, +12.9] | −2 pp [−6, +2] |
| TLA | −12 pp [−24.6, +1.1] | −6 pp [−19.3, +7.6] | −7 pp [−15, +1] |

## Bridge fidelity and speed

| Set | Forge arm | Fallbacks | Delegated payments | Executable stack abilities | Prompts with opaque stack items | Terminal games/min |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FDN | Native-v4 | 238/9,930 (2.40%) | 120 | 470/541 (86.88%) | 82/9,807 (0.84%) | 25.84 |
| FDN | u1868 raw, closed | 275/8,903 (3.09%) | 1,151 | 410/464 (88.36%) | 57/8,756 (0.65%) | 7.92 |
| FDN | u1868 raw, open | 238/8,937 (2.66%) | 1,082 | 333/393 (84.73%) | 66/8,775 (0.75%) | 9.16 |
| FDN | u1868 end-of-turn, open | 246/8,511 (2.89%) | 1,123 | 337/378 (89.15%) | 43/8,359 (0.51%) | 1.49 |
| TLA | Native-v4 | 397/10,876 (3.65%) | 164 | 545/793 (68.73%) | 270/10,589 (2.55%) | 20.13 |
| TLA | u1868 raw, closed | 659/9,926 (6.64%) | 1,216 | 500/707 (70.72%) | 242/9,579 (2.53%) | 7.45 |
| TLA | u1868 raw, open | 576/9,496 (6.07%) | 1,047 | 489/699 (69.96%) | 240/9,152 (2.62%) | 8.31 |
| TLA | u1868 end-of-turn, open | 568/8,497 (6.68%) | 1,134 | 424/616 (68.83%) | 226/8,164 (2.77%) | 1.35 |

Unmatched priority offers were the largest FDN fallback category on the
raw-open baseline (60/238), followed by combat damage assignment (37),
zone-change selection (33), and trigger confirmation (23). Each arm opened
on the same deals. Opponent choices and policy actions after the opening
hands can change these prompt counts.

TLA raw open had more bridge loss than FDN raw open. In TLA, 217 of 576
fallbacks were on unsupported prompts and 196 were unmatched priority
offers. Another 63 followed position rejection and 58 followed unmatched
pending triggers. For TLA search, the same categories accounted for
216, 162, 63 and 50 of 568 fallbacks, respectively.

On a floor skip, the search arm plays the highest-prior action. Raw open
samples from the prior, so the measured lift includes that choice as well as
the rollouts. Search ran at 3,050 of 10,863 recorded decisions on FDN.
The prior floor accounted for 7,019 skips, the mana-payment gate for 581,
opaque stacks for 45, and truncated continuations for 168. The two
reconstruction-loss reasons account for about 2% of decision steps. Search
played about one-sixth as many games per minute as the raw-open control.
On TLA, search ran at 3,103 of 10,363 decisions. The prior floor accounted
for 6,063 skips, the mana-payment gate for 835, opaque stacks for 233 and
truncated continuations for 129. Position loss accounted for 3.5% of TLA
decision steps.

The native control checks each resolved ability against the live stack.
Combined throughput includes the live decisions used to check action
agreement and to continue after projection failure in the rebuilt arm.

| Set | Native control arm | Stack ability agreement | Opaque abilities | Terminal games/min |
| --- | --- | ---: | ---: | ---: |
| FDN | Native-v4 | 511/511 | 43 | 2,117.83 |
| FDN | u1868 raw, closed | 427/427 | 49 | 13.92 |
| FDN | u1868 raw, open | 459/459 | 51 | 13.00 |
| FDN | u1868 end-of-turn, open | 381/381 | 30 | 1.60 |
| TLA | Native-v4 | 715/715 | 301 | 1,368.25 |
| TLA | u1868 raw, closed | 643/643 | 298 | 10.66 |
| TLA | u1868 raw, open | 651/651 | 258 | 10.38 |
| TLA | u1868 end-of-turn, open | 659/659 | 335 | 1.01 |

In FDN native play, live search ran at 3,426 of 9,728 recorded decisions.
Rebuilt search ran at 2,539 of 7,718 projected steps and skipped 30 with
opaque stack items.
On TLA, live search ran at 4,098 of 11,652 decisions and rebuilt search
ran at 3,012 of 10,418 projected steps, with 297 opaque-stack skips.

## Random-pool results

This preliminary slice uses 15 FDN and 15 TLA deals, each played in both
seats. All 480 games finished within the clock. Scores use Wilson 95%
intervals. The native-v4 controls were run for raw open and search.

| Set | Policy | Forge AI | Native-v4 live | Native-v4 rebuilt |
| --- | --- | ---: | ---: | ---: |
| FDN | Native-v4 | 43.3% [27.4, 60.8] | — | — |
| FDN | u1868 raw, closed | 60.0% [42.3, 75.4] | — | — |
| FDN | u1868 raw, open | 43.3% [27.4, 60.8] | 63.3% [45.5, 78.1] | 63.3% [45.5, 78.1] |
| FDN | u1868 end-of-turn, open | 56.7% [39.2, 72.6] | 76.7% [59.1, 88.2] | 70.0% [52.1, 83.3] |
| TLA | Native-v4 | 36.7% [21.9, 54.5] | — | — |
| TLA | u1868 raw, closed | 56.7% [39.2, 72.6] | — | — |
| TLA | u1868 raw, open | 60.0% [42.3, 75.4] | 60.0% [42.3, 75.4] | 56.7% [39.2, 72.6] |
| TLA | u1868 end-of-turn, open | 70.0% [52.1, 83.3] | 63.3% [45.5, 78.1] | 53.3% [36.1, 69.8] |
| Pooled | Native-v4 | 40.0% [28.6, 52.6] | — | — |
| Pooled | u1868 raw, closed | 58.3% [45.7, 69.9] | — | — |
| Pooled | u1868 raw, open | 51.7% [39.3, 63.8] | 61.7% [49.0, 72.9] | 60.0% [47.4, 71.4] |
| Pooled | u1868 end-of-turn, open | 63.3% [50.7, 74.4] | 70.0% [57.5, 80.1] | 61.7% [49.0, 72.9] |

The search lifts below use matching openings in both seats and paired
95% intervals. Raw open completed all 60 Forge games before the fix for
anonymous objects in library observations. The fix let search finish the
rollout that had overflowed the packed encoder. Each set contributes 15
pairs to the pooled estimate.

| Set | Forge AI | Native-v4 live | Native-v4 rebuilt |
| --- | ---: | ---: | ---: |
| FDN | +13.3 pp [0.0, 30.0] | +13.3 pp [−3.3, +30.0] | +6.7 pp [−6.7, +20.0] |
| TLA | +10.0 pp [−6.7, +26.7] | +3.3 pp [−10.0, +16.7] | −3.3 pp [−10.0, 0.0] |
| Pooled | +11.7 pp [1.7, 23.3] | +8.3 pp [−3.3, +20.0] | +1.7 pp [−5.0, +8.3] |

Against Forge, opening the decklists moved the raw score by −6.7 pp
[−18.3, +5.0] across 30 pairs, with −16.7 pp [−33.3, 0.0] on FDN and
+3.3 pp [−10.0, +16.7] on TLA. Against native-v4, reconstruction moved the
pooled score by −1.7 pp [−11.7, +6.7] for raw open and −8.3 pp
[−15.0, −1.7] for search. The paired change in the rebuilt-minus-live gap
was −6.7 pp [−16.7, +3.3].

| Forge arm, pooled | Fallbacks | Delegated payments | Executable stack abilities | Opaque stack prompts | Terminal games/min |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native-v4 | 210/4,966 (4.23%) | 30 | 204/323 (63.16%) | 132/4,854 (2.72%) | 25.54 |
| u1868 raw, closed | 317/4,336 (7.31%) | 543 | 211/325 (64.92%) | 133/4,167 (3.19%) | 12.79 |
| u1868 raw, open | 336/4,367 (7.69%) | 514 | 179/284 (63.03%) | 122/4,195 (2.91%) | 12.00 |
| u1868 end-of-turn, open | 356/4,773 (7.46%) | 560 | 221/366 (60.38%) | 172/4,557 (3.77%) | 1.61 |

Against Forge, search ran on 1,824 of 5,588 decisions. Opaque stacks and
truncated continuations accounted for 185 and 83 skips. TLA supplied 155
of 172 search prompts with opaque stack items. The bridge executed 149 of
277 TLA stack abilities and 72 of 89 FDN stack abilities. The largest
sources of fallback in the pooled search arm were unsupported prompts
(184) and unmatched priority offers (125).

The native reconstruction agreed on 238/238 executable stack abilities
for raw open and 242/243 (99.59%) for search. It left 71 and 49 abilities
opaque, respectively. Throughput across the two native arms was 20.16
games/min for raw open and 1.86 for search.

## Benchmark setup

The December 7 rerun uses the [Forge bridge with executable stack abilities](https://github.com/loopflowstudio/manabot/pull/891)
and the [confirmed u1868 search arm](search_u1868_meta.md). Search uses beta
0.05, 32 worlds per retained offer, the next turn boundary with a depth cap of
48, the `no_mana_payment` gate, and one rollout thread. We expect more of the
native live search gain to carry over to Forge as rebuilt positions become
more faithful. The new jobs replay all baselines and search arms under the
same bridge, 600-second clock, and 50-pair trophy schedule starting at seed
`60401` in each set. The $15 cap includes the initial Foundations spend.
On fresh FDN and TLA deals in the native search study, end-of-turn search
scored 60.9% against sampled u1868. [Native search study](search_u1868_meta.md)

All 873 held-out TLA trophy mains passed deck screening
against Managym and Forge 2.0.16, covering 300 distinct cards. No Forge script
contained a TODO or FIXME marker in the audit. `Destined Confrontation` was
the only card with Forge's `AI:RemoveDeck` tag. Deck eligibility does not
establish prompt fidelity. We will use the actual fallback, legal-option and
translation counts to assess that.

The random-pool slice is a preliminary check on generalization beyond human
trophy decks. Each two-color deck contains 23 screened spells and 17 basics.
The pinned sampler alternates FDN and TLA starting at seed `60401`.

## Original Foundations pilot

We expect the u1868 champion to gain more from `flat_mirror` in native live
games than in Forge. Reconstructing a Forge decision can leave stack abilities
opaque or truncate a resolving effect. Those losses reduce the positions
eligible for search. We will measure search minus raw with
open decklists, the same champion, eager CUDA bf16, a 600-second game clock,
and identical schedules against Forge 2.0.16 and native-v4. The native control
also rebuilds positions before choosing, which helps separate reconstruction
loss from differences between opponents. Raw open minus raw closed measures
the disclosure effect separately. The experiment cap is **$15** across the
FDN, TLA, and random-pool slices.

The first slice plays 50 held-out Foundations trophy decks, both seats per
deck, starting at seed `60401`. The search budget is 96, depth is 12, beta is
0.02, and search uses one rollout thread. We reuse the closed raw and native-v4
results from the [Forge pilot](forge_external_eval_pilot.md). Those games used
a 120-second clock and had zero timeouts. Only the newly played raw-open and
search arms are used to measure search lift.

On December 7 UTC, Etude submission `2b22cd0df3b5` ran both jobs on one L4.
Raw open against Forge scored 56–44 (56.0%, Wilson 95% interval 46.2–65.3%)
with zero timeouts. The receipt matches all 100 seat/deck/seed keys and both
input digests from the closed pilot. Forge handled 15.5% of nontrivial
prompts and made 1,183 delegated payments. The initial search run failed. A
rollout exposed the anonymous token definition sentinel as a catalog ID in
a continuation target after the token departed. Adding the one-based column
offset made the value too large for the packed observation. The recovery
job played only search on the same schedule. Neither the completed raw-open
games nor the closed pilot were rerun.

The recovery scored 54–46 with zero timeouts (54.0%, Wilson 95% interval
44.3–63.4%). Search was **−2.0 percentage points** against matched raw open
(unpaired 95% interval −15.5 to +11.6 pp). The seat, deck and seed keys match,
but Forge did not establish identical opening deals across arms. Throughput
fell from 14.05 to 3.37 games/min. Search ran on 3,526 of 10,826 recorded
decisions. The floor skipped 6,287, opaque stacks skipped 526, and
delegated payments skipped 487. Forge took over 15.5% of nontrivial prompts
in both arms. These games do not establish a strength gain from search.

The native-v4 control completed all 50 paired deals per arm, with matching
opening digests and no timeouts. Search improved the live score from 68% to
70% (+2 pp, paired 95% interval −7 to +11 pp) and the rebuilt score from 66%
to 67% (+1 pp, −8 to +10 pp). The reconstruction gap was −2 pp for raw
open and −3 pp for search. The live arm searched 3,415 decisions and recorded
no opaque-stack skips. The rebuilt arm searched 2,629 decisions and skipped
362 opaque stacks. Throughput across both control arms fell from 20.17 to
2.57 games/min. The native point estimates are more favorable than Forge's,
but the intervals do not distinguish a reconstruction penalty on search lift.

Etude confirmed delivery and the L4 was deleted on December 7 UTC. The
settled launcher charge for the new Foundations runs was $0.95, including
the failed Forge search and its recovery.

## Provenance

The clean FDN baselines ran at `db02bad23dde` as
`forge_champion_search_eval/fdn-clean-raw-forge@60401` and
`forge_champion_search_eval/fdn-clean-raw-control@60401`. Etude delivered all
six receipts and confirmed deletion of `rp-l4-s2-212a75d92a70`. It recorded
about $0.40 for the shared rental.

`forge_champion_search_eval/fdn-clean-search-forge@60401` delivered
`fdn-search-forge.json` at the same revision. Its SHA-256 is
`aaa2c8a84888134d4511a81076e92dd5d25e021dbe1c5026ae97f07110e17cf0`.
The three TLA Forge baselines also delivered under that revision in
`forge_champion_search_eval/tla-clean-raw-forge@60401`.
The native baselines delivered in
`forge_champion_search_eval/tla-clean-raw-control@60401`.
`forge_champion_search_eval/fdn-clean-search-control@60401` delivered
`fdn-search-control.json` with SHA-256
`92415a623eccd28ffeb5c21d1aa080bdd6e3608d48a61c65ea5b000c053772c0`.
Etude confirmed deletion of `rp-l4-s2-58843d558fb4` at 01:53:51 UTC
on December 8. Etude recorded $1.4751 billed for the shared rental across
those four jobs, bringing cumulative spend including the pilot to $2.82.

On December 8 UTC, `tla-clean-search-forge@60401` failed before delivery
when a rollout offered the activation of Watery Grasp to its owner while
another player controlled it. The rebuilt permanent's battlefield entry now
follows its controller. The focused fixture checks priority on both sides
and steps the controller's offered activation. The Forge recovery at
`03e4921b19f1` backports this fix to the scoring revision and replays the
same 50 search pairs. It delivered `tla-search-forge.json` with SHA-256
`85e1077b0f06f5d616f75f84101ba42229908eb179f5820b8e2051229c2eecc0`.
`forge_champion_search_eval/tla-clean-search-control@60401` ran at the
original revision and delivered `tla-search-control.json` with SHA-256
`5a4fd7e656189fe6618a6a31dbcc10dbd93985621d11e2bd75063c3d63383966`.
Etude confirmed deletion of `rp-l4-s2-edc2f59d0a68` at 05:23:26 UTC
on December 8. The settled charge of $2.0838 includes the failed Forge search.
Etude reported $10.15 committed against the $15 limit after reserving $5.25
for the random-pool jobs.
Both random-pool jobs use the recovered scoring revision. RunPod had no L4
capacity at admission, so Etude moved the queued runs to the shared L40S
template before either attempted to score.

On December 8 UTC, `random-clean-forge@60401` delivered all three Forge
baselines before search failed in a native rollout. A token without a catalog
definition entering the library during spell resolution reproduced the same
error. Inspecting its temporary position or counting it in the unseen deck
sent the anonymous definition sentinel to an integer column outside its
range. The observation now keeps only catalog definitions in those counts.
The focused engine test covers the hidden and revealed positions.
`random-clean-search-forge-recovery@60401` replays only the missing arm on the
same L40S. The recovery source `781d88b7db2b` preserves the dependency lock
and adds the observation fix and the search-only job declaration.
It delivered `random-search-forge.json` with SHA-256
`cd47bf7916a3282ae1959f71d95e6340549baf5b982bff2de46cc6114b11df9a`.
`random-clean-control@60401` delivered both native-control receipts from
`03e4921b19f1`. Across the clean matrices, Etude verified 22 artifact digests.
Etude confirmed deletion of `rp-l40s-s6-a0181da1341f` at 07:34:57 UTC
on December 8 and recorded a settled L40S charge of $0.8416. The five
rentals billed $5.7486 in total, including the original pilot and the TLA
trophy and random-pool recoveries. Etude attributed $5.73 to the experiment's
$15 cap.
