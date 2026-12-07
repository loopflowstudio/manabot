# Does search help the champion against Forge?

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

## Foundations run log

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

## Foundations and TLA rerun on the rebuilt bridge

The December 7 rerun uses the [Forge bridge with executable stack abilities](https://github.com/loopflowstudio/manabot/pull/891)
and the [confirmed u1868 search arm](search_u1868_meta.md). Search uses beta
0.05, 32 worlds per retained offer, the next turn boundary with a depth cap of
48, the `no_mana_payment` gate, and one rollout thread. We expect more of the
native live search gain to carry over to Forge as rebuilt positions become
more faithful. The new jobs replay all baselines and search arms under the
same bridge, 600-second clock, and 50-pair trophy schedule starting at seed
`60401` in each set. The $15 cap includes the initial Foundations spend.

All 873 held-out TLA trophy mains passed deck screening
against Managym and Forge 2.0.16, covering 300 distinct cards. No Forge script
contained a TODO or FIXME marker in the audit. `Destined Confrontation` was
the only card with Forge's `AI:RemoveDeck` tag. Deck eligibility does not
establish prompt fidelity. We will use the actual fallback, legal-option and
translation counts to assess that.

The random-pool slice, if budget allows, plays 15 FDN and 15 TLA two-color decks, both seats per
deck, with 23 screened spells and 17 basics. All four arms play Forge.
The raw-open and search arms also play the native reconstruction control. This
slice is a preliminary check on generalization beyond human trophy decks.
