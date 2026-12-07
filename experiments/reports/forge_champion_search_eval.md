# Does search help the champion against Forge?

We expect the u1868 champion to gain more from `flat_mirror` in native live
games than in Forge. Reconstructing a Forge decision loses some rule state,
including executable stack abilities, so the policy searches fewer positions
and its rollouts may be less faithful. We will measure search minus raw with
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
prompts and made 1,183 delegated payments. The search arm did not score. A
rollout exposed the anonymous token definition sentinel as a catalog ID in
a continuation target after the token departed. Adding the one-based column
offset made the value too large for the packed observation. The recovery
job plays only search on the same schedule. Neither the completed raw-open
games nor the closed pilot are rerun.

## TLA and random-pool schedule

The TLA matrix uses the same 50-pair schedule size, seed and settings as the
new Foundations arms. All 873 held-out trophy mains passed deck screening
against Managym and Forge 2.0.16, covering 300 distinct cards. No Forge script
contained a TODO or FIXME marker in the audit. `Destined Confrontation` was
the only card with Forge's `AI:RemoveDeck` tag. Deck eligibility does not
establish prompt fidelity. We will use the actual fallback, legal-option and
translation counts to assess that.

The random-pool slice plays 15 FDN and 15 TLA two-color decks, both seats per
deck, with 23 screened spells and 17 basics. All four arms play Forge.
The raw-open and search arms also play the native reconstruction control. This
slice is a preliminary check on generalization beyond human trophy decks.
