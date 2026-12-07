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
