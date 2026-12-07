# How useful is Forge as an external opponent?

This preliminary pilot asks whether Manabot can play a useful external strength
test against Forge's stock AI without giving the referee too many decisions on
Manabot's behalf. The first off-host attempt completed its heuristic arm but
lost the checkpoint connection during a cold CUDA compile. The working
expectation is that the FDN champion scores above
`native-v4`, and that the native reconstruction control shows a smaller gap
than the gap between seats in Forge. Results from a single checkpoint and one
deck format would not establish a general strength ranking.

## Frozen method

- Fifty distinct held-out Foundations trophy mains from `mtg540/pools-v1`, with
  seed `60401`. Both seats play the same main in each pair, then swap seats.
  Use the same deck schedule in both Forge arms and both native controls.
- Forge `2.0.16`, Monte Carlo off. The candidates are `native-v4` and the
  joint FDN+TLA champion at total update 1,868, with seeded sampling and closed
  decklists. Its earlier native-v4 scores were 70.34% on FDN and 71.09% on TLA.
  Expect it to outscore the heuristic against Forge as well. Each seat plays
  100 Forge games. The native control plays the same 100 seatings against
  `native-v4` live and rebuilt from the same starting deals. No PIMC.
- The strongest confound is that Forge can play both sides of a decision.
  Report its delegated prompts and payments separately, the result among
  games without fallbacks, offer agreement, and the native reconstruction gap
  beside each Forge score. Report timeouts separately from terminal draws.
  Treat Forge legs as seat-swapped, not mirrored, unless the referee verifies
  mirrored opening deals.
- One off-host Etude run, capped at $3.00 and two hours including recovery.
  Record launcher cost and rental disposition. The frozen input digests
  and job declaration live in
  [`forge_external_eval_pilot.py`](../forge_external_eval_pilot.py).

## What the fixtures show

Both engines recognized the cards in all 1,655 held-out trophy mains. The
four-game heuristic smoke kept the same 1–3 outcome after eliminating five
false combat fallbacks. On one held-out deck the earlier u800 champion split
two Forge games, with zero translation errors and nine counted fallbacks in
121 prompts after excluding empty priority windows.
Four were trigger-target choices, three were trigger orders, and two were
combat-damage assignments. Forge also made 15 mana payments on the champion's
behalf. In the native control on that deck, 152 of 154 projected choices
agreed. The rebuilt seat used live policy for 21 decisions, including 14
payment continuations and four hidden stack sources. Both control arms lost
both games. These are wiring checks, not pilot win rates.

The u1868 checkpoint won both Forge legs on that deck. Forge took over 10 of
140 prompts, including two rejected reconstructions, and made 17 mana
payments. Both native control arms went 1–1 and agreed on 72 of 77 projected
choices. The two Forge wins are not a strength estimate.

## Off-host admission

The original protocol was frozen at `f7ea77527a`. On December 7 UTC, the first
RunPod preflight failed because the Etude controller could not access the
provider key. Colab L4 (`39a3d5f0b58d`) and two-slot G4 (`c1c4115d5963`) returned HTTP 503 for
capacity at assignment. The existing shared G4 was quoted at $0.27 for the
run, but filled before admission (`29031317e642`). None of the launches acquired
a new machine or started a job. Before the first scored game, the checkpoint
was replaced with `g4_champion_credit/champion-u4000@65501` raw update 200
(1,668 + 200 = 1,868 total). The seed, seatings, and cost cap stay the same.
With the provider and storage credentials forwarded to the controller over SSH,
Etude quoted the two-slot RunPod L4 at $1.55 under the $3 cap.

On December 7 UTC, launch `5bca91cd3fa4` at `416d225b52` completed all 100
heuristic games (38 wins, 62 losses, Wilson 95% CI 29.1–47.8%). Forge took
over 1,221 of 10,754 nontrivial prompts (11.35%). On the first u1868
mulligan, Forge hit its 30-second reply deadline while the Torch process
compiled the CUDA forward. There were no checkpoint or native-control
receipts from this attempt. Etude automatically deleted that rental. Eager
checkpoint inference is now the Forge default, with the original decision
deadline, seed, and inputs unchanged.

The search arm is separate. Physical rollouts from a rebuilt Forge position
cannot resolve opaque triggers and activated abilities already on the stack.
A search score would require counting where the position admits valid rollouts
and matching that same restriction in the native reconstruction control. Task
`d65f06` owns that follow-up.
