# How useful is Forge as an external opponent?

This preliminary pilot asks whether Manabot can play a useful external strength
test against Forge's stock AI without giving the referee too many decisions on
Manabot's behalf. The working expectation is that the FDN champion scores above
`native-v4`, and that the native reconstruction control shows a smaller gap
than the gap between seats in Forge. Results from a single checkpoint and one
deck format would not establish a general strength ranking.

## Frozen method

- Fifty distinct held-out Foundations trophy mains from `mtg540/pools-v1`, with
  seed `60401`. Both seats play the same main in each pair, then swap seats.
  Use the same deck schedule in both Forge arms and both native controls.
- Forge `2.0.16`, Monte Carlo off. The candidates are `native-v4` and
  `tla_fdn_champion/w384l8@65501` at update 800 with seeded sampling and closed
  decklists. Each plays 100 Forge games. In the native control, play the same
  100 seatings against `native-v4` live and rebuilt from the same starting
  deals. No PIMC.
- The strongest confound is that Forge can play both sides of a decision.
  Report its delegated prompts and payments separately, the result among
  games without fallbacks, offer agreement, and the native reconstruction gap
  beside each Forge score. Report timeouts separately from terminal draws.
  Treat Forge legs as seat-swapped, not mirrored, unless the referee verifies
  mirrored opening deals.
- One off-host Etude attempt, capped at $3.00 and two hours. Record actual
  launcher cost and confirm release of the rental. The frozen input digests
  and job declaration live in
  [`forge_external_eval_pilot.py`](../forge_external_eval_pilot.py).

No scored pilot results yet.
