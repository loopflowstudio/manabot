# How useful is Forge as an external opponent?

The joint FDN+TLA champion scored **56.5% against Forge's stock AI** on 100
held-out Foundations games. The `native-v4` heuristic scored **38.0%** on the
same deck schedule. The champion's fallback rate was nearly twice the
heuristic's, and the native reconstruction control did not finish.
Keep Forge as an opt-in external check and a way to find bridge gaps. Don't use
this pilot by itself to rank policies or estimate how much strength the bridge
loses.

## What played out

| Seat against Forge | W–L–D | Score (Wilson 95% CI) | Fallbacks | Games without a fallback or translation error | Games/min |
| --- | ---: | ---: | ---: | ---: | ---: |
| `native-v4` | 38–62–0 | 38.0% (29.1–47.8%) | 1,221 / 10,754 (11.35%) | 1 win in 5 | 18.39 |
| Champion u1868, raw | 56–43–1 | 56.5% (46.7–65.8%) | 2,206 / 9,796 (22.52%) | 3 wins in 5 | 7.68 |

All 200 games reached a terminal result. The seats swapped on each deck, but
the opening deals were not verified as mirrored. The champion scored 18.5
points higher on this schedule. The five clean games per seat are too few and
too selective to tell us how much of that gap comes from the policy alone.

Among measured legal menus, the bridge covered 81.2% of Forge offers for the
heuristic and 80.1% for u1868. Forge matched 95.4% and 94.8% of native offers,
respectively. The largest gaps were rejected priority positions (216 heuristic,
832 u1868), spells needing multiple target groups (211, 426), and unsupported
trigger targets (162, 150). These stop the candidate from making actual cast
and targeting decisions, even when most of the surrounding menu translates.
The bridge logged 246 and 925 translation errors, respectively. Forge also
chose mana payments for u1868 1,356 times. Payments are outside the fallback
denominator, including in the five otherwise clean champion games.

The native heuristic reconstruction control stopped when the Rust projection
indexed a stale object appearance. It delivered no score, and the champion's
native control did not start. The expected small live-versus-rebuilt gap
remains untested on this schedule. The next useful comparison is to make the
projector handle departed references without panicking, then finish both
native controls on these same deck and seat assignments. On the Forge side,
split the broad position rejection count by cause before prioritizing wire
changes. A fixture already reproduces one cause in Forge's synthetic command
zone effects, but the pilot did not attribute every rejection to it.

## Frozen method

- Fifty distinct held-out Foundations trophy mains from `mtg540/pools-v1`, with
  seed `60401`. Both seats play the same main in each pair, then swap seats.
  Use the same deck schedule in both Forge arms and both native controls.
- Forge `2.0.16`, Monte Carlo off. The candidates are `native-v4` and the
  joint FDN+TLA champion at total update 1,868, with seeded sampling and closed
  decklists. Its earlier native-v4 scores were 70.34% on FDN and 71.09% on TLA.
  We expected it to outscore the heuristic against Forge as well. Each seat plays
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

On December 7 UTC, launch `5bca91cd3fa4` at `416d225b52` completed the 100
heuristic games. On the first u1868 mulligan, Forge hit its 30-second reply
deadline while Torch compiled the CUDA forward. Eager checkpoint inference
is now the Forge default. The explicit resume `95f5f0347301` at `639bcbe768`
kept the decision deadline, seed, inputs, and cumulative cap unchanged. The
table uses only the resumed attempt's verified `heuristic-forge.json` and
`checkpoint-forge.json` from `forge_external_eval_pilot/pilot@60401`; the
first attempt's heuristic scores were not pooled in.

Etude reported about $0.36 in cumulative run spend at terminal status. It
automatically deleted the first L4. The second (`rp-l4-s2-318f6742e90a`) was
still available at the last check and was left alone for possible reuse, so
its rental was not yet settled.

The search arm is separate. Physical rollouts from a rebuilt Forge position
cannot resolve opaque triggers and activated abilities already on the stack.
A search score would require counting where the position admits valid rollouts
and matching that same restriction in the native reconstruction control. Task
`d65f06` owns that follow-up.
