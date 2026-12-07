# How useful is Forge as an external opponent?

The joint FDN+TLA champion scored **56.5% against Forge's stock AI** on 100
held-out Foundations games. The `native-v4` heuristic scored **38.0%** on the
same deck schedule. Rebuilding visible positions inside Managym cost one
point for the heuristic and two for the champion on this sample, with
uncertainty spanning no loss. Forge took over nearly twice as often for the
champion as for the heuristic. Keep Forge as an opt-in external check and a
way to find bridge gaps. This preliminary pilot cannot rank the policies by
itself.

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

### What reconstruction changed inside Managym

The native control used the same deck and seat schedule as the Forge pilot.
Within each seating, live and rebuilt started from the same deal against
`native-v4`.

| Policy | Matched terminal deals | Live score | Rebuilt score | Rebuilt minus live (paired 95% CI) | Projected choice agreement | Live-only decisions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `native-v4` | 100 | 50.0% | 49.0% | −1.0 pp (−4.0 to +2.0) | 8,990 / 9,105 (98.7%) | 856 / 9,924 (8.6%) |
| Champion u1868, raw | 100 | 69.0% | 67.0% | −2.0 pp (−8.0 to +3.0) | 7,413 / 7,882 (94.0%) | 1,560 / 9,345 (16.7%) |

Every native game finished. The score difference interval resamples the 50
decks, keeping both seatings together. Choice agreement excludes positions
that could not be projected. Rebuilt menus matched 93.8% of the heuristic's
live offers and 93.2% of the champion's. The largest live-only category for
u1868 was payment, with 613 choices that had no independent Forge prompt.
The rebuilt arm uses live policy for unrepresentable or unmatched choices.
That measures reconstruction with a live policy available, not the cost
of letting Forge's AI take those decisions.

On the Forge side, split the broad position rejection count by cause before
prioritizing wire changes. A fixture already reproduces one cause in Forge's
synthetic command-zone effects, but the pilot did not attribute every
rejection to it.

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
- Forge and the native controls share a $3.00 and two-hour cap, including
  recovery. The frozen input digests and job declaration live in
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

Etude reported about $0.36 in cumulative run spend for those two attempts.
It automatically deleted both L4s. The Forge receipts are unchanged.

On December 7 UTC, launch `7e2bc93d4207` at `3d6fce898c` ran only the missing
native controls. The heuristic receipt was `heuristic-control.json` from
`forge_external_eval_pilot/native-controls@60401`. Rust now rejects a stale
required reference without following a physical card into a later zone.
One stale attachment host was counted as live-only. The champion hit a
different boundary: an opaque trigger from a token without a catalog face
could not be rendered. The trigger now retains the visible source face
without gaining an executable program. Launch `14c9a0a08cca` at `a48366354c`
reused that L4 and delivered `checkpoint-control.json` from
`forge_external_eval_pilot/checkpoint-control@60401`. Both native controls
used the synced Managym engine. Each receipt matched the original Forge deck
IDs, seeds, seat indices, corpus digest and the checkpoint digest where
applicable. No scored Forge games were rerun. Etude attributed about $0.15
to each control attempt and confirmed automatic deletion of the shared L4
at 03:02 UTC.

The search arm is separate. Physical rollouts from a rebuilt Forge position
cannot resolve opaque triggers and activated abilities already on the stack.
A search score would require counting where the position admits valid rollouts
and matching that same restriction in the native reconstruction control. Task
`d65f06` owns that follow-up.
