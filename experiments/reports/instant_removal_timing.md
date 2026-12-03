# Instant creature removal timing on TLA trophy decks

Does holding instant creature removal improve the native heuristic against
sampled `w160l8`? Over 160 held-out TLA deals crossed over decks and seats, I
predict that hold (A) gains at least 1 percentage point over the immediate
baseline and hold with exceptions (B) gains at least 3 points, including at
least 2 points over A. An upper paired 95% bound below a predicted gain refutes
that prediction. For shipment, reject an arm if its upper bound against the
baseline is below zero. Keep the baseline if both arms are rejected and
choose the surviving arm if one is rejected. When both beat the baseline by
point estimate, prefer B unless A's lower 95% bound against B is above zero.
When only one beats the baseline by point estimate, choose it. Otherwise
choose the higher paired point estimate, with B breaking a tie.
Every game must pass replay and match the checkpoint sampling seed across
arms. The comparison runs locally with a USD 0 rental cap.

## Design

- **Immediate (v4 + attack-trigger/blocker fixes).** Use the existing
  priority timing and share the attack-trigger recognition and blocker
  valuation fixes with both other arms. The archived `native-v4` results use
  their recorded revision.
- **Hold (A).** Cast at a declared opposing attacker or at a worthy target
  on the opponent's end step. Immediate lethal keeps its existing priority.
- **Hold with exceptions (B).** Also cast before an active opposing attack
  trigger, in the first empty-stack window after the opponent has shown blue
  and has zero open mana, or to clear a blocker for a profitable attack at
  the start of own combat.

The opponent is the sampled float32 checkpoint
`tla_trophies_colab_500k_v2/w160l8@40902` at update 2000 on MLX
(SHA-256 `26ff27b76cffd9a1076d5224b81886560262ee48a575c9cde5b9026520951f37`).
The TLA trophy pool corpus is
`fcf307a506405682936f8310f6eb1059cba23c2ee2ff947e6b137af449004ecb`.
All arms use closed decklists, the first 64 heuristic offers, and the same
checkpoint seed at every deal and leg. A draw scores half a win. The
bootstrap resamples whole four-game deals, using the same resamples for all
three contrasts.

## Training smoke

The immediate arm changed 2 of 4,370 choices when replaying the 16 native-v4
self-play games recorded at `664509d7c`. In both seatings of deal `1492900`,
turn 12 changed an announced removal target from Fire Navy Trebuchet to Fire
Sages. Fire Sages could stop the 2-power attackers in a trade, so the new
blocker comparison removed the extra value of clearing Trebuchet. The retained
comparison labels this arm with its shared fixes.

All 48 games on the four training deals passed replay with zero invalid
games or divergences. The 16 checkpoint deal/leg seeds matched across all
three arms (coordinate SHA-256
`a9b59fee9bce0017f3942c9c412e034ef3bc3ba99e10843a547b04990902b3c9`).

| Arm | Own main casts | Opponent combat casts after attackers | Opponent end-step casts | All casts | Window open without mana | Held at game end |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Immediate | 17 | 0 | 0 | 22 | 529 | 3 |
| Hold | 0 | 3 | 15 | 18 | 152 | 8 |
| Hold with exceptions | 0 | 1 | 1 | 19 | 437 | 3 |

On deal `1492900`, leg 1, the immediate arm cast Firebending Lesson in its
turn-7 main phase. Hold waited for opposing combat on turn 8 and later cast
Lightning Strike at the opponent's turn-14 end step. The exceptions arm
cast Firebending Lesson at its turn-5 early priority. Hold won the leg and
the other two arms lost it. The three traces are indexed together in the
training summary.

The timing census expands the verified commitments to see forced passes.
A cast is counted when the chooser submits an instant whose estimated best
play is opposing-creature removal. A mana miss is counted at most once per
hand copy, turn and step when the window is open and visible mana cannot
cover the printed price. The census counts a copy as held at game end if it
was worth casting and had mana during a closed window and was still in hand
on the terminal position. It attributes that copy to its last such window.


Each arm also played 16 self-play games through the dev Python extension on
the M4 Max. In a separate repeat, mean selector time was 13.65 µs for immediate,
27.33 µs for hold and 19.14 µs for hold with exceptions. Maximum thread CPU
samples were 677, 1,255 and 1,006 µs respectively. The dev runs took 10.11,
36.36 and 15.63 seconds end to end. The mean passed the selector budget in
this repeat. The CPU maximum and self-play throughput still need verification
on the selected policy.

The smoke receipts are in `.runs/mtg672/train-4/`. The comparison can be
reproduced from the commit that introduces this report after building the
native extension and fetching the checkpoint and corpus.

```bash
uv run --extra evaluation --extra mlx python -m experiments.instant_removal_timing \
  --split train --deals 4 --timing-deals 4 --device mlx \
  --checkpoint .runs/mtg672/policy/00002000-raw.safetensors \
  --output-dir .runs/mtg672/reproduce-train-4
```
