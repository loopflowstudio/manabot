# Can Scene use a spell's mode at priority?

**Scene learned which creature a mode targeted more reliably than it
learned what to do about it.** The earlier actor picked the right Unsummon
target on every held-out board across five seeds. It did not reliably
generalize the counter-or-pass choice. In the later encoder comparison,
only a contextual GRU got every decision right on even one seed. That
was enough to show that the binding can be learned, not that the GRU fixes it.

## One binding, two decisions

The probe uses Azula Always Lies and Sublime Epiphany. One of two creatures
attacks, and the spell puts different modes on the two creatures. The
priority label is Counterspell if the first mode targets the attacker,
otherwise pass. In a branch that casts Unsummon, the label is that
mode's recipient. With Epiphany, switching who gets bounced and who gets
copied changes both labels without changing the rest of the board.

The actor picks from the full native legal list. It trains on eight
creature printings and sees ten held-out pairs from five different
printings, with object rows and offers shuffled. Blanking just the
arrow instructions preserves the board but removes the cue that
distinguishes opposite labels.

## Naming the top stack item helped some seeds

The original scalar actor scored 40/40 on held-out Unsummon targets for
both spells and 20/40 on both priority decisions. Adding a join to the top
stack item let some actors use the binding at priority. In the five-seed
rerun, all five actors still scored 40/40 on both targeting decisions.
Priority was more variable.

| Seed | Azula counter/pass, train / held-out | Epiphany counter/pass, train / held-out |
| --- | ---: | ---: |
| 609 | 112 / 39 | 112 / 40 |
| 611 | 112 / 40 | 112 / 40 |
| 612 | 112 / 37 | 112 / 29 |
| 613 | 112 / 36 | 112 / 36 |
| 614 | 56 / 20 | 103 / 40 |

The training denominator was 112 and the held-out denominator was 40.
With arrow instructions blanked, every held-out cell was 20/40. Seeds
612 and 613 fit all training priority labels but missed on new creatures.
Seed 614 never fit Azula priority in the first place. The join helped
expose the information, but fitting and transfer remained separate problems.

## More context did not make priority reliable

The later comparison varied trunk depth, program encoder, span pooling
and card identity dropout in a width-160 actor. The baseline was a
two-layer program Transformer with eight trunk blocks and 0.5 identity
dropout. It stayed at 56/112 in training and 20/40 held out on both
priority decisions in every seed. Both target scores were 39/40, 20/40 and
36/40 across seeds 609, 612 and 614, respectively.

The contextual GRU scored 40/40 on both targets in all three seeds. Seed
612 also got both priority cells to 40/40, while the other two seeds scored
20/40 on both. A separate-span GRU also got both targets right on all three
seeds but stayed at chance on priority. The depth-6 actor reached 32/40
on Epiphany priority in seed 609 and 20/40 in the other two. Turning off
identity dropout left every priority cell at chance. Blanking the arrow
instruction across all seven arms produced 56/112 training and 20/40
held out in all 84 cells.

This is a supervised probe, not a strength result. Several things
changed between the earlier actor and the newer baseline, including
width, depth, printed text, pooling and dropout. The comparison does
not isolate which change cost the newer actor its priority fit.

## Make the probe cheaper, then fix the readout

Sharing the program table across eight Epiphany boards and batching
board attention cut CPU forward/backward from 1,774.6 to 370.9 ms (4.8×)
on a width-384 FP32 fixture, with objectives agreeing within 5e−8.
Preparation fell from 58.2 to 4.8 ms. This was a local M4 Max fixture,
not a CUDA whole-update benchmark. The 21 contextual runs completed
12,600 optimizer updates with USD 0 in rental charges.

Keep the current encoder default. Use the contextual GRU's successful
seed to check whether the priority scorer can read the
bound attacker from the spell representation before changing the
encoder again. Revisit when a candidate fits both priority labels
reliably across seeds, transfers to fresh printings, and falls back to
chance when the instruction is blanked.

Reproduce the contextual probe with
`uv run python -m experiments.scene_mode_binding` (600 AdamW updates
per run, learning rate 0.002).
