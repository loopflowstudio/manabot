# Can a deck prior recognize an archetype in a new set?

A model trained on FDN, VOW, and FRA could predict the color mix of unseen
TLA decks, but knowing the colors didn't automatically put probability on
the right cards. Directly using that color information to reweight legal
cards helped on development decks. An early held-out comparison also found
a tradeoff between predicting spells and predicting basics. The revised
bridge addresses that tradeoff in the logits, but its full held-out
comparison is still open.

## The signal was there. The card probabilities missed it.

The transfer task hides a set from training and asks the model to complete
its trophy decks from nested uniform reveals. The primary target is TLA.
A format-aware model is the transfer baseline. A model fit on TLA decks
provides a target-native reference and is not a zero-shot arm.

| TLA development observation | Result |
| --- | --- |
| Format-aware prior vs pooled flat prior | 4.506 vs 4.783 nats/draw |
| Color and factored readouts before bridging | Nonbasic loss regressed by 0.18–0.195 nats, with 39–44% of nonbasic mass on off-color cards |
| Post-hoc color bridge on the 2,000-step color fit | Nonbasic cross-entropy fell by 0.315–0.412 nats at 8, 16, and 28 reveals |
| Longer fit | The 4,000-step fits worsened unseen nonbasic development scores relative to 2,000 steps |

These were partial development results. They motivated the new arms and
checkpoint selection, but they don't independently validate the bridge.
They do show why a color readout alone is an inadequate success criterion.
It can get the pips right while the card distribution still spends
substantial probability on the wrong colors.

## The early bridge changed more than spell composition

The first two TLA seeds scored 873 held-out pools with the earlier bridge,
which used a mean-centered bonus and one learned scale.

| Held-out loss | Color bridge | Factored color and slot bridge (B2-slot) |
| --- | ---: | ---: |
| Nonbasic NLL | 5.6507 | **5.6311** |
| Basic NLL | **1.8877** | 1.9940 |

The factored bridge got better nonbasic likelihood, but it also got worse
basic likelihood. Centering a logit bonus by its mean doesn't preserve
the total probability of the cards receiving it. That makes it hard to
interpret the nonbasic improvement as a clean gain from learning curve
and spell type.

The revised bridge subtracts the change in the eligible cards' log
partition. The color bridge redistributes mass among legal nonbasics with
pips, while the slot bridges redistribute mass among all legal nonbasics.
This preserves eligible-card mass for that adjustment, not basic-land
probabilities across independently trained models. The old held-out
numbers don't measure the revised bridge.

## What the next comparison needs to separate

- **Format versus color.** The format-aware prior has no archetype readout.
  Compare it with a color readout and then with the pip bridge to test
  whether transferring colors actually improves card likelihood.
- **Color versus playable deck shape.** Compare the color bridge with
  B1-slot, which learns a joint slot distribution, and B2-slot, which
  factors color from type and mana value. Slots distinguish creatures,
  instants and sorceries, and other spells by mana value. Nonbasic lands
  have their own slot. Basics are left out of slot supervision and
  reweighting.
- **Less reliance on familiar card IDs.** Union arms balance source sets and
  drop member-specific copy counts and card ID residuals with probability
  0.2 so that the semantic fallback gets trained. B2-slot also has a 0.5
  dropout variant to check whether more of that pressure helps unseen sets.

The main readout pairs IWAE nats per draw and per remaining nonbasic on
the same reveals at 0, 4, 8, 12, 16, 20, and 28 cards. The full TLA split has
873 held-out pools. Pool-bootstrap intervals capture variation across
drafts, not optimizer seeds. Rotating FDN, VOW, and FRA into the target
position checks whether a result is particular to TLA. These offline
reveals don't tell us what a model learns from choices made during play.

## Recommendation

Keep the format-aware prior as the comparison point and finish the
mass-conserving screen before choosing a cross-set default. Revisit the
choice if the revised slot bridge improves nonbasic likelihood over both
the format prior and the color bridge without trading away basic
likelihood, and the gain holds across seeds and target sets. Check the
gap to target-native and test live reveals before using that result to
change gameplay belief.

*Provenance. [Etude declaration](../cross_set_deck_belief.py). The legacy
two-seed held-out scores used the single-scale bridge. The revised attempts
had not produced a full TLA comparison or completed the rotation. Etude
retains checkpoint selection, paired scores, and archetype diagnostics in
the evaluation tables.*
