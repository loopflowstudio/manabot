# Learning what is left in an opponent's deck

A deck model trained only on completed TLA games predicted unseen cards better
than an EM mixture fitted to the entire training corpus. It beat both EM
references in all 21 combinations of reveal count and evaluation surface on
873 held-out trophy pools. The gain grew as more cards were revealed. Public
gameplay context, beyond the identities and counts of those cards, did not
measurably improve deck completion.

The question was whether ordinary closed-decklist play could supply enough
training data for a useful opponent deck prior. The learner saw 4,996 realized
decks from 2,498 completed `w64` games and got no external deck corpus.
Same-Stream EM (64) saw those same decks. Full-Corpus EM (64) saw all 7,859
training trophy decks.

## What the model learned

| Held-out surface | Full-Corpus EM | Same-Stream EM | Live hypothesizer | Paired delta vs Full-Corpus EM (95% CI) | Delta vs Same-Stream EM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform reveals, 6,111 rows | 3.7525 | 3.7687 | **3.6705** | −0.0820 [−0.0889, −0.0753] | −0.0982 |
| Exactly 12 uniform reveals, 873 rows | 3.7333 | 3.7501 | **3.6501** | −0.0832 | −0.1000 |
| Closed `w64` games, 10,292 states | 3.8173 | 3.8351 | **3.7419** | −0.0754 [−0.0822, −0.0687] | −0.0932 |
| Closed heuristic games, 10,605 states | 3.8297 | 3.8478 | **3.7544** | −0.0753 [−0.0819, −0.0685] | −0.0934 |

Lower is better. The learned scores are conservative IWAE upper bounds on
exact multiset loss, estimated over eight sampled orders for uniform reveals.
The EM scores use the same ordered-draw scale in nats per remaining draw.

| Cards revealed uniformly | Full-Corpus EM | Live hypothesizer | Delta |
| ---: | ---: | ---: | ---: |
| 0 | 3.8003 | 3.7388 | −0.0615 |
| 4 | 3.7533 | 3.6844 | −0.0689 |
| 8 | 3.7398 | 3.6633 | −0.0765 |
| 12 | 3.7333 | 3.6501 | −0.0832 |
| 16 | 3.7294 | 3.6361 | −0.0933 |
| 20 | 3.7345 | 3.6287 | −0.1058 |
| 28 | 3.7465 | 3.6073 | −0.1392 |

The zero-reveal gain says the prior itself improved. By 28 reveals the
hypothesizer was still getting better even as Full-Corpus EM's score had
turned back up. The win also survived reveals from actual play, where the
cards a player shows are not a uniform draw from their deck.

## What sampled worlds looked like

The clearest calibration change was in deck shape. With no reveals, true
basic-land counts were 15.31 ± 1.30 across the sampled pools. The hypothesizer
gave 15.19 ± 1.48, while Full-Corpus EM gave 15.11 ± 3.17. EM was close on the
mean but put too much probability on extreme land totals. Its nominal 80%
mean mana-value intervals covered 96.5% of decks, compared with 81.0% for
the hypothesizer.

| Arm | Revealed | Basics mean ± SD | Basics 80% coverage | Mean mana value 80% coverage | Overall Brier | Named-20 Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full-Corpus EM | 0 | 15.11 ± 3.17 | 0.995 | 0.965 | 0.05560 | 0.07741 |
| Same-Stream EM | 0 | 15.04 ± 3.17 | 0.995 | 0.975 | 0.05569 | 0.07751 |
| Live hypothesizer | 0 | 15.19 ± 1.48 | 0.960 | 0.810 | 0.05552 | 0.07710 |
| Full-Corpus EM | 12 | 15.18 ± 3.00 | 0.970 | 0.915 | 0.03452 | 0.04916 |
| Same-Stream EM | 12 | 15.15 ± 3.01 | 0.970 | 0.960 | 0.03441 | 0.04963 |
| Live hypothesizer | 12 | 15.15 ± 1.48 | 0.940 | 0.855 | 0.03437 | 0.04908 |

Calibration used 128 samples per deck on 200 held-out pools. Basic-land
intervals remained wider than nominal, and the Brier gains were small. The
proposed decks were usable as game worlds. All 24,272 proposals on 1,517
`w64` roots and all 23,328 on 1,458 heuristic roots materialized without an
infeasible or exhausted proposal. That checks legality, not playing strength.

## Why it worked and what to keep

The earlier sorted-order decoder lost all 21 cells to Full-Corpus EM. At 12
reveals it scored 3.841 versus EM's 3.733. The live replacement brought that
loss to 3.650, an improvement of 0.191 nats/draw. The replacement learns to
draw from the exact remaining card frequencies at random-order prefixes. It
keeps revealed counts separate from counts in the proposed completion and
masks draws by legal copy limits and hidden-slot candidates. That lets deck
shape and duplicate-card patterns matter without teaching a sorted order.

Card-specific frequencies and residuals help, but aren't the whole story.
Removing both from 10% of cards in an earlier ablation still scored 3.6877
at 12 reveals, ahead of Full-Corpus EM's 3.7333. That supports a semantic
fallback within this format, not a claim of transfer to a new one.

| Closed-game surface | Live with context | Counts only | Context shuffled within reveal count |
| --- | ---: | ---: | ---: |
| `w64` | 3.7419 | 3.7412 | 3.7421 |
| Heuristic | 3.7544 | 3.7536 | 3.7545 |

Keep the live hypothesizer as an opt-in TLA deck prior, with the deck-completion
claim resting on revealed counts. Its separate optimizer learns from completed
game journals without changing the RL policy weights. Revisit gameplay
context when predicting **which** of the remaining cards are in hand, where
missed land drops or held-up mana might matter more. Revisit promotion into
search when there is paired playing-strength evidence, and test transfer
separately before using the prior in a new format.

*Provenance. [Benchmark and demo](../deck_belief.py) ·
[Conditional hand pilot](hand_belief.md) · [Cross-set screen](cross_set_deck_belief.md).*
