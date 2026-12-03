# Offline opponent hand prediction on closed TLA games

Does the public record between a viewer's decisions help predict the opponent's
hand beyond the viewer's own observations in closed `w160l8` self-play? I
predict that adding the log to own-decision keyframes lowers held-out exact
multiset NLL by at least **0.010 nats per unknown card** overall and beats
shuffled history. A paired 95% game-bootstrap interval for log minus keyframes
entirely above −0.010 nats per card refutes the predicted magnitude. An interval spanning
zero against the shuffled control leaves evidence for game-specific history
inconclusive. The rental cap is **USD 10**, including startup.

The current keyframe, own-decision keyframes, and keyframes with public group
headers, roles, and priority passes use the same history trunk and head. The
physical deal and the existing single-frame predictor are reference rows. The
first scored comparison uses the pinned `w160l8@40902` u2000 checkpoint for
greedy play on both seats, 600 training games, 128 held-out games, and 2,000
optimizer steps per arm. Pools are disjoint across splits. The true starting
opponent deck is given to every scorer as a candidate, with the same public
availability and known-card constraints. This isolates hand prediction given
a deck and leaves deck inference and playing strength open.

## Scoring slices

- `open_mana_response` requires at least two currently untapped opposing lands
  and a public opposing pass on the viewer's current or previous turn with at
  least two untapped lands and a nonempty opposing hand.
- `suspicious_combat` requires an opponent attack on the current or previous
  turn into a larger untapped creature, with at least one untapped opposing
  land and a nonempty opposing hand at the observed board cut. Larger means
  the prospective blocker's power reaches the attacker's toughness and its
  toughness exceeds the attacker's power. The test accounts for flying, reach
  and the attacker's cannot-be-blocked flag. Blocker eligibility is a board
  proxy for the full blocking rules.
- `missed_land_or_screw` requires two or more unknown cards on opponent turns
  3–6, and either fewer opposing lands than opponent turns or zero land plays
  on the last completed opposing turn observed by the reader.
- `explaining_away` requires turn 5 or later, at least two unknown opposing
  cards and an open-mana pass as defined above at least two turns earlier.

Each history control keeps the root's keyframe, deck and copy counts. Donor
history comes from another held-out game, matching turn, opposing lands and
unknown hand size where available. Matching relaxes hand size, then lands,
then turn. Current hand emptiness is known at acting roots. Public board cuts
expose a hand count, so historical pass and attack tags use nonempty hand
rather than inferring what portion was unknown to a seat. Lands are a proxy
for available mana, and land shortfall can reflect removal. Late turns can
dominate a card-weighted score. Broad slices may overlap, and intervals
resample games within each slice without a multiple-comparison correction.

## Scored run status

2026-12-02. The L4 gate was requested at `3dabd3f66e760d7f6646e77cb5b4953420e99818`
under the USD 10 experiment limit. RunPod returned HTTP 429 for its daily
rate limit. Etude quoted a Colab L4 under the same USD 8 job limit. Colab
refused allocation for launch `d8eb6461ea94` because of active sessions or
capacity. Etude recorded no admitted run and USD 0.00 committed.

2026-12-03. Ran the job at `f1a3023a3a1c7219aba73d32cbe5991a7e96d0d7`
on a Vast RTX 5090 (on-demand `mtg213-vast5090-097`, USD 0.92/hour, quoted
USD 3.90) because no L4 was available. Etude recorded approximately USD 0.86.
Run `offline_hand_belief/offline_hand_belief@0` delivered `scores.json` and both
journals before an undeclared logging clock marked the attempt failed. The
complete scores use 9,362 training roots and 2,003 held-out roots from all
728 games, with zero capacity overflows.

## Frozen w160l8 result

Exact multiset NLL per unknown card. Brackets give paired game-bootstrap 95%
intervals for the log arm minus keyframes.

| Slice | Cards | Physical | Reference | None | Keyframes | + Log | Log − keyframes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 6,959 | 2.12855 | 1.97860 | 1.99374 | 1.97726 | 1.97189 | −0.00537 [−0.01076, +0.00052] |
| Turns 1–3 | 770 | 1.68639 | 1.70085 | 1.77048 | 1.69339 | 1.68560 | −0.00779 [−0.01415, −0.00037] |
| Turns 4–6 | 1,088 | 1.99075 | 1.93829 | 1.93921 | 1.92904 | 1.92427 | −0.00477 [−0.01447, +0.00481] |
| Turns 7+ | 5,101 | 2.22468 | 2.02913 | 2.03908 | 2.03039 | 2.02527 | −0.00513 [−0.01175, +0.00175] |
| Open-mana response | 1,179 | 2.11904 | 1.97158 | 1.98038 | 1.96292 | 1.95115 | −0.01177 [−0.02364, −0.00037] |
| Suspicious combat | 163 | 2.30539 | 2.03370 | 2.04744 | 2.01288 | 2.00501 | −0.00787 [−0.03558, +0.01726] |
| Missed land or screw | 1,270 | 2.27726 | 1.92493 | 1.94404 | 1.93541 | 1.92695 | −0.00846 [−0.01750, +0.00077] |
| Explaining away | 2,518 | 2.15277 | 1.98374 | 1.98827 | 1.98499 | 1.98354 | −0.00145 [−0.01134, +0.00742] |

Keyframes improve on the current frame by −0.01649 [−0.02224, −0.01076],
and the keyframe shuffle contrast is +0.00034 [−0.00314, +0.00377]. The
overall log interval contains zero and the predicted −0.010. The log
shuffle contrast is −0.00225 [−0.00541, +0.00087]. On open-mana roots
the comparison with keyframes favors the log, while the shuffled contrast
is −0.00101 [−0.00923, +0.00695]. These results leave the game-specific
log signal inconclusive. The board comparison remains gated on evidence of
a game-specific public-history gain.

## Follow-up diagnostics

The frozen-policy intervention redraws the actor's residual hand once per
held-out decision using the true starting deck and the other seat's native
knowledge. It keeps the hand size, known cards and original actor-visible
context. Decisions the sampler cannot preserve are counted as skipped.
Compare semantic choices across the two hands, with a separate count for
changes where both choices stayed legal. The four benchmark slices attach to
the last opposing decision before each tagged viewer root. Recorded land
plays, attacks and open-mana passes also get their own counts.

The privileged ceiling keeps the viewer's keyframes and adds the opponent's
private pre-action observations and chosen actions strictly before each root.
The same model and held-out scoring harness read that input. The opponent's
hand can appear directly in these observations, so this bounds the harness
with privileged history and cannot attribute improvement to actions alone.
In the frozen ceiling runs, the chosen-action token passed zero-based card
IDs to a one-based embedding lookup. The focused card could therefore receive
another card's embedding or padding. This limits interpretation of the
chosen-action signal. The benchmark now encodes chosen-action definitions
as one-based IDs. The reported ceiling scores remain those from the frozen
runs. The viewer-safe arms use their own keyframe and public group inputs.

The positive control modifies the heuristic to keep an Island and another
untapped basic available while holding It'll Quench Ya! It can still play
lands and cast Quench in response to an opposing stack. The plain heuristic
is the weak-tell control. The prediction is that the planted policy produces
a larger log gain on open-mana roots than the plain heuristic, with a log
advantage over both keyframes and shuffled history. An interval spanning zero
against either comparison leaves this control inconclusive.

The second learned producer is the latest stored checkpoint of
`l4_depth_stabilizers/w384l8-qk@40902`, raw update 200. Its run stopped at
update 228. At u200 it scored 50.0% ± 8.9 percentage points against the
native-v4 heuristic on 32 held-out deals. It is plausibly weaker than the
u2000 w160l8 checkpoint, which makes playing strength a confound alongside
patience. [Interim stabilizer report](https://github.com/loopflowstudio/manabot/blob/12d3f9acbba47f60d08b1f7e8121e29c85a56fff/experiments/reports/l4_depth_stabilizers.md)

Use the same pool schedule, seeds, 600/128 split and 2,000 updates per arm
as the frozen gate. I predict a higher open-mana pass rate, a larger
choice-change fraction on actual redraws, and a larger log gain than for
w160l8. If any direction reverses, that part of the prediction fails.
Width, training age and both stabilizers differ between the checkpoints.
The overall rental cap stays USD 10.

### CPU control smoke

The plain and Quench-reserve heuristics each played 24 training and eight
held-out games with identical starting decks and seeds. The planted tell
changed the recorded action trace in five training and three held-out
games. All arms and their controls scored 122 plain and 123 planted roots
exactly, after four optimizer updates per arm.

| Producer | Valid redraws / attempted | Choice changed | Changed with both offers legal | Log − keyframes, open-mana slice |
| --- | ---: | ---: | ---: | ---: |
| Plain heuristic | 1,340 / 1,988 | 215 (16.0%) | 12 | −0.00019 [−0.00050, +0.00011] |
| Quench reserve | 1,405 / 2,070 | 234 (16.7%) | 12 | −0.00009 [−0.00023, +0.00012] |

All choice changes above occurred on different hand multisets. The fresh
heuristic agreed with the recorded choice on 1,336 plain and 1,400 planted
positions. The open-mana scores cover 69 and 55 unknown cards respectively.
Four updates exercise the harness. The positive-control comparison needs
more held-out coverage and training before it can resolve the log prediction.

### Frozen w160l8 diagnostics

On 2026-12-03, `offline_hand_belief/w160l8-journal-diagnostics@0` at
`d6f1b07e0` reused the verified gate journals and delivered `scores.json`.
Etude recorded approximately USD 0.75 for the Vast RTX 5090 run. The earlier
`w160l8-diagnostics@0` was cancelled after a journal input path error.

The policy reproduced the recorded choice at all 19,004 admitted positions
out of 24,927 attempts. The redraw changed 16,733 hand multisets, and all
3,825 choice changes followed a change in hand. Both choices remained legal
in 287 of those cases.

| Recorded decision | Admitted redraws | Choice changes | Changed with both offers legal |
| --- | ---: | ---: | ---: |
| All | 19,004 | 3,825 (20.1%) | 287 |
| Land play | 1,694 | 1,003 (59.2%) | 51 |
| Pass with open mana | 1,319 | 105 (8.0%) | 7 |
| Attack offer | 1,677 | 6 (0.4%) | 6 |

On the same 2,003 held-out roots and 6,959 unknown cards, the privileged
history arm scored 1.98928 nats per card. Its paired contrast with the
current-frame arm was −0.00416 [−0.02024, +0.01192], and its contrast with
shuffled privileged history was −0.01988 [−0.03574, −0.00263]. The
privileged input carries game-specific information the model can use, but
its overall gain over the current frame remains uncertain. On open-mana
roots, both contrasts span zero. Together with the low choice-change
rates on attack offers and open-mana passes, this gives little evidence
for spending more on commit-board encoding for this producer.

### w384l8-QK comparison

The initial `offline_hand_belief/w384l8-qk@0` attempt at `18f94451e`
delivered both journals but stopped during root extraction before scoring.
In training game seed 54, Watery Grasp briefly moved a token copy of Ran and
Shaw into its owner's library. The deck ledger counted that token as a
second physical copy and rejected the recorded one-copy deck. Etude recorded
approximately USD 0.16 for this failed attempt.

The retry at `5eb0df23e` fixed the physical-copy count and delivered
`scores.json` after 2,000 updates per arm. Etude's completed run entry
reports approximately USD 1.24. The run extracted 9,436 training roots and
scored 2,011 held-out roots with zero capacity overflows. Both learned players
used the same 600/128 deal schedule. The intervals pair predictions on
the same games within each run. The players used different native engine
revisions and produced different positions, so differences between players
are descriptive.

| Recorded behavior | w160l8 u2000 | w384l8-QK u200 |
| --- | ---: | ---: |
| Pass on opponent's turn with at least two untapped lands, per logged opportunity | 1,773 / 1,907 (93.0%) | 1,818 / 1,918 (94.8%) |
| Choice changed, per admitted redraw | 3,825 / 19,004 (20.1%) | 3,483 / 17,543 (19.9%) |
| Open-mana pass changed, per admitted redraw | 105 / 1,319 (8.0%) | 53 / 1,626 (3.3%) |
| Declared attack changed, per admitted redraw | 6 / 1,677 (0.4%) | 3 / 1,784 (0.2%) |
| Land play changed, per admitted redraw | 1,003 / 1,694 (59.2%) | 941 / 1,628 (57.8%) |

QK passed more often at logged open-mana opportunities. Among redraws that
changed the hand multiset, it changed 53 of 1,442 open-mana passes (3.7%),
compared with 105 of 1,030 (10.2%) for w160l8. The overall rates on changed
hands were 3,482 of 15,950 (21.8%) and 3,825 of 16,733 (22.9%) respectively.
At 181 QK decisions both the hand and the choice changed while both choices
remained legal, including five open-mana passes. The QK policy reproduced
17,528 of its 17,543 recorded choices on the original hands. One changed
choice occurred on a redraw that kept the same multiset.

Exact multiset NLL per unknown card on QK's held-out roots. Brackets give
paired game-bootstrap 95% intervals. The shuffled log model reads the same
current keyframe and donor history from a different game.

| Slice | Cards | Physical | Reference | None | Keyframes | + Log | Privileged | Log − keyframes | Log − shuffled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 7,307 | 2.13654 | 1.95025 | 1.97412 | 1.96245 | 1.95750 | 1.94763 | −0.00495 [−0.01145, +0.00148] | +0.00133 [−0.00178, +0.00452] |
| Turns 1–3 | 676 | 1.67440 | 1.67761 | 1.75197 | 1.68248 | 1.67685 | 1.66698 | −0.00563 [−0.01666, +0.00801] | −0.00082 [−0.00289, +0.00089] |
| Turns 4–6 | 1,284 | 1.93946 | 1.90801 | 1.90474 | 1.90295 | 1.89270 | 1.89489 | −0.01025 [−0.02109, +0.00127] | −0.00138 [−0.00729, +0.00536] |
| Turns 7+ | 5,347 | 2.24229 | 1.99486 | 2.01887 | 2.01213 | 2.00854 | 1.99577 | −0.00359 [−0.01063, +0.00316] | +0.00225 [−0.00137, +0.00620] |
| Open-mana response | 1,231 | 2.08824 | 1.90708 | 1.95043 | 1.94494 | 1.93882 | 1.95240 | −0.00611 [−0.01697, +0.00599] | −0.00119 [−0.00846, +0.00629] |
| Suspicious combat | 176 | 2.35001 | 2.07232 | 2.06392 | 2.05401 | 2.04165 | 2.05164 | −0.01236 [−0.04229, +0.01783] | −0.00032 [−0.01755, +0.01938] |
| Missed land or screw | 1,581 | 2.29534 | 1.85958 | 1.90143 | 1.87740 | 1.87576 | 1.83495 | −0.00164 [−0.01305, +0.00878] | +0.00150 [−0.00448, +0.00781] |
| Explaining away | 2,953 | 2.21727 | 1.97754 | 2.00388 | 1.99615 | 1.99452 | 1.98200 | −0.00164 [−0.01133, +0.00793] | +0.00382 [−0.00065, +0.00885] |

QK keyframes improved on the current frame by −0.01167
[−0.01787, −0.00552], while keyframes versus shuffled keyframes was
+0.00098 [−0.00178, +0.00354]. The log's point estimate was smaller than
w160l8's overall (−0.00495 versus −0.00537) and on open-mana responses
(−0.00611 versus −0.01177). The QK intervals for log versus keyframes and
versus shuffled history span zero overall and in every slice. The predicted
increase in pass rate held. The share of choices that changed under redraws
and the estimated log gains were smaller for QK.

The QK privileged arm lowered NLL by −0.01482 [−0.02478, −0.00489]
versus keyframes and by −0.01608 [−0.02594, −0.00590] versus shuffled
privileged history. On open-mana roots, both intervals span zero. The
model can use private history in this workload. The weaker sensitivity
of public open-mana choices limits what the public comparison establishes.

### When the producers cast instants

In the learned runs and the original heuristic smokes, all
37 It'll Quench Ya! casts came in response to a stack object in an opposing
main phase. All 100 Lost Days casts came on the caster's own turn, with 61
in main phases and 39 in upkeep or draw steps. On the opponent's turn
after attackers were declared, w160l8 made 37 of its 455 instant casts and
QK made 25 of its 411.

Each cell counts casts on an empty stack and with a stack object, in that
order. `Other` covers beginning and cleanup steps. The hold count includes
completed opponent turns where an instant from the opening hand was legally
offered and the same copy was still in hand at the next recorded turn.

| Producer | Turn | Main | Combat | End | Other | Holds / eligible turns |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Plain heuristic | Own | 21 / 0 | 6 / 0 | 0 / 0 | 0 / 0 | — |
| Plain heuristic | Opponent | 0 / 1 | 2 / 0 | 0 / 0 | 0 / 0 | 3 / 6 |
| Quench reserve | Own | 21 / 0 | 6 / 0 | 0 / 0 | 0 / 0 | — |
| Quench reserve | Opponent | 0 / 2 | 2 / 0 | 0 / 0 | 0 / 0 | 3 / 7 |
| w160l8 | Own | 262 / 9 | 9 / 0 | 0 / 0 | 81 / 1 | — |
| w160l8 | Opponent | 9 / 44 | 31 / 7 | 0 / 0 | 1 / 1 | 75 / 150 |
| w384l8-QK | Own | 233 / 2 | 4 / 1 | 0 / 0 | 106 / 0 | — |
| w384l8-QK | Opponent | 2 / 35 | 19 / 6 | 0 / 0 | 0 / 3 | 77 / 131 |
| Expanded planted control | Own | 47 / 6 | 81 / 12 | 7 / 14 | 38 / 1 | — |
| Expanded planted control | Opponent | 9 / 66 | 133 / 30 | 137 / 5 | 0 / 0 | 515 / 797 |

The learned runs and original smokes recorded zero end-step casts across
927 instant casts. Their timing readout verified eight games per heuristic
and 128 per learned producer on the engine frozen in `f1a3023a3`. The QK
timing row uses the first attempt's journals. Its hand scoring uses the
retry's separate journals. The plain heuristic and Quench reserve rows use
the original smoke.

All 128 held-out expanded control games replayed through the recorded
result on `860c9ba6a`. The control made 142 of its 380 off-turn instant casts
in the opponent's end step and kept a castable opening instant through
515 of 797 eligible opponent turns (64.6%). It cast Lost Days 66 times on
the opponent's turn, including 36 during combat and 26 in the end step.
All 50 It'll Quench Ya! casts responded to a stack object.

### Expanded positive control

Does public history recover a tell deliberately tied to instants? I predict
that the log lowers NLL by at least 0.010 nats per unknown card on the
open-mana slice and beats the shuffled log there. A paired 95% interval
entirely above −0.010 rules out the predicted magnitude. An interval
crossing zero versus shuffled history leaves the game-specific gain unresolved.
I also predict that the held-out rate of Lost Days is higher after a pass
with at least five ready sources than after a pass with at most two.
The USD 10 experiment cap includes prior runs and startup.

The control preserves its largest payable instant through development,
attacks into a larger untapped blocker with a payable pump or removal
spell, and times removal by the public combat and priority windows. Both
seats use frozen-split human builds with at least four instants and at
least one instant of mana value four or more. The scored control uses
600 training games, 128 held-out games and 2,000 updates per arm.
Mana buckets use the latest opposing pass in each root's public delta.
Actual and predicted hand events count cards with instant front faces,
including known cards. Learned probabilities use 64 autoregressive hand
draws per root, with exact one-card readouts. Timing follows the offered
cast profile, including alternate faces.
Late turns and changes in deck composition can raise the Lost Days rate
alongside the reserve tell. The paired heuristic fixture checks that the
controls use identical deals.

2026-12-03. The first `offline_hand_belief/planted@0` attempt stopped while
generating training game 48. The reserve lookup missed a legal cast from
the opponent's visible exile. The retry keeps the same run address, pool
schedule, arms, and update count. On the RTX 5090 at `860c9ba6a`, it completed
2,000 updates per arm and delivered `scores.json`, `train/games.jsonl`, and
`held_out/games.jsonl`. Etude recorded approximately USD 1.05 for the run
and USD 5.80 committed across the experiment. All 728 games completed.
One training game exceeded an observation capacity during extraction,
leaving 9,362 training roots. All 2,002 held-out roots scored exactly.

#### Multiset likelihood

Scores are exact multiset NLL in nats per unknown card. Brackets give
paired game-bootstrap 95% intervals.

| Slice | Cards | Physical | Reference | None | Keyframes | + Log | Log − keyframes | Log − shuffled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 7,743 | 2.13128 | 1.92714 | 1.94842 | 1.93180 | 1.91785 | −0.01395 [−0.01998, −0.00680] | −0.00936 [−0.01416, −0.00455] |
| Turns 1–3 | 473 | 1.73411 | 1.73347 | 1.84067 | 1.73777 | 1.73383 | −0.00394 [−0.01298, +0.00644] | −0.00043 [−0.00204, +0.00108] |
| Turns 4–6 | 877 | 2.00207 | 1.97124 | 2.00205 | 1.97593 | 1.94164 | −0.03429 [−0.05762, −0.00983] | −0.00456 [−0.01429, +0.00494] |
| Turns 7+ | 6,393 | 2.17839 | 1.93542 | 1.94904 | 1.94010 | 1.92820 | −0.01190 [−0.01953, −0.00436] | −0.01068 [−0.01585, −0.00534] |
| Open-mana response | 4,164 | 2.09825 | 1.84962 | 1.85926 | 1.84742 | 1.83893 | −0.00849 [−0.01622, +0.00038] | −0.01092 [−0.01585, −0.00519] |
| Suspicious combat | 92 | 2.39249 | 2.21506 | 2.22984 | 2.21711 | 2.23763 | +0.02052 [−0.01813, +0.05548] | +0.01507 [−0.01047, +0.03743] |
| Missed land or screw | 1,174 | 2.21627 | 1.90585 | 1.88161 | 1.86365 | 1.86298 | −0.00067 [−0.01479, +0.01478] | −0.00893 [−0.01911, +0.00099] |
| Explaining away | 5,323 | 2.12518 | 1.86547 | 1.87746 | 1.86680 | 1.85441 | −0.01239 [−0.01980, −0.00399] | −0.01030 [−0.01659, −0.00470] |

The planted control shows a game-specific log gain overall. On the
predeclared open-mana slice, the log beats shuffled history and the
interval against keyframes spans both zero and −0.010. The predicted
gain over keyframes on that slice remains unresolved. The plain heuristic
has smoke coverage only, so the relative size of the log gain between
heuristics remains unmeasured.

#### Instant probabilities

Each prediction averages probabilities over the same roots used for the
observed rate. “No pass with mana” combines roots with no opposing pass
in the delta and roots whose most recent opposing pass had zero ready
sources. The 0–2 and 5+ rows compare the two predeclared mana ranges.

| Ready sources at pass | Hand event | Roots | Observed | Physical | Reference | None | Keyframes | Shuffled keyframes | + Log | Shuffled log |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | Any instant | 2,002 | 54.2% | 45.2% | 52.3% | 53.1% | 53.6% | 53.5% | 52.8% | 52.7% |
| All | Lost Days | 2,002 | 10.8% | 8.0% | 9.4% | 11.2% | 10.8% | 10.8% | 10.5% | 10.5% |
| All | Instant MV ≤2 | 2,002 | 37.0% | 29.8% | 34.5% | 35.5% | 36.5% | 36.5% | 36.3% | 36.2% |
| Pass with mana | Any instant | 1,176 | 63.2% | 47.3% | 54.4% | 55.0% | 55.8% | 55.7% | 55.4% | 55.1% |
| Pass with mana | Lost Days | 1,176 | 13.0% | 8.6% | 10.2% | 12.1% | 11.7% | 11.7% | 11.7% | 11.7% |
| Pass with mana | Instant MV ≤2 | 1,176 | 45.9% | 32.0% | 37.2% | 38.0% | 39.2% | 39.2% | 39.2% | 38.9% |
| No pass with mana | Any instant | 826 | 41.4% | 42.3% | 49.4% | 50.4% | 50.4% | 50.4% | 49.1% | 49.3% |
| No pass with mana | Lost Days | 826 | 7.6% | 7.1% | 8.3% | 9.9% | 9.5% | 9.4% | 8.8% | 9.0% |
| No pass with mana | Instant MV ≤2 | 826 | 24.2% | 26.6% | 30.7% | 32.1% | 32.5% | 32.6% | 32.1% | 32.2% |
| Pass with 0–2 | Any instant | 751 | 36.4% | 42.4% | 49.0% | 50.3% | 50.6% | 50.4% | 48.9% | 49.1% |
| Pass with 0–2 | Lost Days | 751 | 9.1% | 7.6% | 9.1% | 10.7% | 10.3% | 10.3% | 9.6% | 9.8% |
| Pass with 0–2 | Instant MV ≤2 | 751 | 23.4% | 27.1% | 31.4% | 32.6% | 33.2% | 33.2% | 32.2% | 32.3% |
| Pass with 5+ | Any instant | 460 | 66.5% | 43.8% | 51.3% | 51.5% | 52.1% | 52.2% | 52.5% | 52.1% |
| Pass with 5+ | Lost Days | 460 | 15.9% | 8.3% | 9.7% | 11.5% | 11.3% | 11.3% | 11.5% | 11.4% |
| Pass with 5+ | Instant MV ≤2 | 460 | 45.4% | 29.4% | 34.6% | 34.9% | 36.2% | 36.2% | 36.7% | 36.3% |

Lost Days was present at 73 of 460 roots after a pass with at least five
ready sources and 68 of 751 after a pass with at most two. The observed
gap was 6.8 percentage points. The log model estimated a 1.9-point gap,
and its shuffled control estimated 1.6 points. The higher observed rate
matches the prediction. The direct estimates capture little of its
magnitude.

**PR 3 recommendation.** Keep keyframes as the baseline and defer the
commit-board comparison. The planted result establishes that the harness
can recover some public signals under deliberately hand-dependent play.
Both learned producers' log-versus-shuffle intervals span zero, including
on open-mana responses. Testing an additional board encoder would need
evidence of a game-specific public-history gain on the learned workload.
