# Which Limited decisions improve on native-v4?

Which of three independent changes to native-v4 earns a larger test or adoption on held-out Limited games? Measure A (local decisions), B (preparing an attack) and C (sequencing mana expenditure) against frozen native-v4 on TLA and FDN separately. On the same TLA deals, measure the difference between each arm and v4 against one sampled TLA checkpoint. The matching clock is completed four-game deals. No arm trains, so there are no independent training seeds and the checkpoint result is conditional on one trained opponent. The strongest confound is opponent specificity: an arm can exploit a predictable v4 block or pass and lose that gain against the checkpoint. Use identical deck pairs, seat crossings, shuffles and checkpoint random streams across arms. The rental cap is USD 0.

**Prediction before scoring.** B will score at least 55% against v4 on the equal-weight mean of the two sets, and at least 3 percentage points above v4 against the checkpoint on TLA. Falling below either threshold refutes that prediction. I expect A and C to finish within 5 points of even against v4. Draws count as half a win.

## Deals and decision

Use the playable held-out splits of the recorded TLA and FDN Premier Draft trophy corpora, closed decklists with their original sideboards, and a 64-offer cap for heuristic seats. Shuffle each set's eligible entries independently, without replacement, using seeds 67301 (TLA) and 67302 (FDN) on a roster sorted by pool ID. Pair adjacent entries. Cross both deck orders with both seat assignments. The checkpoint is the raw update-400 policy from `l4_depth_stabilizers/w512l12-qk@40902`, ordinal 3, file `out/policies/00000400-raw.safetensors`, SHA-256 `8255181888e8613200d9dc9beb24c46c92d229060073056038eeee3dfe221ccf`. Use sampled float32 inference. Key each draw of the policy sampler by population, deal, leg and checkpoint decision ordinal, independently of the heuristic.

Start with eight deals per set. Each of A, B and C plays v4 in both sets, and v4, A, B and C play the checkpoint on TLA (320 games). This is a feasibility and behavior screen. Expand all three arms together by 24 **fresh** deals per set if the screen is replay-complete, the intended reversals work, and at least one arm both changes a live decision and gains at least 5 points in a v4 population or against the common checkpoint. Keep the screen and fresh results separate. Make the adoption decision on the fresh deals. Report W/L/D and invalid games in every cell. Resample whole deals 10,000 times with seed 673, reusing block indices across arms within a set and resampling sets independently for the equal-weight mean. For the checkpoint, subtract the v4 outcome on the same deal and leg first. An incomplete comparison cannot support adoption. Report missing blocks and their reasons.

Favor an arm for adoption if its fresh-deal 95% interval clears even against v4 averaged over sets, each set's point estimate is at least even, and its paired TLA checkpoint gain is positive. These marginal intervals describe the three candidates separately. A leader selected from the three warrants independent replication. Keep v4 when gains are uncertain or do not transfer. A slower arm can establish a strength ceiling. For a promising planner, compare a bounded fast version and slower reference on identical replay positions and fresh deals; give action agreement and paired strength retained alongside mean/p99 selector time and games/second. A comparable strength gain at lower cost favors the fast version. A resolved gain unique to the slower version justifies its extra cost for strength-oriented play. There is no hard latency cutoff.

## Positions defined before scoring

- **A, local decisions.** Count initial keep offers with nominally cheap spells and missing colors, main phases with both tapped and untapped land offers, and competing creatures where only one can repeatedly block a visible attacker profitably. Contrast an uncastable opening curve with the same hand on color, an idle land drop with one that enables a spell, and ground 3/2 attackers with flyers. The mulligan, land-sequencing and repeatable-blocker examples come from Reid Duke, Gavin Verhey and Alex Nikolic. [Research inventory and examples](../../reports/Limited%20gameplay%20heuristics.md)
- **B, plan and scarce resource.** At first-main priority compare the current attack (including a held trick) with available preparation: equip, remove or tap a blocker, grant evasion or add haste. Compare the attack's damage clock, favorable trades and lethal swing back. Re-evaluate after the real play. At 4 life with a ready Hill Giant, a spare Giant, four Mountains and Rogue's Passage facing Highborn Vampire, Passage wins when the opponent has 3 life. At 4 it leaves a lethal return attack; favor the line that survives. Record the actual first action and result in both fixtures.
- **C, mana lines.** At empty-stack main priority compare productive casts and nonmana activations, legal repetitions and pass. Reprice after each play and commit only the first. Rank by total paid mana, mana paid into spells, then descending individual payments. At five mana, three plus a Clue beats four alone. With equal spell spend, four beats two plus two. Include three-action lines, a creature unlocking an Aura, pump or sacrifice, an exhausted shared source and a target that disappears. Retain a decisive lethal/save exception. Record next-turn curve as a diagnostic, and report where B's combat objective disagrees with C's spending rule. Instant-removal timing belongs to MTG-672.
- For each position class give eligible decisions, disagreements with v4, resulting game scores among affected games and replay addresses. Those outcomes condition on reaching the position. The paired game results above measure playing strength. Report search limits, planning coverage and any unsupported positions. Exclude replay checks and shadow decisions from live selector latency.

## Implementation and checks before the holdout

The wide implementations play the screen. A compares the legal casts and nonmana activations after two candidate land drops. Its fast version estimates spell affordability from visible sources. B tries up to 12 first actions and 96 native decisions per combat line (fast version 4 and 48). Each preparation competes with passing into combat. B considers v4's attack and an all-out attack, uses v4 blocks, and recomputes at the actual attacker prompt. It ranks terminal outcomes, survival of the estimated return swing, the next two attacks' clocks, then damage and creature trades. A greedy blocker assignment approximates the future clocks. The current combat uses the engine's legal offers.

C tests up to 96 cast or activation continuations to depth five (fast version 20 to depth three). Spell cost comes from the engine's cumulative paid-mana counter after casting. A paid activation uses the exact payment preview. The branch resolves targets and costs, then asks the engine for legal follow-ups. It stops at a draw or a private library choice. The score credits visible development, damage, draw, life gain, removal and combat improvements. An unpriced v4 activation retains v4's choice. Other activations without an exact preview are outside the inventory. The log keeps the spend-only first action, the action after the lethal/save test, and the best next-turn spell cost visible among the compared lines. That last estimate uses lands and cards already in hand. Future draws, opponent replies from an unknown hand, and targets v4 would never select remain sources of uncertainty. For closed decks the branch fills unknown opposing slots with Plains, preserves known cards, and resamples the hidden zones. The real game always uses both original decks. All cells expose forced prompts with `skip_trivial=False` so an automatic pass cannot advance a simulated last spell past its phase before the planner reads the cost and board. Sole offers execute directly in real games and consume no checkpoint sampling randomness. Throughput includes those steps. Selector timings cover discretionary choices.

| Constructed position | Wide-arm choice |
| --- | --- |
| Initial seven at seed 23, 18 Mountains and 22 Glory Seekers in the deck | A mulligans. Replacing the Mountains with Plains changes it to a keep. |
| Plains or Azorius Guildgate, with Glory Seeker or Savannah Lions | A plays the Guildgate with Seeker and Plains with Lions. |
| Turtle-Seals or Highborn Vampire facing two Fire Nation Soldiers | A casts Turtle-Seals. Replacing both attackers with Wind Drakes returns it to v4's Vampire. |
| Hill Giant and Rogue's Passage, opposing life 3 or 4 | B chooses Passage at 3 and the spare Giant at 4. C's spend-only rule chooses the spell at both totals. Its lethal exception chooses Passage at 3. |
| Hill Giant, Gray Ogre and a Clue | C chooses Ogre plus Clue with five Mountains, and Giant with four. |
| Four Mountains, Hill Giant, Capital Guard and Swab Goblin | C chooses the four-drop over two two-drops. |
| Three Plains and two Forests with Savannah Lions, Glory Seeker and Runeclaw Bear | C finds three casts and spends 2 + 1 + 2. |
| Runeclaw Bear and Ordeal of Nylea on an empty board | With four Forests C casts Bear, unlocking the Aura. With two it projects only Bear. |
| Ready Shivan Dragon, three untapped Mountains, empty hand | C finds three successive one-mana activations of the same ability. |

The report's prediction was committed at `15dc72237`. The directed fixtures and a training-pair replay check exercised the code before the holdout. The preferred checkpoint's 228,506,002 bytes matched the stored SHA-256 and produced finite policy logits. Etude also admitted and replayed a full training-pair block with the checkpoint on MLX. These checks establish behavior and replayability.

After the screen, the confirmation schedule includes both budgets for A, B and C on identical fresh deals, plus the shared v4 checkpoint baseline. It has 1,824 games. On each wide-arm replay, the other budget chooses at the same eligible positions. Calculate agreement both over those positions and over decisions where the wide arm changed v4. Use the fresh-deal difference (fast minus wide) to report strength retained. Report the gain ratio only when the wider arm improved on v4 and the denominator is distinguishable from zero.

## Running locally

Fetch the published pool files into their manifest paths and the checkpoint into the experiment's local cache. From the frozen checkout with MLX, evaluation, reports and artifact extras installed, run the screen with:

```sh
doppler run -p manabot -c prd -- .venv/bin/python -m manabot.data fetch experiments/data/mtg409/pools-v2/corpus.json
doppler run -p manabot -c prd -- .venv/bin/python -m manabot.data fetch experiments/data/mtg540/pools-v1/corpus.json
doppler run -p manabot -c prd -- .venv/bin/etude fetch 'l4_depth_stabilizers/w512l12-qk@40902' policies/00000400-raw.safetensors .runs/mtg673/checkpoint
mkdir -p .runs/mtg673/store
ETUDE_TRACK_DIR="$PWD/.runs/mtg673/store" .venv/bin/etude eval experiments/limited_heuristic_batches.py --source .runs/mtg673/store
```

The same command resumes undelivered matches. Set `MANABOT_HEURISTIC_STAGE=confirmation` for the fresh deals once the screen meets the expansion rule. Use the same stage and store with `etude report`. The `outcomes` table carries game scores, invalid counts, live timing and the evidence blob address. The `decisions` table links tactical choices to the native action ordinal. Each blob contains the deal, leg, complete attempted action sequence, both timing samples and the replay diagnostics.

## Etude runs

All runs use local hardware. The local Etude evaluator has no rental launcher or spend flag. Each cost below is the rental cost for that run.

| Stage | Scoring commit | Etude run ID | Rental cost |
| --- | --- | --- | ---: |
| Initial TLA screen | `395b6f8d1` | `limited_heuristic_batches/limited-batches-tla-screen-92b1a0eac8e0` | USD 0 |
| Initial FDN screen | `395b6f8d1` | `limited_heuristic_batches/limited-batches-fdn-screen-cd13b56f25c8` | USD 0 |

- **2026-12-02.** The initial screen delivered 319 replay-verified games and one invalid game. Replaying C against the checkpoint on TLA deal 6730106, leg 3, reproduced 608 facts at decision 1310 against the checkpoint encoder's 512-row ceiling. The TLA recipe's 2,048-row fact budget admitted the full position and yielded finite legal logits with the same checkpoint. Repeat the screen on the original deals with that encoder capacity. [Fact capacity investigation, MTG-584](loopflow://manabot/task/MTG-584)
