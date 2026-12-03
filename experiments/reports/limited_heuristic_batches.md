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

## Eight-deal screen

A and B qualified the full comparison for expansion. Against v4 on FDN, A gained 6.25 points above even and B gained 9.38. On TLA all three went 16–16 against v4. Against the common checkpoint, each arm scored below v4. All 320 games reached a replay-verified terminal result. All 319 previously completed games reproduced their full action sequences, and the repaired game reproduced all 1,310 original actions before continuing. The eight deals supplied the expansion decision only.

Screen seeds were 6730100–6730107 for TLA and 6730200–6730207 for FDN. Timing pools the candidate's live discretionary decisions. Games per second divides completed games by summed live play time, including the opponent's decisions and forced actions. Recording, replay checks and shadow choices are outside both timing measures except for in-game logging that takes place during live play.

| Population / opponent | Arm | W / L / D / invalid | Score %, 95% deal interval | Mean / p99 selector (µs) | Games/s |
| --- | --- | ---: | ---: | ---: | ---: |
| TLA / v4 | A | 16 / 16 / 0 / 0 | 50 [50, 50] | 8.7 / 72.0 | 131.15 |
| TLA / v4 | B | 16 / 16 / 0 / 0 | 50 [40.62, 59.38] | 572.0 / 4,818.3 | 18.55 |
| TLA / v4 | C | 16 / 16 / 0 / 0 | 50 [50, 50] | 230.7 / 3,075.5 | 35.05 |
| FDN / v4 | A | 18 / 14 / 0 / 0 | 56.25 [50, 65.62] | 8.7 / 47.4 | 144.36 |
| FDN / v4 | B | 19 / 13 / 0 / 0 | 59.38 [46.88, 71.88] | 526.7 / 4,457.8 | 20.00 |
| FDN / v4 | C | 14 / 18 / 0 / 0 | 43.75 [31.25, 56.25] | 207.9 / 2,475.2 | 48.73 |
| TLA / checkpoint | v4 | 14 / 18 / 0 / 0 | 43.75 [31.25, 56.25] | 11.2 / 45.5 | 0.78 |
| TLA / checkpoint | A | 10 / 22 / 0 / 0 | 31.25 [18.75, 43.75] | 24.9 / 100.4 | 0.73 |
| TLA / checkpoint | B | 13 / 19 / 0 / 0 | 40.62 [25, 53.12] | 565.8 / 5,565.4 | 0.96 |
| TLA / checkpoint | C | 13 / 19 / 0 / 0 | 40.62 [28.12, 53.12] | 327.8 / 4,632.7 | 0.74 |

| Arm | Equal-weight score vs v4, % [95% interval] | Paired gain vs checkpoint, points [95% interval] |
| --- | ---: | ---: |
| A | 53.12 [50, 57.81] | -12.5 [-21.88, -3.12] |
| B | 54.69 [46.88, 60.94] | -3.12 [-18.75, 9.38] |
| C | 46.88 [40.62, 53.12] | -3.12 [-21.88, 15.62] |

| Position | Eligible choices | Changed v4 | Affected games W / L / D / invalid | Example (opponent, deal / leg / action) |
| --- | ---: | ---: | ---: | --- |
| B · attack declaration | 1,180 | 209 | 34 / 30 / 0 / 0 | v4, 6730200 / 0 / 514 |
| B · precombat plan | 827 | 378 | 48 / 40 / 0 / 0 | v4, 6730200 / 0 / 152 |
| A · idle tapland | 28 | 14 | 9 / 4 / 0 / 0 | v4, 6730204 / 1 / 27 |
| A · land enables play | 8 | 2 | 1 / 1 / 0 / 0 | v4, 6730202 / 1 / 27 |
| A · opening colors | 3 | 3 | 1 / 2 / 0 / 0 | v4, 6730200 / 0 / 0 |
| A · repeatable blocker | 58 | 21 | 12 / 6 / 0 / 0 | v4, 6730203 / 3 / 597 |
| C · activation cost unavailable | 54 | 0 | 0 / 0 / 0 / 0 | v4, 6730207 / 1 / 411 |
| C · mana line | 1,338 | 521 | 43 / 44 / 0 / 0 | v4, 6730200 / 1 / 187 |

A changed 40 of 97 eligible local choices. B changed 587 of 2,007 combat choices. C changed 521 of 1,338 priced mana choices and retained v4 on 54 unpriced activations. A game can reach several classes and contributes once per class in the affected-game column. Its result conditions on the arm having changed a decision there. The raw replay address within each run is the arm, opponent, deal, leg and zero-based action ordinal.

On the wide B replays, B and C disagreed at 366 of 827 precombat planning positions. On FDN deal 6730200, leg 0, action 152, B cast Mild-Mannered Librarian and C preferred Felidar Savior. On the wide C replays, the two selectors differed at 454 of 1,197 compared first-main decisions. On leg 1 of the same deal, action 181, C opened a 2 + 2 line with Courageous Goblin and B passed. C's tactical exception changed its spend-only first action once. A better visible next-turn curve existed on 264 of 1,023 priced decisions where C could estimate the selected line's curve. The screen produced no shadow errors.

In the directed attack fixture, B activated Rogue's Passage and won that turn at 3 opposing life. At 4 opposing life it cast the spare Hill Giant and survived the return turn. The forced Passage attack at 4 lost on the return. With six Swamps and two copies of Hero's Downfall, C priced one three-mana spell against a lone Gray Ogre. Adding a second opposing creature enabled the second payment. The land timing and Clue fixtures also reproduced their specified reversals.

## Fresh-deal confirmation

**B, preparing an attack, earned independent replication.** It went 51–45 against v4 on TLA and 59–37 on FDN. The equal-weight score was 57.3% (95% whole-deal interval 52.1–63.0%). On the same TLA deals against the checkpoint, B went 49–47 and v4 went 47–49. The paired gain of 2.1 points (−7.3 to +11.5) was positive, meeting the preregistered adoption rule, but missed the three-point prediction. Both budgets of B cleared the adoption rule. The larger budget's joint prediction was refuted. A and C finished within the predicted five points of even. Neither qualified for adoption.

All 1,824 games had a scored outcome and a matching terminal replay. Each cell contains the four crossed legs of 24 fresh deals. TLA used seeds 6730108–6730131 and FDN used 6730208–6730231. Within each set all 48 deck entries were distinct and none appeared in the screen. All model seats used the pinned raw update-400 policy. Its sampled decisions passed the legal-logit shape and finiteness checks. No deal blocks or shadow comparisons were missing.

| Arm | Equal-weight score vs v4, % [95% interval] | Paired gain vs checkpoint, points [95% interval] |
| --- | ---: | ---: |
| A | 50.52 [47.92, 53.12] | 0 [-5.21, 5.21] |
| B | 57.29 [52.08, 63.02] | 2.08 [-7.29, 11.46] |
| C | 47.92 [43.75, 52.08] | -3.12 [-10.42, 4.17] |
| A fast | 50 [47.4, 52.6] | -1.04 [-7.29, 5.21] |
| B fast | 56.77 [52.08, 61.46] | 2.08 [-7.29, 12.5] |
| C fast | 47.92 [43.75, 52.08] | -3.12 [-10.42, 4.17] |

The checkpoint comparison measures transfer to one trained opponent. The two extra wins for B could plausibly reverse on new deals. FDN supplied most of B's head-to-head advantage. A's small aggregate advantage also depended on FDN. C's mana-spending changes did not yield a positive score in either set.

### Game results and live cost

| Population / opponent | Arm | W / L / D / invalid | Score %, 95% deal interval | Mean / p99 selector (µs) | Games/s |
| --- | --- | ---: | ---: | ---: | ---: |
| TLA / v4 | A | 46 / 50 / 0 / 0 | 47.92 [44.79, 50] | 11.2 / 81.7 | 79.43 |
| TLA / v4 | B | 51 / 45 / 0 / 0 | 53.12 [45.83, 60.42] | 725.4 / 6,859.6 | 11.93 |
| TLA / v4 | C | 45 / 51 / 0 / 0 | 46.88 [40.62, 53.12] | 233.6 / 3,288.6 | 28.02 |
| TLA / v4 | A fast | 45 / 51 / 0 / 0 | 46.88 [43.75, 50] | 9.5 / 65.1 | 79.09 |
| TLA / v4 | B fast | 51 / 45 / 0 / 0 | 53.12 [46.88, 59.38] | 692.4 / 5,556.1 | 12.70 |
| TLA / v4 | C fast | 45 / 51 / 0 / 0 | 46.88 [40.62, 53.12] | 219.0 / 3,159.8 | 29.46 |
| FDN / v4 | A | 51 / 45 / 0 / 0 | 53.12 [48.96, 57.29] | 10.5 / 80.1 | 116.94 |
| FDN / v4 | B | 59 / 37 / 0 / 0 | 61.46 [54.17, 69.79] | 799.9 / 5,750.2 | 14.06 |
| FDN / v4 | C | 47 / 49 / 0 / 0 | 48.96 [42.71, 55.21] | 276.3 / 3,423.0 | 34.28 |
| FDN / v4 | A fast | 51 / 45 / 0 / 0 | 53.12 [48.96, 57.29] | 9.5 / 72.4 | 113.74 |
| FDN / v4 | B fast | 58 / 38 / 0 / 0 | 60.42 [53.12, 67.71] | 801.2 / 5,724.9 | 13.83 |
| FDN / v4 | C fast | 47 / 49 / 0 / 0 | 48.96 [42.71, 55.21] | 252.9 / 3,351.2 | 36.45 |
| TLA / checkpoint | v4 | 47 / 49 / 0 / 0 | 48.96 [40.62, 56.25] | 14.4 / 46.5 | 0.81 |
| TLA / checkpoint | A | 47 / 49 / 0 / 0 | 48.96 [41.67, 56.25] | 29.4 / 107.5 | 0.82 |
| TLA / checkpoint | B | 49 / 47 / 0 / 0 | 51.04 [41.67, 60.42] | 952.9 / 9,977.0 | 0.86 |
| TLA / checkpoint | C | 44 / 52 / 0 / 0 | 45.83 [38.54, 53.12] | 495.2 / 7,076.5 | 0.87 |
| TLA / checkpoint | A fast | 46 / 50 / 0 / 0 | 47.92 [40.62, 55.21] | 21.7 / 80.9 | 0.83 |
| TLA / checkpoint | B fast | 49 / 47 / 0 / 0 | 51.04 [41.67, 60.42] | 949.9 / 9,726.3 | 0.83 |
| TLA / checkpoint | C fast | 44 / 52 / 0 / 0 | 45.83 [38.54, 53.12] | 434.1 / 6,342.7 | 0.91 |

### What changed on the board

The wide arms identified 396 of 32,978 discretionary choices for A, 7,025 of 27,088 for B, and 4,341 of 26,708 for C. B changed 1,249 precombat choices and 723 attacker declarations. B and C preferred different actions on 1,306 of 2,779 eligible B precombat positions, and on 1,576 of 3,894 compared first-main positions from C's games. For example, on FDN deal 6730225, leg 0, action 195, B cast Llanowar Elves while C and v4 cast Bite Down. On FDN deal 6730216, leg 2, action 212, C cast Courageous Goblin while B and v4 cast Burst Lightning. Each comparison used the same recorded position.

| Position | Eligible choices | Changed v4 | Affected games W / L / D / invalid | Example (opponent, deal / leg / action) |
| --- | ---: | ---: | ---: | --- |
| B · attack declaration | 4,246 | 723 | 126 / 94 / 0 / 0 | v4, 6730225 / 0 / 393 |
| B · precombat plan | 2,779 | 1,249 | 156 / 116 / 0 / 0 | v4, 6730225 / 0 / 195 |
| A · idle tapland | 87 | 44 | 18 / 19 / 0 / 0 | v4, 6730219 / 0 / 6 |
| A · land enables play | 46 | 12 | 5 / 6 / 0 / 0 | v4, 6730226 / 3 / 76 |
| A · land enables spell | 2 | 2 | 0 / 2 / 0 / 0 | v4, 6730120 / 0 / 6 |
| A · opening colors | 6 | 6 | 2 / 4 / 0 / 0 | v4, 6730214 / 2 / 0 |
| A · repeatable blocker | 255 | 61 | 26 / 21 / 0 / 0 | v4, 6730219 / 2 / 210 |
| C · activation cost unavailable | 102 | 0 | 0 / 0 / 0 / 0 | v4, 6730216 / 3 / 303 |
| C · mana line | 4,239 | 1,841 | 136 / 142 / 0 / 0 | v4, 6730216 / 2 / 212 |

C selected lines with three or more payments at 149 decisions, including a five-payment line. Its tactical exception changed the spend-only choice 15 times in 4,239 priced positions. At 959 of 3,250 priced choices with an available selected-line curve estimate, another line offered a better visible next-turn curve. C retained the native choice at 102 unpriced activations. The frozen log records an attack or mana choice per eligible position. It does not measure how often the search exhausted its expansion budget.

### How much strength did the smaller search retain?

Fast B retained 92.9% of the wide arm's observed gain above even against v4 (6.77 of 7.29 points). The paired difference was −0.52 points across the two sets (95% interval −2.60 to +1.56). The checkpoint gain for wide B was too uncertain for a retention ratio. The table compares both budgets on each wide-arm replay, then compares their actual games on paired deals.

| Arm | Same choices, all eligible | Same choices, v4 changes | Fast minus wide TLA / v4 (points) | Fast minus wide FDN / v4 | Fast minus wide TLA / checkpoint |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 373/396 | 113/125 | -1.04 [-3.12, 0] | 0 [0, 0] | -1.04 [-4.17, 2.08] |
| B | 6,911/7,025 | 1,858/1,972 | 0 [-4.17, 4.17] | -1.04 [-3.12, 0] | 0 [-6.25, 5.21] |
| C | 4,323/4,341 | 1,831/1,841 | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |

On TLA against v4, the smaller B search reduced p99 discretionary latency from 6.86 to 5.56 ms and increased throughput from 11.93 to 12.70 games/s. On FDN its p99 was similar and its throughput was slightly lower. The larger budget has no resolved strength advantage here. Use bounded B as the candidate for an independent replication, keeping native-v4 as the published control. The result comes from selecting among three candidates on two held-out sets, with one sampled checkpoint and one training seed. More opponents and fresh deals would clarify whether the FDN advantage transfers.

## Running locally

Fetch the published pool files into their manifest paths and the checkpoint into the experiment's local cache. From the frozen checkout with MLX, evaluation, reports and artifact extras installed, run the screen with:

```sh
doppler run -p manabot -c prd -- .venv/bin/python -m manabot.data fetch experiments/data/mtg409/pools-v2/corpus.json
doppler run -p manabot -c prd -- .venv/bin/python -m manabot.data fetch experiments/data/mtg540/pools-v1/corpus.json
doppler run -p manabot -c prd -- .venv/bin/etude fetch 'l4_depth_stabilizers/w512l12-qk@40902' policies/00000400-raw.safetensors .runs/mtg673/checkpoint
mkdir -p .runs/mtg673/scored
ETUDE_TRACK_DIR="$PWD/.runs/mtg673/scored" .venv/bin/etude eval experiments/limited_heuristic_batches.py --source .runs/mtg673/scored
```

The same command resumes undelivered matches. Set `MANABOT_HEURISTIC_STAGE=confirmation` for the fresh deals once the screen meets the expansion rule. Use the same stage and store with `etude report`. The `outcomes` table carries game scores, invalid counts, live timing and the evidence blob address. The `decisions` table links tactical choices to the native action ordinal. Each blob contains the deal, leg, complete attempted action sequence, both timing samples and the replay diagnostics.

## Etude runs

Run dates use Pacific time. All runs use local hardware. The local Etude evaluator has no rental launcher or spend flag. Each cost below is the rental cost for that run.

| Stage | Scoring commit | Etude run ID | Rental cost |
| --- | --- | --- | ---: |
| Initial TLA screen | `395b6f8d1` | `limited_heuristic_batches/limited-batches-tla-screen-92b1a0eac8e0` | USD 0 |
| Initial FDN screen | `395b6f8d1` | `limited_heuristic_batches/limited-batches-fdn-screen-cd13b56f25c8` | USD 0 |
| Complete TLA screen | `d79efeccb` | `limited_heuristic_batches/limited-batches-tla-screen-92b1a0eac8e0` | USD 0 |
| Complete FDN screen | `d79efeccb` | `limited_heuristic_batches/limited-batches-fdn-screen-cd13b56f25c8` | USD 0 |
| TLA confirmation | `d79efeccb` | `limited_heuristic_batches/limited-batches-tla-confirmation-2c9340552d1e` | USD 0 |
| FDN confirmation | `d79efeccb` | `limited_heuristic_batches/limited-batches-fdn-confirmation-dd261db8c3fc` | USD 0 |

- **2026-12-02.** The initial screen delivered 319 replay-verified games and one invalid game. Replaying C against the checkpoint on TLA deal 6730106, leg 3, reproduced 608 facts at decision 1310 against the checkpoint encoder's 512-row ceiling. The TLA recipe's 2,048-row fact budget admitted the full position and yielded finite legal logits with the same checkpoint. Repeat the screen on the original deals with that encoder capacity. [Fact capacity investigation, MTG-584](loopflow://manabot/task/MTG-584)

Etude gave both screen passes the same tournament IDs. Separate data archives preserve each scoring revision. Fetch the evidence with `python -m manabot.data fetch experiments/data/mtg673` and unpack each archive into its own directory. Each block contains its outcome and decision tables and a `blobs.zip` keyed by the outcome row's `blob` column. In the initial TLA screen, blob `9982ffedd6af39fd1ddab48c5031617f070ae4a5b3f40c1f72e936604f662b2f` holds the stopped game's deal, leg and every native action leading to the overflow. The complete screen and confirmation archives each include their rendered Etude report. The confirmation archive also includes the numerical readout with results for each fast and wide position class. No rental was opened.
