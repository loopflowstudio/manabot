# Which Limited decisions improve on native-v4?

## Question

Which of three independent changes to `native-v4` earns a larger test or adoption on held-out Limited games? Each arm alters one class of decisions on top of frozen `native-v4`:

- **Local decisions (A):** color- and curve-aware opening keeps, playing taplands on idle turns, and favoring creatures that repeatedly block visible attackers profitably.
- **Attack planning (B):** comparing the current attack against precombat preparation (equipment, removal, tapping blockers, evasion, haste, or holding a trick) using bounded combat rollouts.
- **Mana sequencing (C):** enumerating productive cast and activation lines ranked by total mana spent, mana spent on spells, and largest individual payments, with a lethal/save exception.

We measure each arm against frozen `native-v4` separately on Avatar: The Last Airbender (TLA) and Foundations (FDN) trophy decks, and compare each arm against `native-v4` on the same TLA deals facing one trained TLA neural policy. No arm trains, so there are no independent training seeds; the trained-opponent readout is conditional on one checkpoint. The rental cap is USD 0 (local hardware only).

**Prediction before scoring** (committed at `15dc72237`): Attack planning (B) will score at least 55% against `native-v4` averaged equally across TLA and FDN (+5.0 points above even), and at least +3.0 points above `native-v4` against the pinned TLA checkpoint. Falling below either threshold refutes the prediction. Local decisions (A) and mana sequencing (C) are expected to finish within 5 points of even against `native-v4`. Draws count as half a win.

## Method

Every arm plays identical randomly sampled deck pairs from the held-out playable trophy corpora for TLA and FDN, using closed decklists with their original sideboards and a 64-offer cap for heuristic seats. Each deal plays four crossed legs (both deck orders × both native seats), removing deck-strength and seat-order bias from the paired comparisons. No engine rules changed during the experiment.

Against the trained TLA opponent — the raw update-400 policy from `l4_depth_stabilizers/w512l12-qk@40902` running sampled float32 inference on MLX — every policy draw is keyed by population, deal, leg, and checkpoint decision ordinal so the opponent's randomness is matched across arms. For that checkpoint comparison, we subtract `native-v4`'s outcome from each arm's outcome on the same deal and leg before averaging. Uncertainty intervals resample whole four-leg deals 10,000 times (seed 673), reusing deal draws across arms within each format and resampling formats independently for the equal-weight mean.

The experiment separates **single-step rule or policy compute** from **search-assisted compute**:

- **Single-step selectors:** `native-v4` (~0.005 ms/decision in heuristic games), bounded local decisions (A fast, static mana-source matching), and the neural checkpoint's single forward pass (~1.1–1.2 seconds per game end-to-end on MLX).
- **Search-assisted selectors:** wide local decisions (A wide, cloning once to check follow-ups after two candidate land drops), attack planning (B), and mana sequencing (C). Both B and C clone the game state with a viewer-bound closed-deck hypothesis (filling unseen opponent slots with Plains and resampling hidden zones, never peeking at hidden information) and roll out legal continuations in Python. Wide B explores up to 12 first actions for 96 native decisions per combat line (bounded B: 4 actions, 48 decisions); wide C explores up to 96 cast/activation continuations to depth 5 (bounded C: 20 continuations to depth 3).

Scoring ran in two strictly separated stages: an **8-deal screen** per format (320 games) to verify replay integrity, reversal behavior, and expansion criteria, followed by a **disjoint 24-deal confirmation** per format (1,824 games across wide and bounded variants of A, B, and C plus `native-v4` vs the checkpoint). None of the 48 confirmation decks per format appeared in the screen. Live selector latency covers discretionary choices only; recording, replay verification, and shadow comparisons run outside live timing. All source rules, reversal fixtures, and implementation details live in the [research synthesis](../../reports/Limited%20gameplay%20heuristics.md) and [experiment script](../limited_heuristic_batches.py).

## Results

### How did the three arms score against native-v4 and the trained checkpoint?

On the 24 fresh confirmation deals per format (1,824 games, 0 invalid, 0 missing), **attack planning (B) was the only arm that clearly beat `native-v4`, gaining +7.3 points across the two formats (57.3%, 95% interval +2.1 to +13.0 points).** Almost all of that edge came from Foundations, where wide B gained **+11.5 points** (+4.2 to +19.8, 59–37; 9 deals won, 14 tied, 1 lost). On TLA against `native-v4`, its gain narrowed to **+3.1 points** (−4.2 to +10.4, 51–45; 9–9–6 in deals), spanning even. Against the trained TLA checkpoint, `native-v4` scored 49.0% (47–49) and wide B scored 51.0% (49–47): a paired gain of **+2.1 points** (−7.3 to +11.5; 8 deals better, 10 tied, 6 worse). That missed the preregistered +3.0-point checkpoint prediction and sits well inside deal noise.

**Local decisions (A)** finished at **+0.5 points** against `native-v4` (50.5%, −2.1 to +3.1) and **0.0 points** (−5.2 to +5.2) against the TLA checkpoint, matching the expectation of staying near even. **Mana sequencing (C)** lost ground in every cell: **−2.1 points** against `native-v4` (47.9%, −6.2 to +2.1) and **−3.1 points** (−10.4 to +4.2) against the checkpoint. On shared deals against `native-v4`, wide B outperformed wide A by **+6.8 points** (+1.0 to +12.5) and wide C by **+9.4 points** (+3.1 to +15.6).

| Candidate (wide search) | Two-set gain vs `native-v4` | Foundations vs `native-v4` (96 games) | Avatar: TLA vs `native-v4` (96 games) | Paired gain vs TLA checkpoint (96 games) | Mean / p99 decision time | Throughput vs `native-v4` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `native-v4` (incumbent) | 0.0 pts (baseline) | 50.0% (reference) | 50.0% (reference) | 0.0 pts (47–49–0, 0 inv) | 0.005 / 0.06 ms | — (mirror not run) |
| Local decisions (A) | +0.5 pts [−2.1, +3.1] | +3.1 pts [−1.0, +7.3] · 51–45–0 | −2.1 pts [−5.2, 0.0] · 46–50–0 | 0.0 pts [−5.2, +5.2] · 47–49–0 | 0.011 / 0.08 ms | 285,900–421,000 games/hr |
| Attack planning (B) | **+7.3 pts [+2.1, +13.0]** | **+11.5 pts [+4.2, +19.8]** · 59–37–0 | +3.1 pts [−4.2, +10.4] · 51–45–0 | +2.1 pts [−7.3, +11.5] · 49–47–0 | 0.73–0.80 / 5.8–6.9 ms | 42,900–50,600 games/hr |
| Mana sequencing (C) | −2.1 pts [−6.2, +2.1] | −1.0 pts [−7.3, +5.2] · 47–49–0 | −3.1 pts [−9.4, +3.1] · 45–51–0 | −3.1 pts [−10.4, +4.2] · 44–52–0 | 0.23–0.28 / 3.3–3.4 ms | 100,900–123,400 games/hr |

*Records show W–L–D; invalid games were 0 in every confirmation cell. `native-v4` did not play a mirror cell; its decision time reflects embedded native calls inside heuristic games (~0.005 ms mean; 0.014 ms including Python wrapper dispatch in checkpoint games). Throughput range spans TLA (lower) to FDN (higher).*

### How does search cost compare with single-step play, and did bounded search keep the gain?

**Bounded attack planning (B fast) retained 92.9% of wide B's observed gain over `native-v4` (+6.8 vs +7.3 points; paired fast-minus-wide difference −0.5 points, −2.6 to +1.6) and matched wide B exactly against the checkpoint (+2.1 points, −7.3 to +12.5).** On identical recorded positions from wide B's games, bounded B agreed with wide B on **98.4%** of eligible decisions (6,911 of 7,025) and **94.2%** of decisions where wide B overrode `native-v4` (1,858 of 1,972). Bounded C agreed on **99.6%** of eligible decisions and produced identical game scores to wide C in every cell.

In pure heuristic play, however, **even bounded B remained ~150× slower per discretionary decision than `native-v4`** (0.69–0.80 ms vs ~0.005 ms), cutting throughput roughly 6–8× compared with local decisions (45,700–49,800 games/hr vs 284,700–409,500 games/hr). Shrinking B's cap from 12 actions / 96 steps to 4 actions / 48 steps lowered TLA p99 latency from 6.86 ms to 5.56 ms and lifted TLA throughput from 42,900 to 45,700 games/hr, but made almost no difference to mean latency on FDN (0.80 vs 0.80 ms) because most Limited first-main phases already have at most four non-land actions and resolve combat within 48 steps.

Against the MLX neural checkpoint, **policy inference dominated wall time (~1.1–1.2 seconds per game, 2,920–3,290 games/hr across all arms)**, so search overhead disappeared from end-to-end throughput: wide B ran at **3,090 games/hr** vs **2,920 games/hr** for `native-v4` (slightly faster overall because B's games averaged 98 discretionary decisions vs 112 for `native-v4`).

| Strategy & compute class | Agreement with wide (all / changed `v4`) | Fast minus wide vs `native-v4` | Fast minus wide vs TLA checkpoint | Mean / p99 time vs `v4` (TLA · FDN) | Throughput vs `v4` (TLA · FDN) | Throughput vs TLA checkpoint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `native-v4` (single-step native) | — | — | — | 0.005 / 0.06 ms | — (mirror not run) | 2,920 games/hr |
| Local A, bounded (single-step) | 94.2% / 90.4% | −0.5 pts [−1.6, 0.0] | −1.0 pts [−4.2, +2.1] | 0.010 / 0.07 ms · 0.010 / 0.07 ms | 284,700 · 409,500 games/hr | 3,000 games/hr |
| Local A, wide (1-step land clone) | reference | reference | reference | 0.011 / 0.08 ms · 0.011 / 0.08 ms | 285,900 · 421,000 games/hr | 2,960 games/hr |
| Attack B, bounded (4 acts × 48) | 98.4% / 94.2% | −0.5 pts [−2.6, +1.6] | 0.0 pts [−6.2, +5.2] | 0.69 / 5.56 ms · 0.80 / 5.72 ms | 45,700 · 49,800 games/hr | 2,980 games/hr |
| Attack B, wide (12 acts × 96) | reference | reference | reference | 0.73 / 6.86 ms · 0.80 / 5.75 ms | 42,900 · 50,600 games/hr | 3,090 games/hr |
| Mana C, bounded (20 nodes, depth 3) | 99.6% / 99.5% | 0.0 pts [0.0, 0.0] | 0.0 pts [0.0, 0.0] | 0.22 / 3.16 ms · 0.25 / 3.35 ms | 106,100 · 131,200 games/hr | 3,290 games/hr |
| Mana C, wide (96 nodes, depth 5) | reference | reference | reference | 0.23 / 3.29 ms · 0.28 / 3.42 ms | 100,900 · 123,400 games/hr | 3,140 games/hr |

*Checkpoint-cell selector times were slightly higher across all arms due to longer board states: 0.014 / 0.047 ms (`native-v4`), 0.022 / 0.081 ms (A fast), 0.029 / 0.108 ms (A wide), 0.95 / 9.73 ms (B fast), 0.95 / 9.98 ms (B wide), 0.43 / 6.34 ms (C fast), and 0.50 / 7.08 ms (C wide).*

### What changed on the board, and where did attack planning and mana sequencing disagree?

**Coverage explains why A was quiet while B and C moved games.** Across the 288 confirmation games per wide arm, A flagged only **1.2%** of discretionary decisions (396 of 32,978) and changed `native-v4` on **0.4%** (125 total; opening-color mulligans fired only 6 times in 288 games). By contrast, B evaluated **25.9%** of discretionary decisions (7,025 of 27,088) and overrode `native-v4` **1,972 times** (7.3% of all discretionary choices — 8.6% on FDN vs 6.7% on TLA). C evaluated **16.3%** (4,341 of 26,708) and overrode `native-v4` **1,841 times** (6.9%), finding 149 lines of three to five payments (including one five-payment line) and firing its lethal/save exception 15 times in 4,239 priced choices. C retained `native-v4` on 102 unpriced activations. On 959 of 3,250 priced decisions with a selected-line curve estimate (29.5%), another legal line offered a stronger visible next-turn curve.

**Attack planning and mana sequencing frequently pulled in opposite directions.** Evaluated on the exact same recorded first-main positions, wide B and wide C chose different actions on **47.0%** of B's eligible precombat positions (1,306 of 2,779) and **40.5%** of C's compared first-main positions (1,576 of 3,894). For example:
- On FDN deal 6730225, leg 0, action 195 (turn 9, first main), B cast **Llanowar Elves**, whereas C and `native-v4` cast **Bite Down**.
- On FDN deal 6730216, leg 2, action 212 (turn 9, first main), C cast **Courageous Goblin** to spend 2 mana, whereas B and `native-v4` cast **Burst Lightning** to shape combat.

| Position class (wide arms, confirmation) | Eligible choices | Changed `native-v4` | Affected games (W–L–D, 0 inv) | Replay example (opponent, deal / leg / action) |
| --- | ---: | ---: | ---: | --- |
| Attack planning · precombat plan | 2,779 | 1,249 | 156–116–0 | `native-v4`, 6730225 / 0 / 195 |
| Attack planning · attack declaration | 4,246 | 723 | 126–94–0 | `native-v4`, 6730225 / 0 / 393 |
| Local decisions · repeatable blocker | 255 | 61 | 26–21–0 | `native-v4`, 6730219 / 2 / 210 |
| Local decisions · idle tapland | 87 | 44 | 18–19–0 | `native-v4`, 6730219 / 0 / 6 |
| Local decisions · land enables play / spell | 48 | 14 | 5–8–0 | `native-v4`, 6730226 / 3 / 76 |
| Local decisions · opening colors | 6 | 6 | 2–4–0 | `native-v4`, 6730214 / 2 / 0 |
| Mana sequencing · priced mana line | 4,239 | 1,841 | 136–142–0 | `native-v4`, 6730216 / 2 / 212 |
| Mana sequencing · unpriced activation (kept `v4`) | 102 | 0 | 0–0–0 | `native-v4`, 6730216 / 3 / 303 |

*Affected-game records condition on the arm changing at least one decision in that class; one game can contribute to multiple classes. Playing-strength conclusions rest on the unconditional paired deal results above.*

### What did the earlier eight-deal screen show?

The eight-deal screen (320 games) was used only to decide whether to expand to the 24-deal confirmation. On the initial pass (`395b6f8d1`), 319 games passed replay and **1 game was invalid** (TLA deal 6730106, leg 3, C vs checkpoint: 608 facts exceeded the encoder's 512-fact cap at action 1,310, leaving that cell at 12–19–0 with 1 missing game out of 32). Raising the checkpoint encoder ceiling to TLA's 2,048-fact budget (`d79efeccb`) reproduced all 319 prior games action-for-action and all 1,310 prior actions of the interrupted game, which then finished as a win for C at action 1,386 (0 invalid in 320 games).

In the completed screen, A (+6.3 points on FDN) and B (+9.4 points on FDN) cleared the +5-point expansion rule while all three arms went 16–16 against `native-v4` on TLA and scored below `native-v4` against the TLA checkpoint (A −12.5, B −3.1, C −3.1 points). Full screen numbers appear in the appendix.

## What they support

Reading the numbers as a whole — rather than treating the preregistered screen/confirmation selection rule as automatic adoption — supports four conclusions:

1. **Attack planning (B) produces a genuine head-to-head gain over `native-v4`, but it is heavily concentrated in Foundations and unproven against trained play.** Against `native-v4`, wide B beat the incumbent by +7.3 points [+2.1, +13.0] across both sets and beat both competing arms on shared deals. Yet the gain splits sharply: **+11.5 points** [+4.2, +19.8] on FDN vs **+3.1 points** [−4.2, +10.4] on TLA (FDN-minus-TLA gap +8.3 points, [−2.1, +19.8]). Against the trained TLA checkpoint, the +2.1-point paired difference [−7.3, +11.5] spans zero by a wide margin and **refutes the preregistered +3.0-point checkpoint prediction**.
2. **Mana maximization without board or combat context (C) hurts play.** Pure spend-first sequencing changed nearly as many decisions as B (1,841 vs 1,972), disagreed with B on ~40–47% of first-main positions, and finished negative in every cell (−1.0 FDN vs `v4`, −3.1 TLA vs `v4`, −3.1 TLA vs checkpoint). Spending maximum mana routinely overrides tactical combat plays and discards next-turn curve flexibility.
3. **Narrow local overrides (A) are too infrequent to move overall Limited strength.** Changing 0.4% of discretionary decisions leaves match outcomes within ~2 points of `native-v4` (+0.5 points vs `v4`, 0.0 points vs checkpoint). Local rules can still fix clear isolated mistakes, but three narrow rules do not materially strengthen the bot.
4. **The noise floor on 24 deals cannot resolve small transfer gains, and the wider search cap bought nothing.** On 24 four-leg deals, deal-level standard errors were 1.4–4.1 points against `native-v4` and 2.6–4.7 points for paired differences against the checkpoint (giving 15–20-point 95% intervals for active planners against the checkpoint). A real +2 to +3 point transfer gain is buried below that noise floor. Meanwhile, bounded B matched wide B on 98.4% of eligible positions and kept 92.9% of its observed `v4` gain, so there is no evidence here that expanding past 4 first actions or 48 combat steps helps.

**Controls and attribution:** Deck strength and play/draw advantage were removed by crossing both decks and both seats across identical closed-decklist pairs. No engine rules changed; the only code change between the initial and completed screen was raising the checkpoint observation encoder's `max_facts` cap from 512 to 2,048, verified to preserve every prior action identically. Compute regimes stay separated: `native-v4` is a ~0.005 ms single-step native rule selector, whereas B's gains come from ~0.7–0.8 ms Python search rollouts (~150× slower per decision, though negligible next to MLX policy inference).

**What the numbers cannot settle:**
- Whether B's advantage transfers to trained neural policies (especially on FDN, where B's gain against `native-v4` was largest and no FDN checkpoint was tested).
- Whether the FDN-over-TLA gap (+8.3 points, [−2.1, +19.8]) reflects combat-centric format structure in Foundations or deal-sampling noise.
- Whether porting bounded B to Rust would bring its selector latency close enough to `native-v4` to justify running it inside high-throughput self-play or evaluation loops.

## Recommendation

- **Keep `native-v4` as the incumbent today.** Do not adopt A, B, or C into `native-v4` on these numbers: B's joint checkpoint prediction was refuted, its TLA transfer interval spans −7.3 to +11.5 points, its Python search is ~150× slower per decision than `native-v4`, and B was selected as the winner of three candidates evaluated on the same deals.
- **Advance bounded attack planning (B fast) to an independent replication and native cost study.** Test bounded B (4 actions × 48 steps) on a fresh set of deals against **multiple trained opponents** — including both TLA and FDN checkpoints across at least two independent training seeds — and prototype it in Rust to measure its true native throughput cost.
- **Retire C's spend-first ranking as a standalone selector, and do not ship A's current three narrow overrides.** Mana sequencing belongs inside a board- and combat-aware evaluator rather than as a pure spend maximizer.

**What would change this recommendation:**
- **Promote bounded B to replace or augment `native-v4`** if an independent replication resolves a positive paired gain against trained opponents across formats (not just against `native-v4`) and a native Rust implementation keeps self-play/eval throughput acceptable.
- **Keep `native-v4` permanently and drop B** if independent replication shows that B's gain is mostly `native-v4` exploitation on FDN and vanishes against trained checkpoints.

## Caveats

- **Strongest confound — opponent specificity:** Attack planning simulates combat assuming `native-v4` blocking (`managym.Heuristic`) and checks an all-out attack line against it. That can directly exploit predictable `native-v4` blocks or passes without generalizing to neural policies or human opponents. The sharp drop from +11.5 points on FDN vs `native-v4` to +2.1 points [−7.3, +11.5] against the TLA checkpoint is consistent with partial opponent specificity (as well as format differences and noise).
- **Selection across three arms:** B was chosen from three independent candidates on the same 24 confirmation deals; its marginal interval overstates precision for a post-selection winner.
- **Zero training-seed replication:** No heuristic arm trained, and the neural opponent is a single checkpoint from a single training seed (`w512l12-qk@40902`, update 400). Checkpoint transfer variance across training seeds and checkpoints is unmeasured.
- **Single-format checkpoint test:** The trained opponent was tested only on TLA — not on FDN, where B's head-to-head gain over `native-v4` was largest.
- **Unlogged budget exhaustion & Python overhead:** The frozen decision log records the chosen line per eligible position but does not count how often wide or bounded search hit its expansion cap. All candidate selectors ran in Python over `managym` bindings; live throughput comparisons against native Rust `native-v4` include Python dispatch and cloning overhead.

---

## Appendix: Evidence, runs, and reproduction

### Dated changes

- **2026-12-02.** The initial screen (`395b6f8d1`) delivered 319 replay-verified games and 1 invalid game. Replaying mana sequencing (C) against the checkpoint on TLA deal 6730106, leg 3 reproduced 608 facts at decision 1,310 against the checkpoint encoder's 512-row ceiling (blob `9982ffedd6af39fd1ddab48c5031617f070ae4a5b3f40c1f72e936604f662b2f`). Adopting the TLA recipe's 2,048-row fact budget (`d79efeccb`) admitted the full position with finite legal logits using the same checkpoint, reproduced all 319 completed games and all 1,310 prior actions of the interrupted game identically, and completed the interrupted game as a win for C at action 1,386. The full screen was repeated at `d79efeccb` so every reported cell shares one scoring revision. [Fact capacity investigation, MTG-584](loopflow://manabot/task/MTG-584)

### Etude runs and costs

All runs executed on local hardware with no cloud rental (`USD 0`). Etude assigned both screen passes the same tournament IDs; separate archives preserve each revision.

| Stage | Scoring commit | Etude run ID | Games (valid / invalid) | Rental cost |
| --- | --- | --- | ---: | ---: |
| Initial TLA screen | `395b6f8d1` | `limited_heuristic_batches/limited-batches-tla-screen-92b1a0eac8e0` | 223 / 1 | USD 0 |
| Initial FDN screen | `395b6f8d1` | `limited_heuristic_batches/limited-batches-fdn-screen-cd13b56f25c8` | 96 / 0 | USD 0 |
| Complete TLA screen | `d79efeccb` | `limited_heuristic_batches/limited-batches-tla-screen-92b1a0eac8e0` | 224 / 0 | USD 0 |
| Complete FDN screen | `d79efeccb` | `limited_heuristic_batches/limited-batches-fdn-screen-cd13b56f25c8` | 96 / 0 | USD 0 |
| TLA confirmation | `d79efeccb` | `limited_heuristic_batches/limited-batches-tla-confirmation-2c9340552d1e` | 1,248 / 0 | USD 0 |
| FDN confirmation | `d79efeccb` | `limited_heuristic_batches/limited-batches-fdn-confirmation-dd261db8c3fc` | 576 / 0 | USD 0 |

### Complete eight-deal screen results (expansion stage only)

Screen seeds were `6730100`–`6730107` (TLA) and `6730200`–`6730207` (FDN). In the initial screen at `395b6f8d1`, mana sequencing (C) vs the TLA checkpoint finished **12–19–0 with 1 invalid game out of 32** (kept in the denominator as missing, never scored as zero or dropped); all other nine cells were identical to the completed screen below.

| Population & opponent | Arm (wide) | W / L / D / invalid | Score %, 95% deal interval | Mean / p99 decision time | Throughput |
| --- | --- | ---: | ---: | ---: | ---: |
| Avatar: TLA vs `native-v4` | Local (A) | 16 / 16 / 0 / 0 | 50.0% [50.0, 50.0] | 0.009 / 0.072 ms | 472,200 games/hr (131.2 g/s) |
| Avatar: TLA vs `native-v4` | Attack (B) | 16 / 16 / 0 / 0 | 50.0% [40.6, 59.4] | 0.57 / 4.82 ms | 66,800 games/hr (18.6 g/s) |
| Avatar: TLA vs `native-v4` | Mana (C) | 16 / 16 / 0 / 0 | 50.0% [50.0, 50.0] | 0.23 / 3.08 ms | 126,200 games/hr (35.1 g/s) |
| Foundations vs `native-v4` | Local (A) | 18 / 14 / 0 / 0 | 56.3% [50.0, 65.6] | 0.009 / 0.047 ms | 519,700 games/hr (144.4 g/s) |
| Foundations vs `native-v4` | Attack (B) | 19 / 13 / 0 / 0 | 59.4% [46.9, 71.9] | 0.53 / 4.46 ms | 72,000 games/hr (20.0 g/s) |
| Foundations vs `native-v4` | Mana (C) | 14 / 18 / 0 / 0 | 43.8% [31.3, 56.3] | 0.21 / 2.48 ms | 175,400 games/hr (48.7 g/s) |
| Avatar: TLA vs checkpoint | `native-v4` | 14 / 18 / 0 / 0 | 43.8% [31.3, 56.3] | 0.011 / 0.046 ms | 2,810 games/hr (0.78 g/s) |
| Avatar: TLA vs checkpoint | Local (A) | 10 / 22 / 0 / 0 | 31.3% [18.8, 43.8] | 0.025 / 0.100 ms | 2,630 games/hr (0.73 g/s) |
| Avatar: TLA vs checkpoint | Attack (B) | 13 / 19 / 0 / 0 | 40.6% [25.0, 53.1] | 0.57 / 5.57 ms | 3,440 games/hr (0.96 g/s) |
| Avatar: TLA vs checkpoint | Mana (C) | 13 / 19 / 0 / 0 | 40.6% [28.1, 53.1] | 0.33 / 4.63 ms | 2,680 games/hr (0.74 g/s) |

Screen summaries: equal-weight vs `native-v4` — A `53.1% [50.0, 57.8]`, B `54.7% [46.9, 60.9]`, C `46.9% [40.6, 53.1]`; paired gain vs checkpoint — A `−12.5 pts [−21.9, −3.1]`, B `−3.1 pts [−18.8, +9.4]`, C `−3.1 pts [−21.9, +15.6]`. On wide screen replays, B and C disagreed on 366 of 827 B precombat positions (e.g., FDN 6730200 / leg 0 / action 152: B cast Mild-Mannered Librarian, C chose Felidar Savior) and 454 of 1,197 C first-main positions (e.g., FDN 6730200 / leg 1 / action 181: C opened 2 + 2 with Courageous Goblin, B passed). C's lethal exception fired once; a better visible next-turn curve existed on 264 of 1,023 priced positions.

### Full confirmation cell ledger

Confirmation seeds were `6730108`–`6730131` (TLA, 48 distinct pools) and `6730208`–`6730231` (FDN, 48 distinct pools), disjoint from the screen. All 1,824 games verified identical terminal state digests on seed-and-actions replay; zero shadow errors occurred.

| Population & opponent | Arm | W / L / D / invalid | Score %, 95% deal interval | Mean / p99 selector (µs) | Games/s (games/hr) |
| --- | --- | ---: | ---: | ---: | ---: |
| TLA vs `native-v4` | Local (A) wide | 46 / 50 / 0 / 0 | 47.92 [44.79, 50.00] | 11.2 / 81.7 | 79.43 (285,900) |
| TLA vs `native-v4` | Local (A) fast | 45 / 51 / 0 / 0 | 46.88 [43.75, 50.00] | 9.5 / 65.1 | 79.09 (284,700) |
| TLA vs `native-v4` | Attack (B) wide | 51 / 45 / 0 / 0 | 53.12 [45.83, 60.42] | 725.4 / 6,859.6 | 11.93 (42,900) |
| TLA vs `native-v4` | Attack (B) fast | 51 / 45 / 0 / 0 | 53.12 [46.88, 59.38] | 692.4 / 5,556.1 | 12.70 (45,700) |
| TLA vs `native-v4` | Mana (C) wide | 45 / 51 / 0 / 0 | 46.88 [40.62, 53.12] | 233.6 / 3,288.6 | 28.02 (100,900) |
| TLA vs `native-v4` | Mana (C) fast | 45 / 51 / 0 / 0 | 46.88 [40.62, 53.12] | 219.0 / 3,159.8 | 29.46 (106,100) |
| FDN vs `native-v4` | Local (A) wide | 51 / 45 / 0 / 0 | 53.12 [48.96, 57.29] | 10.5 / 80.1 | 116.94 (421,000) |
| FDN vs `native-v4` | Local (A) fast | 51 / 45 / 0 / 0 | 53.12 [48.96, 57.29] | 9.5 / 72.4 | 113.74 (409,500) |
| FDN vs `native-v4` | Attack (B) wide | 59 / 37 / 0 / 0 | 61.46 [54.17, 69.79] | 799.9 / 5,750.2 | 14.06 (50,600) |
| FDN vs `native-v4` | Attack (B) fast | 58 / 38 / 0 / 0 | 60.42 [53.12, 67.71] | 801.2 / 5,724.9 | 13.83 (49,800) |
| FDN vs `native-v4` | Mana (C) wide | 47 / 49 / 0 / 0 | 48.96 [42.71, 55.21] | 276.3 / 3,423.0 | 34.28 (123,400) |
| FDN vs `native-v4` | Mana (C) fast | 47 / 49 / 0 / 0 | 48.96 [42.71, 55.21] | 252.9 / 3,351.2 | 36.45 (131,200) |
| TLA vs checkpoint | `native-v4` | 47 / 49 / 0 / 0 | 48.96 [40.62, 56.25] | 14.4 / 46.5 | 0.81 (2,920) |
| TLA vs checkpoint | Local (A) wide | 47 / 49 / 0 / 0 | 48.96 [41.67, 56.25] | 29.4 / 107.5 | 0.82 (2,960) |
| TLA vs checkpoint | Local (A) fast | 46 / 50 / 0 / 0 | 47.92 [40.62, 55.21] | 21.7 / 80.9 | 0.83 (3,000) |
| TLA vs checkpoint | Attack (B) wide | 49 / 47 / 0 / 0 | 51.04 [41.67, 60.42] | 952.9 / 9,977.0 | 0.86 (3,090) |
| TLA vs checkpoint | Attack (B) fast | 49 / 47 / 0 / 0 | 51.04 [41.67, 60.42] | 949.9 / 9,726.3 | 0.83 (2,980) |
| TLA vs checkpoint | Mana (C) wide | 44 / 52 / 0 / 0 | 45.83 [38.54, 53.12] | 495.2 / 7,076.5 | 0.87 (3,140) |
| TLA vs checkpoint | Mana (C) fast | 44 / 52 / 0 / 0 | 45.83 [38.54, 53.12] | 434.1 / 6,342.7 | 0.91 (3,290) |

### Constructed reversal checks verified before scoring

| Constructed position | Wide-arm behavior |
| --- | --- |
| Initial seven (seed 23), 18 Mountains and 22 Glory Seekers in deck | A mulligans; replacing Mountains with Plains switches to keep. |
| Plains or Azorius Guildgate, with Glory Seeker or Savannah Lions | A plays Guildgate with Seeker and Plains with Lions. |
| Turtle-Seals or Highborn Vampire facing two Fire Nation Soldiers | A casts Turtle-Seals; replacing attackers with Wind Drakes returns to `v4`'s Vampire. |
| Hill Giant + spare Giant + Rogue's Passage vs Highborn Vampire at 4 life | At 3 opposing life, B activates Passage and wins; at 4 life, B casts the spare Giant and survives (forced Passage loses on the return). C's spend-only rule casts Giant at both; its lethal exception chooses Passage at 3. |
| Hill Giant, Gray Ogre, and a Clue | C plays Ogre + Clue on 5 Mountains, Giant on 4. |
| Four Mountains, Hill Giant, Capital Guard, Swab Goblin | C chooses the four-drop over two two-drops. |
| Three Plains, two Forests; Savannah Lions, Glory Seeker, Runeclaw Bear | C finds three casts spending 2 + 1 + 2. |
| Runeclaw Bear and Ordeal of Nylea on an empty board | With four Forests C casts Bear unlocking the Aura; with two it projects only Bear. |
| Ready Shivan Dragon, three untapped Mountains, empty hand | C finds three successive one-mana activations. |
| Six Swamps, two Hero's Downfall vs one or two opposing creatures | C prices one spell against one Gray Ogre and both spells when a second creature is present. |

### Pins, data archives, and reproduction

- **Checkpoint:** `l4_depth_stabilizers/w512l12-qk@40902`, ordinal 3, `out/policies/00000400-raw.safetensors` (`228,506,002` bytes, SHA-256 `8255181888e8613200d9dc9beb24c46c92d229060073056038eeee3dfe221ccf`), sampled float32 on MLX.
- **Deck pairing seeds:** `67301` (TLA held-out trophy corpus) and `67302` (FDN held-out trophy corpus), shuffled without replacement from pool-ID-sorted rosters and paired adjacently. All games run with `skip_trivial=False` so simulated phase boundaries remain observable; forced sole offers execute directly without consuming checkpoint RNG or entering selector latency.
- **Evidence archives** (published via `manabot.data`, recorded in `experiments/data.manifest.json`):
  - `experiments/data/mtg673/initial-screen.tar.gz` (`382,592` bytes, SHA-256 `1dca0a28a7a6770b98f93ddcea7478c5552bbbc0f4f6f1bd18a1f9a969aa30e9`)
  - `experiments/data/mtg673/screen.tar.gz` (`433,953` bytes, SHA-256 `0f152c45ffae1ec399674b3708e2847eb8c289d3e4cca4d2802915bd6e17d9a5`)
  - `experiments/data/mtg673/confirmation.tar.gz` (`2,443,700` bytes, SHA-256 `c8a37233a47b11b8111cf34c5c7b0910214804633a8676139db0efd4677ef1b5`, includes rendered Etude HTML report and `confirmation-results.txt`)
- **Fetch evidence:** `uv run python -m manabot.data fetch experiments/data/mtg673` (unpack each archive into its own directory; each block contains `outcomes.parquet`, `decisions.parquet`, and `blobs.zip` keyed by the `blob` column).
- **Re-run locally from the frozen checkout (`d79efeccb`):**

```sh
doppler run -p manabot -c prd -- .venv/bin/python -m manabot.data fetch experiments/data/mtg409/pools-v2/corpus.json
doppler run -p manabot -c prd -- .venv/bin/python -m manabot.data fetch experiments/data/mtg540/pools-v1/corpus.json
doppler run -p manabot -c prd -- .venv/bin/etude fetch 'l4_depth_stabilizers/w512l12-qk@40902' policies/00000400-raw.safetensors .runs/mtg673/checkpoint
mkdir -p .runs/mtg673/scored
ETUDE_TRACK_DIR="$PWD/.runs/mtg673/scored" .venv/bin/etude eval experiments/limited_heuristic_batches.py --source .runs/mtg673/scored
```

Set `MANABOT_HEURISTIC_STAGE=confirmation` for the 24-deal confirmation stage, and run `etude report` with the same stage and `ETUDE_TRACK_DIR`.
