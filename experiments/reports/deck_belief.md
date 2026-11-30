# Closed-decklist opponent deck hypothesizer on TLA

## Outcome

An order-agnostic sequential **`OpponentDeckHypothesizer`** trained strictly from
**2,498 completed closed-decklist `w64` games** (4,996 realized decks recorded
through `managym.recording` `games/*.jsonl`, zero external corpus passed to the
learner) beats both **Same-Stream EM (64)** (fitted to those exact 4,996 live
decks) and **Full-Corpus EM (64)** (fitted to all 7,859 training trophy decks)
on **every single one of the 21 reveal-by-surface cells** across 873 sequestered
held-out TLA pools:

| Surface | Full-Corpus EM (64) *(7,859 decks)* | Same-Stream EM (64) *(4,996 live decks)* | Live `OpponentDeckHypothesizer` *(4,996 live decks)* | Paired delta vs Full EM `[95% CI]` | Delta vs Same-Stream EM |
|---|---:|---:|---:|---:|---:|
| **Uniform reveals** (6,111 rows) | `3.7525` | `3.7687` | **`3.6705`** | **`-0.0820 [-0.0889, -0.0753]`** | **`-0.0982`** |
| **Uniform `K = 12`** (873 rows) | `3.7333` | `3.7501` | **`3.6501`** | **`-0.0832`** | **`-0.1000`** |
| **`w64` closed games** (10,292 states) | `3.8173` | `3.8351` | **`3.7419`** | **`-0.0754 [-0.0822, -0.0687]`** | **`-0.0932`** |
| **`heuristic` closed games** (10,605 states) | `3.8297` | `3.8478` | **`3.7544`** | **`-0.0753 [-0.0819, -0.0685]`** | **`-0.0934`** |

*(All `OpponentDeckHypothesizer` density numbers are provably conservative IWAE
multi-permutation upper bounds on exact multiset `nats/draw`, evaluated on the
exact same ordered-draw scale as EM's `(-log P_multiset + log(R! / ∏ r_c!)) / R`.)*

## Architecture

- **Order-agnostic sequential generation (no parametric assumptions):**
  `OpponentDeckHypothesizer` ([deck_hypothesis.py](../../manabot/backends/torch/deck_hypothesis.py))
  draws one card at a time masked by the format's remaining legal copy
  capacities and Foretold `HiddenSlot` candidates, trained with exact
  **Rao-Blackwellized random-order cross-entropy** (supervising every partial
  multiset state against the exact remaining card frequency $U_c / (R - t)$).
- **Two count channels + copy-count modulation:** distinguishes `revealed_counts`
  $k$ from already-`sampled_counts` $S$ alongside distinct-card (`>= 1`),
  multi-copy (`>= 2`), and per-card copy-count buckets (`0, 1, 2, 3+`), learning
  sharp Limited land totals, mana curves, creature ratios, and rarity copy
  structure directly from data.
- **Implicit empirical rarity + semantic fallback:** online `CardFrequency`
  buffers count realized deck starts during live play and back off smoothly to a
  semantic frequency head over `SemanticCardEncoder`. Definition-keyed per-card
  residuals (`id_in`, `id_out`, `id_bias`, `copy_id`) train with whole-card
  dropout (`0.15`) and rebind strictly by definition key on checkpoint load.
  Stripping 10% of cards of both keyed residuals and empirical counts at `K=12`
  scored `3.6877` in the Stage A ablation — still beating full-corpus EM (`3.7333`).
- **Self-contained viewer-safe gameplay context & decoupled `self_play` loop:**
  `DeckGameplayContext` ([deck_gameplay.py](../../manabot/belief/deck_gameplay.py))
  encodes strictly viewer-visible board scalars, opponent public zone counts,
  and an ordered public commitment GRU trained with `context_dropout = 0.25`.
  Inside `manabot.training.loops.self_play`, setting `SelfPlay.deck_belief`
  (`DeckBeliefTraining`) tails newly completed closed games from `games/*.jsonl`
  via `JournalCursor` and updates the hypothesizer in a decoupled step with its
  own optimizer and forked RNG — keeping RL policy weights bit-identical and
  supporting exact Etude continuation resume.

## Held-out breakdown by reveal count `K`

### Uniform held-out reveals (873 pools, `M = 8` permutations)

| Reveal `K` | Full-Corpus EM (64) | Same-Stream EM (64) | Live `OpponentDeckHypothesizer` | Delta vs Full EM |
|---:|---:|---:|---:|---:|
| `K = 0` | `3.8003` | `3.8147` | **`3.7388`** | `-0.0615` |
| `K = 4` | `3.7533` | `3.7685` | **`3.6844`** | `-0.0689` |
| `K = 8` | `3.7398` | `3.7560` | **`3.6633`** | `-0.0765` |
| `K = 12` | `3.7333` | `3.7501` | **`3.6501`** | `-0.0832` |
| `K = 16` | `3.7294` | `3.7468` | **`3.6361`** | `-0.0933` |
| `K = 20` | `3.7345` | `3.7526` | **`3.6287`** | `-0.1058` |
| `K = 28` | `3.7465` | `3.7641` | **`3.6073`** | `-0.1392` |
| **Pooled** | **`3.7525`** | **`3.7687`** | **`3.6705`** | **`-0.0820`** |

### Held-out `w64` closed games (437 games, 10,292 states, 873 pools)

| Reveal band | States | Full-Corpus EM (64) | Same-Stream EM (64) | Live (context) | Live (counts-only) |
|---|---:|---:|---:|---:|---:|
| `K ∈ [0, 4)` | 2,526 | `3.8122` | `3.8271` | **`3.7505`** | `3.7494` |
| `K ∈ [4, 8)` | 1,727 | `3.8294` | `3.8455` | **`3.7578`** | `3.7573` |
| `K ∈ [8, 12)` | 1,764 | `3.8339` | `3.8528` | **`3.7575`** | `3.7570` |
| `K ∈ [12, 16)` | 1,704 | `3.8053` | `3.8263` | **`3.7259`** | `3.7254` |
| `K ∈ [16, 20)` | 1,307 | `3.8062` | `3.8285` | **`3.7130`** | `3.7128` |
| `K ∈ [20, 28)` | 1,028 | `3.8017` | `3.8216` | **`3.6906`** | `3.6905` |
| `K >= 28` | 236 | `3.8360` | `3.8535` | **`3.6767`** | `3.6778` |
| **Pooled** | **10,292** | **`3.8173`** | **`3.8351`** | **`3.7419`** | **`3.7412`** |

### Held-out `heuristic` closed games (437 games, 10,605 states, 873 pools)

| Reveal band | States | Full-Corpus EM (64) | Same-Stream EM (64) | Live (context) | Live (counts-only) |
|---|---:|---:|---:|---:|---:|
| `K ∈ [0, 4)` | 2,522 | `3.8192` | `3.8343` | **`3.7571`** | `3.7556` |
| `K ∈ [4, 8)` | 1,789 | `3.8373` | `3.8551` | **`3.7672`** | `3.7665` |
| `K ∈ [8, 12)` | 2,084 | `3.8390` | `3.8557` | **`3.7618`** | `3.7612` |
| `K ∈ [12, 16)` | 1,947 | `3.8266` | `3.8487` | **`3.7451`** | `3.7445` |
| `K ∈ [16, 20)` | 1,222 | `3.8416` | `3.8665` | **`3.7534`** | `3.7531` |
| `K ∈ [20, 28)` | 839 | `3.8133` | `3.8314` | **`3.6957`** | `3.6959` |
| `K >= 28` | 202 | `3.8549` | `3.8686` | **`3.6769`** | `3.6772` |
| **Pooled** | **10,605** | **`3.8297`** | **`3.8478`** | **`3.7544`** | **`3.7536`** |

## Sample calibration & world feasibility

Evaluated with 128 ancestral samples per deck on 200 held-out pools (zero
closed-form `log_probability` required):

| Arm | `K` | Basic lands mean ± std *(true `15.31 ± 1.30`)* | Basics 80% cov | Mean MV 80% cov | Overall Brier | Named-20 Brier |
|---|---:|---:|---:|---:|---:|---:|
| Full-Corpus EM (64) | 0 | `15.11 ± 3.17` | `0.995` | `0.965` | `0.05560` | `0.07741` |
| Same-Stream EM (64) | 0 | `15.04 ± 3.17` | `0.995` | `0.975` | `0.05569` | `0.07751` |
| **Live Hypothesizer** | **0** | **`15.19 ± 1.48`** | **`0.960`** | **`0.810`** | **`0.05552`** | **`0.07710`** |
| Full-Corpus EM (64) | 12 | `15.18 ± 3.00` | `0.970` | `0.915` | `0.03452` | `0.04916` |
| Same-Stream EM (64) | 12 | `15.15 ± 3.01` | `0.970` | `0.960` | `0.03441` | `0.04963` |
| **Live Hypothesizer** | **12** | **`15.15 ± 1.48`** | **`0.940`** | **`0.855`** | **`0.03437`** | **`0.04908`** |

- **World materialization (`hypothesize_decklist`):** **100% feasible** —
  `24,272 / 24,272` proposals on `w64` roots (1,517 roots) and `23,328 / 23,328`
  proposals on `heuristic` roots (1,458 roots) materialized with `0 infeasible`
  and `0 exhausted`.
- **Gameplay context ablation (honest reading):** On *deck-level* prediction
  alone, `Hypothesizer (live+context)` (`3.7419` on `w64`, `3.7544` on
  `heuristic`) is statistically indistinguishable from `counts-only` (`3.7412` /
  `3.7536`) and within-K `shuffled-context` (`3.7421` / `3.7545`). Because
  `context_to_trunk` is zero-initialized and trained with context dropout, the
  context encoder causes zero degradation on deck prediction while keeping the
  viewer-safe board + public commitment GRU ready for the next increment:
  conditional **hand** prediction $P(H \mid D, k, h)$, where behavioral tells
  (missed land drops, held-up mana, combat lines) directly separate cards in
  hand from cards still in the library.

## Historical v1 baseline (replaced)

The earlier sorted-order `DeckCompleter` v1 (offline-trained, semantic-only with
no per-card frequency parameters and a single softmax-pooled context vector)
lost all 21 held-out cells to Full-Corpus EM (64): `3.841` vs `3.733` at
`K = 12` (`+0.107`), `3.922` vs `3.817` on `w64` closed games, and `4.749` with
a frozen gameplay card encoder. Replacing the sorted decoder with the
order-agnostic `OpponentDeckHypothesizer` improved `K = 12` held-out loss by
**`0.191` nats/draw** (`3.841 → 3.650`) while training purely from live recorded
closed games.
