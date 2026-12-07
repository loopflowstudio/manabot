# Imperfect-Information Search Digest

Once Manabot's policy network played strong TLA Limited Magic on its own, the natural next lever was **test-time search**: sampling plausible hidden opponent hands and library orders, rolling out candidate actions, and picking a better move than raw policy sampling. Across six systematic studies in December 2026, we tested mirror regularization, tree depth vs. flat rollouts, Jace S2 selective search, action filtering, world-sampling variance reduction, and belief pooling.

## What this batch settled

| Lever | Verdict | Key evidence (open-decklist TLA) |
| --- | --- | --- |
| **Loose flat mirror regularization (`beta=0.02`, `alpha=0.02`, `prior_floor=0.01`)** | **Kept (Academy default)** | Beat `beta=1.0` in all four 32-deal confirmation duels at `0.97–1.01×` latency: w384 flat16 **61.7%**, w384 flat32 **57.8%**, w64 flat16 **63.3%**, w64 flat32 **70.3%**. Against `native-v4` on w384 BF16, `flat32-b0.02` hit **68.8%** (+12.5 pp over raw `56.2%`, +10.6 pp over incumbent `flat16-b1.0` `58.1%`); `flat224-b0.02` reached **73.7%** (`search_beta_and_heuristic`). |
| **Full interior mirror tree (w64)** | **Deferred** | Beat flat finalists **58.3%** [52.1, 64.6] on 12 w64 deals (`search_filtering`), but at w384 with a 0.98 confidence skip (`tree4c1536-b0.02`), lost **41.7%** (20–28) to `flat32-b0.02` while running `1.19×` slower mean / `1.32×` p95 (`search_beta_and_heuristic`). |
| **Jace S2 selective search + VectorEnv + 2-stage probe** | **Rejected** | At matched time on w384, 1-world S2 lost **17–51** (28 missing) to 32-world loose flat; 16-world S2 trailed 16-world loose flat **17–23** at `3.93×` time. The 4-world probe expanded to all 16 worlds on 94–100% of roots, halving batch width (`jace_vs_manabot_search`). |
| **Tree pruning, belief pooling, hybrid tail, adaptive worlds** | **Rejected / Inconclusive** | Top-2 interior pruning lost **45.8%** (`search_filtering`); belief pooling scored **49.2%** with 62/64 legs identical; adaptive worlds scored **50.8%** with 52/64 legs identical; 8-Command hybrid rollout tail was **48.4%** vs flat at `1.52×` p95 latency (`search_tree_architecture`). |
| **World-sampling tricks (hypergeometric strata, independent orders, pass weights)** | **Rejected / Inconclusive** | Hypergeometric hand strata *increased* Q-gap variance `5.91×` on 0–3 unknown cards and scored an insignificant `+1.6 pp` [−7.0, +10.2]; independent orders raised variance `1.27×`; pass-likelihood weighting triggered on only 8.4% of moves (`search_world_sampling`). |

## Beyond the numbers: how search actually changes Magic play

- **Why loosening `beta` was night-and-day:** At `beta=1.0`, the mirror regularizer pulled search back toward the raw policy prior so tightly that search barely overturned high-confidence blunders—even when 32 rollouts unanimously showed a much better combat line or removal timing. Dropping `beta` to `0.02` (with a `0.01` prior floor to keep garbage moves out) let search actually trust the rollout win-rate differences.
- **Why flat rollouts keep beating trees right now:** In Magic Limited, a large fraction of tactical errors come from multi-turn resource sequencing and hidden-hand uncertainty, not one-ply tactics. Spending compute on **32–224 diverse rollout worlds** beats spending the same compute on a 4-world tree whose leaf critic still has noisy value estimates on contested boards—and flat rollouts batch cleanly across GPUs, whereas tree expansion fragments batch sizes and spikes p95 latency.
- **Why clever variance-reduction tricks fizzled:** On real Magic roots, sharing one shuffled world across candidate actions (common random numbers) already removes most sampling noise. Adding strata or independent library shuffles broke CRN symmetry or collapsed effective sample size (`ESS 1.4–2.6`), making Q-gap estimates noisier instead of cleaner.

## Recommendations going forward

1. **Keep loose-beta flat mirror search (`beta=0.02`, `alpha=0.02`, `prior_floor=0.01`)** as the standing search method for Academy (`Quick` and `Thorough`) and evaluation.
2. **Stop iterating on tree pruning, Jace S2, and hand-crafted world strata** under the current open-decklist, current-critic regime.
3. **Invest upstream instead:** Search trees will only pay off once (a) the value head is dramatically better calibrated on undecided mid-game states (see `state_reinjection` and `credit_assignment_forks`) and (b) closed-decklist opponent belief models (`digest_belief_modeling`) replace open-decklist determinizations.
