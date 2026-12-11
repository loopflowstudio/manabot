# Manabot research

Manabot trains agents to play Magic: The Gathering in managym. The
long-term aim is to exceed elite human play in a declared format, with the
same information boundary and a fixed decision budget. Today we are learning
how to make self-play produce stronger policies per training hour and dollar,
and how to retain those gains across card sets.

Experiments produce knowledge for future trials and move the standing recipe
forward. Record each result in its report and update the tested lever in the
[experiment ledger](../experiments/ledger.tsv). Completing an experiment with
a verified win includes integrating that win into the applicable default.
[Experiment practice](../docs/experiments.md)

## What we are doing now

The standing program trains from both seats of self-play on The Last Airbender
(TLA) Premier Draft trophy decks, with separate training and holdout pools.
Foundations (FDN) gives us another set for testing kickstarting and joint
training. The recipe and its promotion history carry the settings, frozen
controls and evidence for each version.
[Standing TLA recipe](../docs/experiments.md#the-standing-tla-recipe) ·
[Recipe promotion history](recipes/tla_trophy.md) ·
[How a manabot learns](../docs/learning.md)

For new `tla-v4` training runs, default to **RunPod RTX PRO 6000 Blackwell (G4)**
(packed at 6–8 slots for `W256L12_P6`/v11 or up to 6 at 16 GiB VRAM for
`W384L12_P6`; historical `tla-v3` packing bench: `114.5k–118.8k games/hr`,
`42.5k–44.2k games/$` at `$2.69/hr`, 2.20× faster than L40S; supersedes RunPod
A100-80GB PCIe) with **RunPod L40S** as the cheapest-per-game fallback
(`47.0k–49.5k games/$` at `$1.09/hr`, 2.26× faster and 1.43× cheaper per game
than RunPod L4). Avoid renting L4 unless reproducing an earlier two-slot Colab
L4 control. Historical receipts on two-slot Colab L4 ran ~$12.89 for the
two-run TLA cohort and $14.86 for `fdn-joint-training`; quote new runs with
their own packing, time and spending cap.
[GPU packing benchmark](../experiments/reports/gpu_packing_bench.md) ·
[TLA Colab cohort](../experiments/reports/tla_trophies_colab.md) ·
[FDN comparison](../experiments/reports/fdn_vs_fdn_tla.md) ·
[Quoting a trial](../docs/experiments.md#running-a-trial)

## What we know

The IDs below identify rows in the [experiment ledger](../experiments/ledger.tsv).
Each result applies to the workload and controls in its report.

- **Learner efficiency depends on the regime.** Aligned attention enabled
  reduced-precision training on the Colab L4 after unaligned heads failed
  during backward. The aligned two-seed screen favored a second epoch for
  that model. The later kickstarted G4 screen favored a single epoch for
  the larger model, with less pre-fade compute
  (`tla-aligned-bf16`, `bf16-8x20`, `tla-epochs-bf16-w160`,
  `tla-epochs-kickstarted-w384`). [Aligned training screen](../experiments/reports/tla_aligned_bf16.md)
- **Hardware gains have to survive the whole update.** Small-batch CUDA
  Graphs sped up isolated forwards below the screen's target, and the
  persistent Rust pool and double-buffered collection were removed after
  profiling. Native input preparation and grouped readback shipped. Exact
  quota improved collection throughput and remains opt-in pending a
  learning comparison (`collection-tail-graphs`, `collection-persistent-rayon`,
  `collection-double-buffer`, `collection-rust-prep`,
  `collection-deferred-readback`, `exact-quota`).
  [CUDA Graphs screen](../experiments/reports/collection_tail_graphs.md) ·
  [Collection experiments](../experiments/reports/collection_overlap.md)
- **Evaluation can use faster kernels while preserving replay checks.**
  Vectorized deal batches shipped with native heuristic play and background
  replay verification. Precision performance differed by backend and model
  shape, so comparisons pin inference precision along with the opponent
  version (`eval-vector-native`, `eval-bf16`, `native-heuristic-v4`).
  [Evaluation throughput](../experiments/reports/eval_throughput.md) ·
  [Evaluation precision defaults](../docs/evaluation.md#in-process-batched-evaluation)

### Earlier: the search era

Flat rollouts outplayed early policies, but shallow search missed reactive
control tactics. A learned leaf value lost to cheaper random rollouts on the
tested search workload. These results belong to earlier worlds
(`exp-02-flat-mc`, `exp-09-control-competency`, `exp-10-value-search`).
Hidden-pool ordering also changed search evidence between viewer-equivalent
states. Viewer equivalence, information leakage and exact replay are now
integrity checks.

## Open questions

- **Does the standing recipe improve at equal active time?** Scaling and
  stabilization screens motivated the promotion. A direct comparison
  against the prior recipe and full-run numerical and combat guard readings
  are still open (`tla-l4-width`, `tla-qk-z-loss`).
  [Promotion history and guard status](recipes/tla_trophy.md)
- **Can one policy retain strength across sets?** An exploratory single-seed
  screen favored joint training on TLA and FDN-only training on Foundations.
  The arms saw different amounts of FDN play. Set-balanced sampling and
  independent training seeds can test retention at matched exposure
  (`fdn-joint-training`). [FDN comparison](../experiments/reports/fdn_vs_fdn_tla.md)
- **Which throughput wins translate into learning?** Compare exact-quota
  and complete-game collection at matched compute, and measure the compiled
  forward path with the standing minibatch settings
  (`exact-quota`, `torch-compile-forward`).
- **Does better belief improve actual decisions?** Held-out likelihood and
  replayable search pilots give us instruments for a matched-compute test of
  learned hidden-hand samples against feasible uniform samples. Longer term,
  test transfer to held-out cards and compositions before adding deckbuilding
  and drafting (`live-deck-belief`, `conditional-hand-belief`, `mirror-search`).

### Durable progress

Keep immutable checkpoints and play a time-ordered cohort against one another
and against fixed anchors. The payoff matrix distinguishes stagnation against
one opponent, cycles across training, and weaknesses a dedicated exploiter
can target. Fixed tactical positions and decision distributions help explain
a change in score. Expand the opponent population when those comparisons show
where additional opponents would be informative.

## How we measure

A recipe trial compares the candidate with frozen controls at both equal
updates and equal active training time. Give each arm the same held-out
deals, with both deck assignments and both seats. Report uncertainty over
paired deal blocks and show each independent training seed. The deals
estimate uncertainty about a checkpoint matchup. Independent training runs
estimate how reliably the method produces a stronger checkpoint.

Report playing strength alongside behavioral probes, cost and integrity.
Loss, KL and entropy diagnose the training update. Combat probes and action
distributions show what changed in play. Include launcher cost, active time,
decision latency and memory for the workloads being compared. Pin the
engine, content, checkpoint and inference settings, require exact replay,
and preserve each player's information boundary during simulation.
[Scoring a recipe trial](../docs/experiments.md#the-standing-tla-recipe) ·
[Comparing measurements](../docs/evaluation.md#comparing-measurements-across-revisions)

### Skill rating contract

A rating belongs to a fixed world, matchup suite, information boundary,
compute class and arena version. The arena fits a seat-aware Bradley-Terry
model and expresses its log odds on the Elo scale. A frozen anchor fixes the
origin so rating differences can be compared within the same arena. Keep the
payoff matrix and model residuals visible because Magic matchups can be
nontransitive. Separate compute classes for policy-only and search-augmented
agents keep rating comparisons within a comparable decision budget.
Adaptive training opponents can change while the arena's evaluation
cohort stays fixed.
[Evaluation and replay](../docs/evaluation.md) ·
[Head-to-head tournaments](../experiments/reports/head-to-head.md)
