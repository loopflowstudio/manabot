# Can a learned critic readout beat masked mean on TLA and FDN?

**Finding design, awaiting credit selection.** Does learned pooling improve outcome prediction enough to earn its training cost in held-out play? Train `masked_mean` (the standing control), `attention_readout` and `value_token` from scratch on the same two independent seeds (56701 and 56702), then compare each candidate with its same-seed control. Score the same 32 held-out deals per set against native-v4 and head-to-head, at 800 updates and at matched active training time. Score all three critics on common teacher-played positions and outcomes. A readout can change which positions its actor visits, and the value token also changes the actor's inputs. Common positions isolate differences in the predictions on those positions. Direct games measure the effect on the whole policy. The experiment cap is **USD 25** including retries and evaluation.

**Prediction.** I expect attention pooling to lower T4–7 Brier by about 0.005 relative to masked mean and to score about 51% head-to-head at equal active time. I expect the token to finish within two percentage points of 50%. Flat or worse midgame Brier together with a head-to-head score at or below half would refute the predicted benefit of attention pooling. These are estimates to check against both seeds.

**Current status: unrun (USD 0.00 spent).** Zero training runs and zero evaluation games have been launched because the two upstream credit-assignment selections—MTG-566 (critic `value_lambda` and `filter_scope`) and MTG-572 (actor `policy_lambda` and trace clock)—remain unfinalized. The standing `masked_mean` readout stays the default, and the experiment ledger is unchanged.

## Question

Does replacing `masked_mean` with a learned critic readout (`attention_readout` or `value_token`) on stabilized 50/50 TLA+FDN self-play:

1. Improve held-out value calibration, Murphy resolution, delayed-card accuracy and midgame 32-rollout error on common teacher-played positions?
2. Translate any value improvement into higher held-out playing strength on TLA and FDN at matched active training time and at equal updates (`u800`)?

### What sets the control

The width-64 Elemental screen left readout choice open. At depth four the token gained 0.7 points against the heuristic (95% interval −5.5 to +6.5), while masked mean scored 52.5% in their direct games. That screen omitted outcome calibration, and the attention readout ran only at depth two. A frozen TLA critic later showed how hand-rich positions can have almost zero average bias yet substantial error at individual roots. This trial therefore reads signed bias beside resolution and rollout error. [Elemental readout report](value-readout-252-results.md) · [TLA value calibration](https://github.com/loopflowstudio/manabot/blob/1a9d996c4eec333ce17bed6cb7974303554e804c/experiments/reports/value_calibration.md)

## Method

### Arms and shared recipe

All six runs share stabilized `tla-v3` at `cae2b0cf2` ([standing recipe](../../manabot/recipes/tla_trophy.py), [experiment declaration](../trophy_value_readout.py)):

| Arm | Value readout | What changes from control | Paired seeds |
| --- | --- | --- | --- |
| Masked mean (incumbent control) | `masked_mean` | Equal-weight average over valid object tokens | 56701, 56702 |
| Attention readout | `attention_readout` | Learned cross-attention query over final valid objects, isolated from actor trunk | 56701, 56702 |
| Value token | `value_token` | Learned trailing token attending across all eight transformer layers | 56701, 56702 |

Each seat independently draws TLA or FDN with probability ½, then draws uniformly from that set's playable training pools. All six runs use closed decklists, `max_facts=2048`, `w384l8` with six heads, QK-RMSNorm, `logit_z_loss=1e-4`, one epoch, 256-row packed minibatches and the standing 4,000-update LR schedule. The `MEDIUM` screen trains to `u800` and saves raw weights every 100 updates. Each student starts fresh and distills the policy of the same frozen TLA `w160l8` teacher (`w160l8@40902`, `u2000`, digest prefix `26ff27b7`), with policy weight starting at `0.2`, fading linearly to `0.0` over `400` updates, and value weight fixed at `0.0`.

Before launch, the experiment commits the finalized critic and actor credit fields from MTG-566 and MTG-572 in `SELECTED_CREDIT` and cites both selections in this report. Quote all six runs against the USD 25 aggregate limit before renting; the declaration caps each seed/arm at USD 4 as a pre-quote assumption. Prefer `colab-g4-s8`, then `colab-l4-4x-s2` with at most two concurrent runs per L4 (open slots on an already-rented `rp-pro6000-s8` are also eligible), matching accelerator class and sharing level across arms within each seed. Set the limit with `uv run etude limit set trophy_value_readout --max-usd 25`, run evaluations with `--stage evaluate --pool mini-r2` on `zsh`, and publish after all scheduled evaluations finish.

### Measurement plan

- **Held-out play.** TLA and FDN each get a separate reading using deal indices 192–223 from the joint trophy schedule (disjoint from the 32 credit-screen deals and the 160 joint-champion deals). Each deal crosses two decks and both seats in four replay-checked games, with a draw worth ½. All four legs are required for a paired deal score; missing or failed games remain in the denominator as missing. Equal updates compares raw `u800` checkpoints. Equal active time takes the earlier `u800` active-time endpoint and picks the nearest positive-time save from each run (earlier on a tie) within the standing 15% tolerance, reporting both updates, active seconds, time mismatch and learner decisions. When both clocks select the same policies, the same games supply both scores.
- **Outcome calibration.** At `u800`, the frozen teacher plays both seats in one independently seeded game per deal, alternating deck order by deal index. Every critic scores the acting player's closed observation at each nontrivial decision while the teacher alone chooses actions. Rows pair by set, deal and decision, verifying identical trajectories and terminal outcomes across arms.
- **Phases and hand states.** Map signed value to expected score via `clip((V+1)/2, 0, 1)`. Report decision and deal counts, Brier, natural-log loss (probabilities clipped to `[10⁻⁷, 1−10⁻⁷]`), tied-rank ROC-AUC on decisive outcomes, and 20-bin ECE and Murphy resolution overall and at `T0`, `T1–3`, `T4–7` and `T8+` (`T0` is the opening hand; later turns count pairs of player turns). At `T2–8`, score two subsets with signed outcome minus prediction and the same calibration metrics: *behind board, ahead in hand* (at least two fewer creatures in play and two more cards in hand) and *behind board, delayed card* (behind by at least two creatures while holding a nonland with mana value at least four and greater than the viewer's land count). Single-class AUC and empty subsets are reported as missing.
- **Midgame rollout error.** Take the first chooser decision at turn `4 + (deal index mod 4)` in each calibration game and count games ending before that turn. From each reached snapshot, keep both hands fixed, reshuffle both libraries and sample 32 independent teacher continuations. The `masked_mean@56701` run supplies these labels once per deal for all six critics. Join on deal and root digest, report the paired count, retain the first and last 16 outcome means (`A` and `B`), and report MAE to the 32-rollout mean plus unbiased split squared error `mean((p−A)(p−B))`.
- **Uncertainty.** Report each seed's candidate-minus-control differences per set alongside joint bootstrap intervals resampling paired training seeds and whole deal indices within set, carrying all decisions and rollouts of each sampled deal together. `value_results` in `experiments/trophy_value_readout.py` reads the pooled per-seed calibration and rollout metrics from the Etude store.

### Separating skill, deck strength, rules, exposure and compute

- **Deck strength and seat order:** Each held-out deal plays all four deck × seat crossings, cancelling deck strength and play/draw advantage within every deal; TLA and FDN holdouts are scored and reported separately.
- **Rules and exposure:** All six runs use one committed source tree, one `managym` build and identical 50/50 per-seat TLA/FDN deck sampling. Completed learner decisions and active training seconds are logged beside strength so any on-policy exposure shift stays visible.
- **Policy-only vs search-assisted compute:** Every held-out play matchup evaluates raw checkpoints with policy-only sampling and zero search. The 32-rollout teacher continuations serve only as a fixed label for midgame value error, not as a search-assisted player.

## Results

No training runs or evaluation games have been executed yet, so there are no strength, calibration, rollout-error or throughput measurements to report (`0 / 6` training runs launched, `0 / 32` held-out deals scored per set, **USD 0.00** spent of the USD 25.00 cap, **0 GPU-hours**). Every scheduled deal and probe root remains missing in the denominator pending upstream credit selection.

| Measurement family | Planned | Completed | Missing | Cost incurred |
| --- | --- | ---: | ---: | ---: |
| Training runs (u800, 3 arms × 2 seeds) | 6 runs (4,800 updates total) | 0 | 6 | USD 0.00 (0 GPU-h) |
| TLA held-out play, equal updates (deals 192–223) | 320 paired deals (5 matchups × 2 seeds × 32 deals) | 0 | 320 | USD 0.00 |
| TLA held-out play, equal active time (deals 192–223) | Up to 384 paired deals (shared when clocks match u800) | 0 | Up to 384 | USD 0.00 |
| FDN held-out play, equal updates (deals 192–223) | 320 paired deals (5 matchups × 2 seeds × 32 deals) | 0 | 320 | USD 0.00 |
| FDN held-out play, equal active time (deals 192–223) | Up to 384 paired deals (shared when clocks match u800) | 0 | Up to 384 | USD 0.00 |
| TLA & FDN outcome calibration (teacher trajectory) | 192 games per set (3 arms × 2 seeds × 32 deals) | 0 | 192 per set | USD 0.00 |
| TLA & FDN midgame 32-rollout error (turns 4–7) | Up to 32 shared roots per set (192 critic-root pairs) | 0 | 32 roots per set | USD 0.00 |

## What they support

- **Supported:** The experiment declaration, paired-deal schedule and teacher-trajectory calibration/rollout probe in [`experiments/trophy_value_readout.py`](../trophy_value_readout.py) validate offline with zero spend while upstream credit decisions settle.
- **Not supported:** Any claim that `attention_readout` or `value_token` improves or harms value calibration, delayed-card accuracy, midgame rollout error, training throughput or held-out playing strength on TLA or FDN compared with `masked_mean`.
- **Defaults and ledger:** No default recipe setting changes. [`experiments/ledger.tsv`](../ledger.tsv) is intentionally unchanged because an unrun protocol adds no new evidence ([experiment ledger guide](../../docs/experiments.md#experiment-ledger)); `critic-token-readout` retains its prior `inconclusive` Elemental standing.

## Recommendation

**Keep `masked_mean` as the standing default and hold launch until MTG-566 and MTG-572 finalize their credit settings.**

Once both upstream credit selections are settled (or if `experiment-review` explicitly chooses a provisional credit configuration to unblock the screen):

1. Sync any newly promoted credit fields (such as own-turn trace clocks, if MTG-572 promotes them) onto this branch, commit `SELECTED_CREDIT` in [`experiments/trophy_value_readout.py`](../trophy_value_readout.py), and cite both upstream selections in this report.
2. Verify `uv run etude check experiments/trophy_value_readout.py` declares all six `u800` runs, set `uv run etude limit set trophy_value_readout --max-usd 25`, and run `--quote` on matched hardware to confirm all six runs fit within the USD 25 cap.
3. Launch training, evaluate all strength and calibration benchmarks on `mini-r2` (`--stage evaluate --pool mini-r2`), and update this report and [`experiments/ledger.tsv`](../ledger.tsv) with the scored evidence.

**What would change this recommendation:**

- *Before launch:* Finalized credit selections from MTG-566 and MTG-572 landing, or an explicit reviewer decision in `experiment-review` to freeze a provisional credit setting and quote immediately.
- *After scoring:* Favor a candidate readout if its calibration and resolution gains recur across both seeds and its direct play at matched active time justifies the extra compute, with the heuristic and both set holdouts providing cross-checks. Keep `masked_mean` if the benefit disappears at matched time, reverses by seed or costs playing strength. A calibration-only gain without direct-play gain would motivate a separate value-guided search measurement rather than a policy-only default change.

## Caveats

- **Actor-trajectory shift and shared-trunk coupling (strongest confound).** A value readout can change which positions its actor visits during self-play, and `value_token` also changes actor inputs across every transformer layer. Scoring all three critics on common teacher-played positions isolates prediction differences on those states, while direct head-to-head games measure the net effect on whole-policy strength.
- **Teacher-trajectory calibration bias.** Each critic learns returns under its own actor, so an arm whose actor plays closer to the frozen `w160l8` teacher can earn a better calibration score on teacher-played games without being better calibrated on its own self-play distribution. Calibration must be read alongside direct play.
- **Limited seed replication.** Two training seeds (`56701` and `56702`) provide only two observations of training-seed variance; seed disagreement and subgroup counts must be shown alongside deal-resampled intervals.
- **Information mismatch in midgame rollout labels.** The 32-rollout reference conditions on both players' hands while each critic sees only the acting player's closed observation, and all 32 continuations share one root.
- **Delayed-card proxy ambiguity.** Being behind by two creatures while holding an uncastable nonland of mana value at least four captures delayed-payoff cards in hand, but also captures mana-screw states.
- **Unquoted per-run cap and upstream schema dependency.** The USD 4 per-run limit (`PRESET.max_usd`) is a design assumption pending a live quote against the USD 25 total cap. In addition, [`DampedPolicyLearning`](../../manabot/training/learning.py) at `cae2b0cf2` does not yet define own-turn trace clock fields (`policy_lambda_clock` / `value_lambda_clock`); if MTG-572 promotes own-turn decay, this branch must sync those fields before setting `SELECTED_CREDIT`.

## Appendix: Run ledger, launch checks and receipts

### Dated changes and checks

- **Credit settings pending, 2026-12-04.** MTG-566's interim TLA comparison favors the scalar critic at `value_lambda=0.80` and `filter_scope="actor"` (all critic rows). It scored 60.9% against the filtered control on one seed at `u100`. MTG-572's report retains its incumbent provisionally and reserves the actor decision for fresh-seed confirmation. Before launch, commit the selected critic and actor settings, including their clocks and filtering, in the module and cite each selection here. Its current declaration schedules zero training runs. [MTG-566 interim report](https://github.com/loopflowstudio/manabot/blob/5bde3ee6d7500a6f292da8d2feb5645e0b0b7651/experiments/reports/g4_value_lambda.md) · [MTG-572 report](https://github.com/loopflowstudio/manabot/blob/061d013d973486ec4c2289351eaf60cbb35d8dc4/experiments/reports/tla_turn_lambda.md)
- **Launch check, 2026-12-04.** Etude lists six completed MTG-572 screening arms at `u100` on seed `40902` and four completed evaluation jobs. It lists no fresh-seed confirmation runs. The actor settings therefore remain provisional, and MTG-566's published critic result is still interim. At `899dc29b5`, `etude check` declared zero readout jobs and the launcher listed no existing `trophy_value_readout` runs to resume. No rental or spend occurred for this screen. Both credit selections are needed before the six-run quote.
- **Report check, 2026-12-04.** Re-verified at `83edf21da` that the Etude launcher holds zero `trophy_value_readout` runs and zero spending limit, `uv run etude check experiments/trophy_value_readout.py` reports `nothing to launch`, and no artifacts exist under `experiments/data/` for this experiment. Organized the report into the standard reporting layout with zero scored runs and left `experiments/ledger.tsv` and `experiments/data.manifest.json` unchanged.

### Run ledger

| Step | Commit | Etude run ID | State | Cost |
| --- | --- | --- | --- | ---: |
| Base recipe checkout | `cae2b0cf2` | — | `tla-v3` baseline | USD 0.00 |
| Experiment design | `899dc29b5` | none | `SELECTED_CREDIT = None` (`0` jobs) | USD 0.00 |
| Launch check | `83edf21da` | none | Unlaunched, awaiting MTG-566 & MTG-572 | USD 0.00 |

### Upstream and offline verification receipts (2026-12-04)

- **Etude launcher (`trophy_value_readout`):** `0` training runs, `0` evaluation runs, no spending limit registered, USD 0.00 committed.
- **Upstream Etude state observed:**
  - MTG-566 (`rp_value_lambda_v3`, `l4_value_lambda`): single-seed (`40902`) RunPod and L4 arms with interim report at `5bde3ee6d`; Task MTG-566 remains unstarted/unlanded.
  - MTG-572 (`tla_turn_lambda`, PR #708 in `experiment-review`): six completed `u100` screening arms on seed `40902` (`control`, `decision-085`, `policy-030`, `policy-050`, `value-050`, `value-070`), four completed evaluation runs on `mini-r2`, and zero fresh-seed confirmation runs.
- **Offline validation:**
  - `uv run etude check experiments/trophy_value_readout.py`: `ok, as a first launch sees it (no stored runs)` / `nothing to launch`.
  - `uv run --extra dev pytest tests/infra/test_context_docs.py tests/infra/test_experiment_data_untracked.py tests/eval/test_experiment_files.py -q`: `59 passed`.
- **Artifact store and ledger:** Zero new result files under `experiments/data/`; `experiments/data.manifest.json` and `experiments/ledger.tsv` unchanged.
