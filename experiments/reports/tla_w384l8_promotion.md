# Should stabilized w384l8 become the standing TLA trophy recipe?

## Question

At equal active training hours on a two-slot Colab L4, does one-epoch w384l8 with QK-RMSNorm and logit z-loss beat the frozen two-epoch w160l8 `tla-v2` cohort on held-out trophy deals? Train from scratch on independent seeds 40901 and 40902 for 400 updates, saving raw policies every 50. Play each candidate seed against both control seeds on the same 160 endpoint deals with decks and seats crossed. I expect roughly 55% head-to-head at equal updates. A score at or below 50% at u400 would run counter to that expectation. The larger model can complete fewer updates per L4 hour, so the primary comparison pairs checkpoints by active training time. An equal-time advantage across both seeds with healthy runs would favor promoting w384l8. An advantage confined to equal updates, disagreement between seeds, or a failed guard favors keeping the incumbent. The cap for training and evaluation together is USD 25.

**Current status — unresolved (no training or evaluation data collected):** Neither candidate seed has started training because Colab has refused every two-slot L4 allocation due to active-session limits (`$0.00` spent of the `$25.00` cap, `0` updates completed, `0` evaluation games played). Keep `tla-v2` as the standing recipe until both queued seeds run and are scored.

## Method

This trial is declared in [`experiments/tla_w384l8_promotion.py`](../tla_w384l8_promotion.py) and compares a larger stabilized policy architecture against the frozen two-seed `tla-v2` incumbent cohort on the standing `MEDIUM` TLA trophy benchmark (`400` updates, raw policy checkpoints every `50` updates, independent seeds `40901` and `40902`, two-slot Colab L4 with both slots occupied).

| Setting | Incumbent (`tla-v2` frozen cohort) | Candidate (stabilized `w384l8`) |
| --- | --- | --- |
| Backbone | 8 attention layers, width 160, 5 heads × 32, feedforward 1,280 (`6.56M` params) | 8 attention layers, width 384, 6 heads × 64, feedforward 1,536 (`24.62M` params) |
| Stability changes | None (no QK-RMSNorm, no logit z-loss) | QK-RMSNorm (scale `1.3`), policy logit z-loss (`0.0001`) |
| Training epochs per update | 2 epochs | 1 epoch |
| Precision & batching | bf16, fused Adam, `256` packed active rows per minibatch | bf16, fused Adam, `256` packed active rows per minibatch |
| Training schedule & seeds | From scratch (no teacher), 400 updates, seeds `40901` and `40902` | From scratch (no teacher), 400 updates, seeds `40901` and `40902` |
| Machine class | Two-slot Colab L4 (both seeds packed) | Two-slot Colab L4 (both seeds packed) |

**Separating skill, deck strength, rules, exposure, and search:**

- **Policy-only evaluation (no search):** Every scheduled evaluation plays raw sampled policies in bf16 with zero search. Head-to-head matches compare candidate checkpoints against the two frozen `tla-v2` control runs; context benchmarks score checkpoints against the `native-v4` heuristic and the frozen `u2000` champion anchor.
- **Deck strength and play/draw:** Every held-out deal crosses both decks and both seats (`4` games per deal), cancelling deck strength and play/draw advantage within each deal. Endpoint head-to-head comparisons use `160` held-out deals (`640` games per candidate/control seed pair; `1,280` games per candidate seed across both controls; `2,560` games pooled across all four candidate/control pairs). Paired-deal 95% intervals average the crossed legs and seed pairs within each deal first to describe deal variation, while keeping the two independent training-seed readings visible separately.
- **Primary equal-time endpoint and equal-update readout:** For each candidate seed, the primary endpoint selects its eligible checkpoint nearest the overlap with the controls' mean final active time (`8.85` hours) and pairs it with each control's nearest pin within `15%` of the longer time; a missing eligible pair leaves that comparison unresolved. Update `400` is scored on the same 160-deal basis as a secondary equal-update readout. [Standing evaluation schedule](../../docs/experiments.md#evaluations-against-the-frozen-cohort)
- **Exposure and observation-capacity differences:** Both sides sample each seat independently from the same `7,859` closed-decklist TLA trophy training pools without a teacher. One epoch changes together with architecture and stabilization, so this trial measures their combined effect rather than isolating each change. In addition, the standing `tla-v2` recipe raised the observation fact cap from `512` to `2,048` after the frozen controls trained (a capacity ceiling that affected `19` of `439,498` games in the census and leaves batches with at most `512` facts unchanged); the candidate inherits `2,048`.
- **Health guards:** Promotion requires both completed seed records and their checkpoint identities with zero rejected steps and zero non-finite values throughout training, late combat saturation (`u351–400` means) no higher than the incumbent ceilings (`9.3%` attack, `4.6%` block), peak per-process host RAM `≤ 24 GiB` and allocator-reserved GPU memory `≤ 11 GiB`, and pre-step selected-action log-ratio maximum compared with the `0.2` clip alongside all-action maximum and mean. [Incumbent guard measurements](../../manabot/recipes/tla_trophy.md#guard-status-tla-v2)

## Results

### 1. Does stabilized `w384l8` beat `tla-v2` at equal active training hours or equal updates?

**No result yet — zero updates and zero evaluation games have run.** Both queued candidate seeds (`40901` and `40902`) remain at update `0` waiting for a two-slot Colab L4 machine. All scheduled held-out endpoint games (`1,280 / 1,280` equal-time games per candidate seed and `1,280 / 1,280` equal-update games per candidate seed; `2,560 / 2,560` pooled games per endpoint) are unplayed and stay in the denominator as missing. No equal-time pairing, equal-update score, `native-v4` heuristic curve, or frozen-champion comparison can be computed yet.

### 2. What did training cost in wall-clock speed, dollars, and health guards?

**Unmeasured for the candidate (`$0.00` spent).** Neither candidate run has acquired a GPU, so throughput (`s/update`, `games/hr`), active hours to `u400`, peak host/GPU memory, numerical health, combat-probe saturation, and behavior log-ratios are all unrecorded. The frozen `tla-v2` incumbent benchmarks below are shown for reference only.

| Arm (two-slot Colab L4, 400 updates) | Completed seeds | Active hours to u400 | Pace (`s/update`) | Throughput (`games/hr`) | Launcher cost | Equal-time H2H vs `tla-v2` (160 deals) | Equal-update u400 H2H vs `tla-v2` (160 deals) | Score vs `native-v4` heuristic (u400, 160 deals) | Guard status |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| Incumbent (`tla-v2`, `w160l8`, 2 epochs) | `2 / 2` | `8.85 h` (`8.69`, `9.02`) | `79.7 s` | `12,299` | Frozen cohort | Reference (`50%`) | Reference (`50%`) | `50.55% ± 2.93` | Passed (attack `≤ 9.3%`, block `≤ 4.6%`, `0` faults) |
| Candidate (stabilized `w384l8`, 1 epoch) | `0 / 2` | Pending | Pending | Pending | `$0.00` (`$6.00` committed) | Pending (`0 / 2,560` played; all missing) | Pending (`0 / 2,560` played; all missing) | Pending (`0 / 1,280` played) | Unverified (no updates run) |

## What they support

- **No promotion or rejection claim is supported yet.** With zero completed updates and zero scored evaluation games, these runs establish nothing about stabilized `w384l8`'s playing strength, active-hour efficiency, seed stability, or guard compliance relative to `tla-v2`.
- **Prior exploratory screens remain directional only.** Earlier single-seed depth-stabilizer and scaling screens motivated testing `w384l8` with QK-RMSNorm and logit z-loss, but they do not substitute for this two-seed from-scratch equal-time comparison against `tla-v2`.
- **What remains unsettled:** Whether stabilized one-epoch `w384l8` completes enough updates within `8.85` active L4 hours to beat two-epoch `tla-v2` on held-out trophy deals, whether seeds `40901` and `40902` agree, what the equal-update (`u400`) margin is, and whether memory, numerics, combat saturation, and behavior log-ratio stay inside the standing guards on a packed two-slot Colab L4.

## Recommendation

**Keep `tla-v2` (`w160l8`, two-epoch bf16) as the standing TLA trophy recipe for now, and let the two queued `w384l8` seeds run on `colab-l4-s2` once Colab session capacity clears.** Do not update `manabot/recipes/tla_trophy.py`, `manabot/recipes/tla_trophy_cohort.py`, or `manabot/recipes/tla_trophy.md` on this pass.

- **Reasoning:** Promotion requires completed two-seed evidence on the incumbent's machine class with all guards verified. Zero dollars of the `$25.00` cap have been spent and both runs are already admitted in Etude's queue. Switching to a different GPU class just to bypass Colab's session limit would void the primary equal-time objective against the frozen `tla-v2` controls.
- **Next action when reviewing:** Iterate back to `experiment-run` once one of the active Colab sessions completes (or is freed), allow both queued runs to finish 400 updates on `colab-l4-s2`, run the standing held-out evaluation pass (`etude eval`), and update this report with the measured numbers.
- **What would change this recommendation:** Once both seeds complete training and paired 160-deal evaluation on `colab-l4-s2`, an equal-time advantage over `tla-v2` across both seeds with every guard passing would favor advancing stabilized `w384l8` toward `tla-v3` (and recording its cohort pins or running 3-seed `MEDIUM` + `LARGE` verification). An advantage confined to equal updates, seed disagreement, or any guard failure would favor keeping `tla-v2`.

## Caveats

- **Strongest confound — epoch count changes alongside architecture and stabilization:** The candidate trains for `1` epoch per update whereas the frozen `tla-v2` controls trained for `2` epochs. When data arrives, any gain or loss will reflect the combined package (`w384l8` + QK-RMSNorm + logit z-loss + `epochs=1`) rather than isolating model width or stabilizers alone.
- **All outcomes currently missing (`0 / 2` seeds executed):** Capacity refusals prevented any training or evaluation from running; nothing in this report measures the candidate's noise floor, variance, or guard headroom yet.
- **Two-seed replication limit:** Even after completion, two independent seeds (`40901`, `40902`) provide only two training-level replicates; the 160-deal paired interval measures held-out deal variation rather than across-seed variance.
- **Cross-host and minor schema/capacity differences vs frozen controls:** Comparing new Colab L4 runs against previously recorded `tla-v2` controls (`19cf5408d24b`) introduces cross-host L4 timing variance, any packing interruptions must be audited before trusting equal-time pairings, and the candidate inherits the standing `max_facts=2,048` ceiling (versus `512` when the controls trained) plus minor card-catalog additions since `19cf5408d24b`.

---

## Appendix: runs, admission state, controls, and dated change log

### Run ledger and costs

Both candidate training runs were admitted on commit `68810557954e32f5028d2eb3bb906e0b5b38556f` under Etude experiment `tla_w384l8_promotion` (`$6.00` committed of the `$25.00` experiment limit; `$0.00` spent as of `2026-12-02 03:00 UTC`). No evaluation runs have been launched because no candidate checkpoints exist.

| Training seed | Etude run ID | Commit | Target machine | State (2026-12-02 03:00 UTC) | Updates completed | Cap / run | Launcher cost |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| `40901` | `tla_w384l8_promotion/w384l8-qk@40901` | `68810557954e` | `colab-l4-s2` | `queued` (provider refused capacity) | `0 / 400` | `$3.00` / `22 h` | `$0.00` |
| `40902` | `tla_w384l8_promotion/w384l8-qk@40902` | `68810557954e` | `colab-l4-s2` | `queued` (provider refused capacity) | `0 / 400` | `$3.00` / `22 h` | `$0.00` |
| **Total** | | | | **0 of 2 started; 0 eval runs** | **`0 / 800`** | **`$6.00` committed / `$25.00` limit** | **`$0.00`** |

### Admission and capacity-refusal record

- **Failed initial launch (`launch=5bc7c9ab6a09`):** Requested `colab-l4-s2` at `2026-12-02T02:50:33 UTC`; machine creation (`session=e81e15c5b2c5`) failed at `02:52:12 UTC` with `Refused: Colab refused allocation: too many active sessions or capacity limit`. No run was recorded by that attempt.
- **Queued admission (`launch=cbc2aee851eb`):** Admitted both seeds into the Etude queue at `2026-12-02T02:53:22 UTC` (no attempts consumed by capacity refusals).
- **Queued allocation retries observed through `03:00:44 UTC`:** Six consecutive `colab-l4-s2` creation attempts (`02:53:44`, `02:55:08`, `02:56:09`, `02:57:19`, `02:58:37`, and `03:00:15 UTC`) received the same refusal: `Colab refused allocation: too many active sessions or capacity limit`.
- **Concurrent Colab rentals observed at `02:58 UTC`:** Three other Colab machines were already allocated on the account (`colab-g4-s4-881ead083583` starting until `05:39 UTC`, `colab-l4-4x-s2-b2aa51d28373` available until `08:31 UTC`, and `colab-l4-4x-s2-cb007fdf6261` available until `20:59 UTC`).

### Frozen control cohort and anchor references

- **Frozen `tla-v2` medium controls (`manabot/recipes/tla_trophy_cohort.py`):**
  - `tla_aligned_bf16/screen-ep2@40901` (commit `19cf5408d24b`, two-slot Colab L4, `u400` at `31,285.8 s` / `8.69 h`, `78.21 s/update`).
  - `tla_aligned_bf16/screen-ep2@40902` (commit `19cf5408d24b`, two-slot Colab L4, `u400` at `32,458.3 s` / `9.02 h`, `81.15 s/update`).
  - Mean final active time: `8.853 h` (`79.7 s/update`, `12,299 games/hr`); held-out `u400` score vs `native-v4`: `50.55% ± 2.93` (160 deals).
- **Frozen champion anchor:** `tla_trophies_colab_500k_v2/w160l8@40902` at `u2000` (commit `82c5d1d1b7cf`).
- **Artifact store and manifest:** No candidate checkpoints or evaluation files have been produced; `experiments/data.manifest.json` requires no update on this pass.

### Dated change log

- **2026-12-01 (`68810557954e`):** Committed the promotion trial module [`experiments/tla_w384l8_promotion.py`](../tla_w384l8_promotion.py) and opening question, comparison design, guards, and `$25` cost cap in this report before launching.
- **2026-12-02 UTC (`03788868ab94`, `4629af9de618`):** Colab refused the initial two-slot allocation at `02:52` (“too many active sessions or capacity limit”). Etude queued both seeds for `colab-l4-s2`. As of `02:55`, two further allocation attempts had acquired no machine. Both runs were waiting for capacity, with training, checkpoint evaluation and the promotion decision pending.
- **2026-12-02 UTC:** As of `03:00 UTC`, six queued `colab-l4-s2` allocation attempts (`02:53–03:00 UTC`) had been refused under the same active-session/capacity limit with three other Colab sessions active on the account (`$0.00` spent, `0` updates completed, `0` evaluation games played). Formatted this report in the standard reader-first structure recording the unresolved status and recommending keeping `tla-v2` until both queued seeds run and are evaluated.
