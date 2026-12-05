# Should warmed EMA replace the raw evaluation export?

**Finding design, before scoring.** Does a warmed exponential moving average play better than the standing raw export once a kickstarted TLA+FDN student reaches the post-baseline regime? At update 800 on independent training seeds 40901 and 40902, play EMA directly against its own raw sibling and play both against `native-v4`. Each pair has exactly the same learner decisions, Adam steps and training cost. Use 128 held-out deals per set, crossing both seats and both decks. The main confound is continued improvement during averaging: a smoother policy can lag the raw learner while a weak heuristic can hide the difference between two strong exports. Use the direct games to measure that difference and the heuristic games to establish whether raw reached the intended 85–90%+ TLA regime. Cap total training spend at USD 12, including retries. All evaluations run on owned `mini-r2` at USD 0 rental cost.

**Prediction.** At the endpoint I expect EMA to score about 53% directly against raw, averaged equally over seeds and sets, with the same direction on both seeds. A score at or below parity would refute that predicted advantage. A reproducible direct gain with comparable or better heuristic scores on both holdouts would favor exporting EMA. It costs one policy forward per decision, the same as raw, and the learner already writes both files. If raw wins, or the advantage depends on the seed or comes at a meaningful cost on the other set, retain raw. If raw falls short of the target regime, report what happened at the attained strength and leave the post-baseline decision open.

**Current status: unrun — training queued, 0 of 6,144 scheduled games played.** Neither training seed has acquired a Colab GPU yet because three other experiments occupy active Colab L4 sessions, and Colab also returned HTTP 503 for G4 capacity. Zero training updates, zero checkpoints, and zero held-out games exist. Keep raw as the standing evaluation export, keep `learning.ema_warmup=False` as the opt-in default, and leave [`experiments/ledger.tsv`](../ledger.tsv) without a verdict row until both seeds finish and are scored.

## Question

1. At update 800 on two independent training seeds (`40901` and `40902`), does a warmed exponential moving average checkpoint beat its own raw sibling head-to-head on held-out TLA and FDN deals?
2. Does the raw kickstarted `w384l8` student reach the intended 85–90%+ post-baseline TLA regime against `native-v4` by update 800, and does warmed EMA maintain comparable or better heuristic strength on both sets?

The earlier w64 mana-float trial found that flat EMA still played much like initialization at update 50, but that trial changed the available actions and did not compare decay schedules on a mature student. The kickstarting screen found that a decaying teacher loss helped a fresh `w160l8` student reach 84.4% against its heuristic at update 400 on one seed, while in a closer comparison a kickstarted one-epoch `w384l8` scored 60.2% against `native-v4` at update 600 on one seed. Reaching the target strength at update 800 is therefore uncertain. [Mana-float report](mana_taps.md) · [Kickstarting report](tla_trophies_kickstart.md) · [G4 width and epoch screen](https://github.com/loopflowstudio/manabot/pull/692)

## Method

Both seeds are declared in [`experiments/tla_ema_warmup.py`](../tla_ema_warmup.py) and frozen at commit `68f6cc57a634b62614b0996185b5650548e8f5ae`. Each seed trains from scratch for 800 updates (`MEDIUM` preset) using the stabilized `tla-v3` `w384l8` recipe at `31a2adc5c3`: bf16 CUDA, QK-RMSNorm, policy logit z-loss `0.0001`, one epoch, 256-row minibatches, and the 4,000-update learning schedule. Each seat draws TLA or FDN with equal probability, then draws a training deck uniformly within the chosen set. Both fresh students use the frozen `w160l8` update-2000 teacher (`tla_trophies_colab_500k_v2/w160l8@40902`) whose policy weight fades linearly from `0.2` to `0` over updates 1–400; updates 401–800 use pure self-play. The joint champion's delivered milestones through update 1,400 contain raw and EMA policies only (no learner state), so this comparison uses the explicit teacher route. [Standing recipe](../../manabot/recipes/tla_trophy.py) · [Joint one-epoch control](tla_fdn_epoch_bracket.md)

The raw student collects every rollout. After each outer update, with `n` previously completed updates, EMA retains `min(0.999, (1 + n) / (10 + n))` of the previous average (`learning.ema_warmup=True`). Both exports share their entire trajectory — identical learner decisions, Adam steps, and training cost — and each costs one policy forward per decision at evaluation time. The optional two-forward `(raw, ema)` ensemble doubles evaluation compute and is left to a separate cost question.

### Controls and accounting

- **Learned skill vs deck strength and seat order.** For each set and seed, play the same 128 held-out deals across all three pairings (`Warmed EMA vs raw`, `Raw vs native-v4`, `Warmed EMA vs native-v4`) with closed decklists and four crossed legs per deal (both decks × both seats): TLA seeds `40900–41027` from 873 held-out pools and FDN seeds `54000–54127` from 1,655 held-out pools. This schedules 1,536 four-leg deals (6,144 games). Draws count as half a point.
- **Rules changes and exposure.** Both exports come from the same training run, engine revision, observation layout, and per-seat 50/50 TLA+FDN roster. Report each independent training seed (`40901`, `40902`) separately with deal-clustered 95% intervals (evaluation noise only), plus the cross-seed mean and range across the two independent seeds.
- **Policy-only compute vs search.** Every evaluation game uses policy-only bf16 inference with zero search on owned `mini-r2` (`USD 0.00` rental cost). Once runs complete, report training pace (active seconds per update and games per hour) and evaluation speed (seconds per decision and games per hour) alongside playing strength.
- **Missing games and replay checks.** Keep any unscored or failed leg in the full 6,144-game denominator as missing — never zero, never dropped — and bound scores over the full schedule. Verify sampled replays before publishing a finding.
- **Budget and hardware.** Cap total training spend at USD 12 across both `MEDIUM` runs (`USD 6.00` per seed), targeting `colab-g4-s8` first and falling back to two-slot `colab-l4-4x-s2` (at most two processes per L4).

## Results

**No training updates or held-out games have executed yet (0 of 6,144 scheduled games; 100% missing in the full denominator).** Both training runs remain queued in Etude waiting for Colab L4 allocation, so every direct comparison, heuristic comparison, training-speed measurement, and evaluation-speed measurement is pending.

| Scheduled comparison (128 four-leg deals per seed) | Seed 40901 (scored / scheduled) | Seed 40902 (scored / scheduled) | Combined missing | Status |
| --- | ---: | ---: | ---: | --- |
| TLA held out, warmed EMA vs raw | 0 / 512 | 0 / 512 | 1,024 / 1,024 | Pending (training queued) |
| FDN held out, warmed EMA vs raw | 0 / 512 | 0 / 512 | 1,024 / 1,024 | Pending (training queued) |
| TLA held out, raw vs `native-v4` | 0 / 512 | 0 / 512 | 1,024 / 1,024 | Pending (training queued) |
| FDN held out, raw vs `native-v4` | 0 / 512 | 0 / 512 | 1,024 / 1,024 | Pending (training queued) |
| TLA held out, warmed EMA vs `native-v4` | 0 / 512 | 0 / 512 | 1,024 / 1,024 | Pending (training queued) |
| FDN held out, warmed EMA vs `native-v4` | 0 / 512 | 0 / 512 | 1,024 / 1,024 | Pending (training queued) |
| **Total** | **0 / 3,072** | **0 / 3,072** | **6,144 / 6,144** | **Pending** |

*Pre-launch pipeline check (exploratory, not a strength or throughput measurement):* One local two-stream CPU smoke with the pinned teacher ran a single update (`269` learner decisions, `4.94 GiB` peak RSS), wrote distinct raw and warmed EMA checkpoints on matching clocks, loaded both through the bf16 MLX evaluation path, and verified that both holdouts resolve all 384 four-leg deals per seed.

## What they support

**Current evidence does not support any claim about warmed EMA playing strength, post-baseline regime attainment, or training and evaluation cost.**

What is established today:

- Opt-in EMA decay warmup (`learning.ema_warmup=True`) is implemented and verified to resume on the saved outer-update clock (`8348fa79f1`, [PR #762](https://github.com/loopflowstudio/manabot/pull/762)), writing distinct raw and EMA checkpoints readable by the bf16 MLX evaluator.
- Both `MEDIUM` training runs are frozen at `68f6cc57a634b62614b0996185b5650548e8f5ae` and admitted in Etude's L4 queue within the USD 12.00 cap.

What remains completely unsettled until the runs complete and are scored:

- Whether warmed EMA beats raw head-to-head on TLA and FDN across independent seeds `40901` and `40902`.
- Whether kickstarted `w384l8` reaches 85–90%+ against `native-v4` on TLA at update 800, and whether EMA preserves heuristic strength on both sets.
- Training pace (active seconds per update, games per hour), evaluation cost (seconds per decision, games per hour), numerical health, and replay integrity.

## Recommendation

**Retain raw as the standing evaluation export and keep `learning.ema_warmup=False` as the opt-in default.** With zero scored games, there is no evidence to change any training or export default.

**Do not add a verdict row to [`experiments/ledger.tsv`](../ledger.tsv) yet.** An unrun protocol teaches nothing about the lever and must not be recorded as `inconclusive` or `kept`.

**What changes next and what would change this recommendation:** Wait for Colab L4 session capacity to clear (or approve redirecting the queued runs to another GPU provider within the existing USD 12.00 ceiling). Once both update-800 checkpoint pairs arrive, run Etude evaluation on owned `mini-r2` across all 6,144 scheduled games, verify sampled replays, update this report with whole-deal paired scores, uncertainty, and plain-unit costs beside strength, and record the resulting verdict in `experiments/ledger.tsv`. A reproducible direct advantage for warmed EMA across both independent training seeds with comparable or better heuristic scores on TLA and FDN would justify reconsidering the default evaluation export.

## Caveats

- **100% missing coverage:** 0 of 6,144 scheduled games have run; every scheduled game remains in the denominator as missing. No exploratory smoke check substitutes for scored runs.
- **Strongest confound (unmeasured until scoring):** Continued improvement during averaging. At update 800 of a 4,000-update schedule (`lr=1e-4`), a `0.999` EMA can lag a still-improving raw policy, while `native-v4` may be too weak to separate two strong policies. Direct EMA-vs-raw games isolate the export difference and heuristic games test whether raw reached the intended 85–90%+ TLA regime.
- **Provider capacity block and unobserved CU rate:** Colab refused both G4 (HTTP 503) and L4 (`too many active sessions or capacity limit` while three other experiments hold active Colab L4 rentals). Until a machine starts, the Colab CU rate is unobserved (`max_usd not enforced` in `etude status`); actual launcher cost will be recorded once settled.
- **Two training seeds:** Once completed, seeds `40901` and `40902` give two independent data points; within-seed deal-clustered intervals measure evaluation noise only.
- **Single-forward scope:** This study evaluates single-forward raw vs warmed EMA at matched evaluation cost and does not test a two-forward `(raw, ema)` probability-averaging ensemble.

## Appendix

### Run ledger

Etude admitted both training runs on submission `d995c44c98f6` at frozen commit `68f6cc57a634b62614b0996185b5650548e8f5ae`. As of `2026-12-05 02:25 UTC`, neither run has acquired a machine or started an attempt. `etude limits` reports `USD 12.00 of USD 12.00 committed` (`USD 0.00` incurred; CU rate unobserved).

| Training seed | Etude run ID | Frozen commit | Status | Updates / checkpoints | Launcher cost (USD) |
| --- | --- | --- | --- | ---: | ---: |
| 40901 | `tla_ema_warmup/w384l8@40901` | `68f6cc57a634` | Queued (`provider refused: Colab refused allocation: too many active sessions or capacity limit`) | 0 / 800 (`0` saved) | `0.00` incurred (`6.00` cap committed; CU rate unobserved) |
| 40902 | `tla_ema_warmup/w384l8@40902` | `68f6cc57a634` | Queued (`provider refused: Colab refused allocation: too many active sessions or capacity limit`) | 0 / 800 (`0` saved) | `0.00` incurred (`6.00` cap committed; CU rate unobserved) |

### Evaluation schedule and delivery state

- **Benchmarks declared (`experiments/tla_ema_warmup.py`):** `ema-warmup-tla-40901`, `ema-warmup-fdn-40901`, `ema-warmup-tla-40902`, `ema-warmup-fdn-40902` (each 384 four-leg deals = 1,536 games; 6,144 games total).
- **Delivery:** 0 evaluation runs launched, 0 deals delivered, 0 of 6,144 games scored. No new result files exist under `experiments/data/` and `experiments/data.manifest.json` is unchanged.

### Pinned commits and inputs

- Branch base commit: `8dff6fcdabccdfa5319b59456b377b2b29293ef8`
- EMA warmup prerequisite commit: `8348fa79f18aee02f569197b34b285ee48b87f69` ([PR #762](https://github.com/loopflowstudio/manabot/pull/762))
- Frozen training and declaration commit: `68f6cc57a634b62614b0996185b5650548e8f5ae` (`experiments/tla_ema_warmup.py`)
- TLA trophy corpus (`experiments/data/mtg409/pools-v2/corpus.json`, 17,321,701 bytes; 7,859 playable train / 873 playable held-out): SHA-256 `fcf307a506405682936f8310f6eb1059cba23c2ee2ff947e6b137af449004ecb`
- FDN trophy corpus (`experiments/data/mtg540/pools-v1/corpus.json`, 30,594,096 bytes; 14,899 playable train / 1,655 playable held-out): SHA-256 `e82e522fcfb7f11a05d121905b6a578a069e97badf091056ce189d2855748cb2`
- Frozen teacher (`r2://manabot/jobs/tla_trophies_colab_500k_v2/w160l8@40902/out/policies/00002000-raw.safetensors`, 27,688,498 bytes): SHA-256 `26ff27b76cffd9a1076d5224b81886560262ee48a575c9cde5b9026520951f37`

### Dated change log

2026-12-05 UTC, before scoring. Main moved self-play to a Torch-only trainer at `8dff6fcdab`. The experiment uses that trainer on Colab and the Mac evaluation loader on `mini-r2`. A one-update CPU smoke produced raw and EMA exports at the same 269 learner decisions. Both loaded through the bf16 MLX evaluation path.

2026-12-05 02:16 UTC. Colab refused the G4 request for both seeds at `68f6cc57a634b62614b0996185b5650548e8f5ae` with HTTP 503. Etude closed launch `0dc85f82dae2` with no machine acquired, zero admitted runs and USD 0.00 committed. Submitted the same revision to the declared two-slot L4 fallback.

2026-12-05 02:20 UTC. Immediate L4 placement was busy (`8ede9dc32a2e`). Etude admitted both runs to the L4 queue on submission `d995c44c98f6`. The training freeze for both is `68f6cc57a634b62614b0996185b5650548e8f5ae`.

2026-12-05 02:22 UTC. Colab refused queued L4 allocations at 02:20 and 02:22, citing active sessions or capacity. Etude confirmed neither acquired a machine and kept both run IDs queued. Neither worker started. The USD 12.00 shown by `etude limits` is the experiment commitment. Final run costs, numerical health and both update-800 checkpoint pairs are pending. Coverage is 0 of 6,144 scheduled games.

2026-12-05 02:25 UTC. Re-checked Etude status and logs for the report pass. Colab continued refusing queued L4 allocation (`sessions 94c2e2e5afbd, 3d72cb3dcd42, 011a14a6c4da`) while three other experiments hold active `colab-l4-4x-s2` rentals. Both runs remain queued at 0 updates, 0 checkpoints, and 0 of 6,144 games scored; `experiments/ledger.tsv` remains unchanged because an unrun protocol carries no verdict.
