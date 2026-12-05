# Should warmed EMA replace the raw evaluation export?

**Finding design, before scoring.** Does a warmed exponential moving average play better than the standing raw export once a kickstarted TLA+FDN student reaches the post-baseline regime? At update 800 on independent training seeds 40901 and 40902, play EMA directly against its own raw sibling and play both against `native-v4`. Each pair has exactly the same learner decisions, Adam steps and training cost. Use 128 held-out deals per set, crossing both seats and both decks. The main confound is continued improvement during averaging: a smoother policy can lag the raw learner while a weak heuristic can hide the difference between two strong exports. Use the direct games to measure that difference and the heuristic games to establish whether raw reached the intended 85–90%+ TLA regime. Cap total training spend at USD 12, including retries. All evaluations run on owned `mini-r2` at USD 0 rental cost.

**Prediction.** At the endpoint I expect EMA to score about 53% directly against raw, averaged equally over seeds and sets, with the same direction on both seeds. A score at or below parity would refute that predicted advantage. A reproducible direct gain with comparable or better heuristic scores on both holdouts would favor exporting EMA. It costs one policy forward per decision, the same as raw, and the learner already writes both files. If raw wins, or the advantage depends on the seed or comes at a meaningful cost on the other set, retain raw. If raw falls short of the target regime, report what happened at the attained strength and leave the post-baseline decision open.

## Why this comparison

The earlier w64 mana-float trial found that flat EMA still played much like initialization at update 50. That trial changed the available actions. It did not compare decay schedules on a mature student. The kickstarting screen found that a decaying teacher loss helped a fresh w160l8 student reach 84.4% against its heuristic at update 400 on one seed. In a closer comparison, the kickstarted one-epoch w384l8 scored 60.2% against native-v4 at update 600 on one seed. Reaching the target strength at update 800 is uncertain. [Mana-float report](mana_taps.md) · [Kickstarting report](tla_trophies_kickstart.md) · [G4 width and epoch screen](https://github.com/loopflowstudio/manabot/pull/692)

Use the stabilized `tla-v3` w384l8 recipe at `31a2adc5c3` with bf16 CUDA, QK-RMSNorm, logit z-loss 0.0001, one epoch, 256-row minibatches and the 4,000-update schedule. Each seat draws TLA or FDN with equal probability, then a training deck uniformly within the chosen set. Both fresh students use the frozen w160l8 update-2000 teacher (`tla_trophies_colab_500k_v2/w160l8@40902`, SHA-256 `26ff27b76cffd9a1076d5224b81886560262ee48a575c9cde5b9026520951f37`). Its policy weight fades linearly from 0.2 to zero over 400 updates. The remaining 400 updates use pure self-play. The joint champion's delivered milestones through update 1,400 contain raw and EMA policies only, so this screen uses the teacher route. [Standing recipe](../../manabot/recipes/tla_trophy.py) · [Joint one-epoch control](tla_fdn_epoch_bracket.md)

The raw student collects every rollout. After each outer update, EMA retains `min(0.999, (1 + n) / (10 + n))` of the previous average, where `n` is the number of previously completed updates. The raw and EMA exports therefore share their entire training trajectory. This tests the export choice. The optional two-forward ensemble would answer a separate cost question.

## Scoring and cost

The primary endpoint is EMA's direct score against raw. For each set and seed, play the same 128 deals in all three pairings with bf16, closed decklists and policy-only play. Use TLA seeds 40900–41027 and FDN seeds 54000–54127 and the corresponding disjoint deck pairs from each held-out split. This schedules 6,144 games (1,536 four-leg deals). Record draws as half a point. Report each training seed separately, with deal-clustered intervals for direct score and the paired heuristic difference. Report the mean and range across the two independent training seeds. The within-seed intervals quantify evaluation noise only. Report any failed legs and bound their contribution in the full scheduled denominator. Verify sampled replays and account for every scheduled comparison before publishing.

The two MEDIUM jobs have USD 6 per seed. Use `colab-g4-s8` if available, with `colab-l4-4x-s2` as fallback and at most two processes per L4. Apply the USD 12 aggregate ceiling across attempts and providers. The December 4 design quotes admitted both seed declarations. The rate for a new Colab assignment was unknown. Record actual launcher cost after settlement. [Experiment declaration](../tla_ema_warmup.py)

2026-12-05 UTC, before scoring. Main moved self-play to a Torch-only trainer at `8dff6fcdab`. The experiment uses that trainer on Colab and the Mac evaluation loader on `mini-r2`. A one-update CPU smoke produced raw and EMA exports at the same 269 learner decisions. Both loaded through the bf16 MLX evaluation path.

2026-12-05 02:16 UTC. Colab refused the G4 request for both seeds at `68f6cc57a634b62614b0996185b5650548e8f5ae` with HTTP 503. Etude closed launch `0dc85f82dae2` with no machine acquired, zero admitted runs and USD 0.00 committed. Submitted the same revision to the declared two-slot L4 fallback.

2026-12-05 02:20 UTC. Immediate L4 placement was busy. Etude admitted both runs to the L4 queue on submission `d995c44c98f6`. The training freeze for both is `68f6cc57a634b62614b0996185b5650548e8f5ae`.

| Training seed | Etude run ID |
| --- | --- |
| 40901 | `tla_ema_warmup/w384l8@40901` |
| 40902 | `tla_ema_warmup/w384l8@40902` |

2026-12-05 02:22 UTC. Colab refused queued L4 allocations at 02:20 and 02:22, citing active sessions or capacity. Etude confirmed neither acquired a machine and kept both run IDs queued. Neither worker started. The USD 12.00 shown by `etude limits` is the experiment commitment. Final run costs, numerical health and both update-800 checkpoint pairs are pending. Coverage is 0 of 6,144 scheduled games.
