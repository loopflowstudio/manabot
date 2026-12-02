# Should stabilized w384l8 become the standing TLA trophy recipe?

At equal active training hours on a two-slot Colab L4, does one-epoch w384l8 with QK-RMSNorm and logit z-loss beat the frozen two-epoch w160l8 `tla-v2` cohort on held-out trophy deals? Train from scratch on independent seeds 40901 and 40902 for 400 updates, saving raw policies every 50. Play each candidate seed against both control seeds on the same 160 endpoint deals with decks and seats crossed. I expect roughly 55% head-to-head at equal updates. A score at or below 50% at u400 would run counter to that expectation. The larger model can complete fewer updates per L4 hour, so the primary comparison pairs checkpoints by active training time. An equal-time advantage across both seeds with healthy runs would favor promoting w384l8. An advantage confined to equal updates, disagreement between seeds, or a failed guard favors keeping the incumbent. The cap for training and evaluation together is USD 25.

## Comparison

The candidate has eight attention layers, six heads of width 64, a feedforward width of 1,536, QK-RMSNorm scale 1.3 and a policy logit z-loss coefficient of 0.0001. One epoch matches the earlier w384l8 stabilizer screen. Both sides use bf16, start without a teacher and sample each seat independently from the TLA training pools. Epoch count changes together with architecture and stabilization, so this comparison estimates their combined effect. The two frozen controls are `tla_aligned_bf16/screen-ep2@40901` and `@40902`.

Use `colab-l4-s2` with both training slots occupied. Report packing interruptions and the actual update and hour pairings. For each candidate seed the primary endpoint is its eligible checkpoint nearest the overlap with the controls' mean final active time. The standing evaluator pairs it with each control's nearest pin within 15% of the longer time. A missing eligible pair leaves that comparison unresolved.

Report each candidate seed's score and the equally weighted mean across the four candidate/control pairs. Give a paired-deal 95% interval by averaging the crossed legs and seed pairs within each deal first. The interval describes deal variation. Keep the two independent training-seed readings visible. Score u400 on the same basis. The native-v4 heuristic curve and the frozen u2000 champion provide context for the head-to-head results. [Standing evaluation schedule](../../docs/experiments.md#evaluations-against-the-frozen-cohort)

For each seed, check for zero rejected steps and nonfinite values throughout training. Compare mean attack and block saturation over u351–400 with the incumbent ceilings of 9.3% and 4.6%. Check peak per-process RSS and allocator-reserved VRAM against 24 GiB and 11 GiB. Compare the pre-step selected-action log-ratio maximum with the incumbent's clip of 0.2 and report the all-action maximum and mean alongside it. A promotion decision needs both completed seed records and their checkpoint identities. [Incumbent guard measurements](../../manabot/recipes/tla_trophy.md#guard-status-tla-v2)

## Run record

Both Etude runs use commit `68810557954e32f5028d2eb3bb906e0b5b38556f`.

| Training seed | Etude run ID |
| --- | --- |
| 40901 | `tla_w384l8_promotion/w384l8-qk@40901` |
| 40902 | `tla_w384l8_promotion/w384l8-qk@40902` |

2026-12-02 UTC — Colab refused the initial two-slot allocation at 02:52 (“too many active sessions or capacity limit”). Etude queued both seeds for `colab-l4-s2`. As of 02:55, two further allocation attempts had acquired no machine. Both runs were waiting for capacity, with training, checkpoint evaluation and the promotion decision pending.
