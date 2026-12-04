# A fast game-level Limited player

Work from native-v4 at `88a57c219`. All trial source, scripts, decisions and receipts stay in ignored `.runs/mtg687/` or `scratch/`. Only a combined candidate that passes strength and native throughput gates enters git. Use an ignored source copy, an optimized native build and source hashes before scoring. Reuse the local corpora and inference artifacts.

## Completed development passes

- Pass 1 passed counter, development and Passage reversals. Over 128 crossed games it scored −0.8 points vs v4 (paired 95% interval −3.1 to +1.6), with 99.8% / 89.9% of v4 throughput on TLA / FDN. Base `88a57c219`, manifest `153d4aed`, receipts in `.runs/mtg687/pass1.md`.
- Pass 2 fixed menace and combat casualties and passed the engine-trade and protection reversals. The combined arm gained +0.78 points in 384 crossed games (paired 95% interval −0.26 to +2.08) with 109.3% / 87.9% v4 games/s, zero invalids and near-even mean FDN selector time on identical states. Base `88a57c219`, manifest `c4653ca7`, source and receipts in `.runs/mtg687/pass2/`. Keep the forecast and ablations available as controls. The combined trial falls short of both development targets.
- Pass 3 passed native lethal, development and protection fork reversals. Combined gained +0.52 points in the 384-game screen and 0.00 on 192 disjoint confirmation games, with median throughput 116.0% / 107.3% of v4 (noisy); only one outcome moved from pass 2, a loss. Rules base `88a57c219`, manifest `563ad719`, receipts in `.runs/mtg687/pass3/`.

- Pass 4 verified the full-swing and bite-spell reversals and reproduced the pass 2 and 3 controls. Declaration alone gained +2.60 points in 384 screen games and +1.04 in 192 disjoint confirmation games. The combined arm gained +2.08 and +1.04 points. Base `88a57c219`, manifest `30ed7bf2`, source and receipts in `.runs/mtg687/pass4/`.

## Review

The native declaration changes moved development games but did not reproduce the earlier bounded search's gain. The extra bite preparation changed only five matched first-main decisions across both sets and lost one additional screen game in its own ablation. The combined arm missed the repeated +3-point development bar and reached 84.7% of v4’s median FDN throughput in a noisy run. Retain native-v4 and keep the trial source and receipts in `.runs/mtg687/pass4/`.

Held-out TLA and FDN play, full replay verification and the pinned TLA QK-RMS u400 comparison require a candidate that clears development. The final bar remains at least +3 points averaged equally across sets, a paired 95% interval above even, no material format regression, corroboration against the trained opponent and at least 95% of optimized v4 native games/s.
