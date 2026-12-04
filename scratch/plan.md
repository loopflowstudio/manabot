# A fast game-level Limited player

Work from native-v4 at `88a57c219`. All trial source, scripts, decisions and receipts stay in ignored `.runs/mtg687/` or `scratch/`. Only a combined candidate that passes strength and native throughput gates enters git. Use an ignored source copy, an optimized native build and source hashes before scoring. Reuse the local corpora and inference artifacts.

## Completed development passes

- Pass 1 passed counter, development and Passage reversals. Over 128 crossed games it scored −0.8 points vs v4 (paired 95% interval −3.1 to +1.6), with 99.8% / 89.9% of v4 throughput on TLA / FDN. Base `88a57c219`, manifest `153d4aed`, receipts in `.runs/mtg687/pass1.md`.
- Pass 2 fixed menace and combat casualties and passed the engine-trade and protection reversals. The combined arm gained +0.78 points in 384 crossed games (paired 95% interval −0.26 to +2.08) with 109.3% / 87.9% v4 games/s, zero invalids and near-even mean FDN selector time on identical states. Base `88a57c219`, manifest `c4653ca7`, source and receipts in `.runs/mtg687/pass2/`. Keep the forecast and ablations available as controls. The combined trial falls short of both development targets.
- Pass 3 passed native lethal, development and protection fork reversals. Combined gained +0.52 points in the 384-game screen and 0.00 on 192 disjoint confirmation games, with median throughput 116.0% / 107.3% of v4 (noisy); only one outcome moved from pass 2, a loss. Rules base `88a57c219`, manifest `563ad719`, receipts in `.runs/mtg687/pass3/`.
- Pass 4 verified the full-swing and bite-spell reversals and reproduced the pass 2 and 3 controls. Declaration alone gained +2.60 points in 384 screen games and +1.04 in 192 disjoint confirmation games. The combined arm gained +2.08 and +1.04 points. Base `88a57c219`, manifest `30ed7bf2`, source and receipts in `.runs/mtg687/pass4/`.
- Pass 5 passed all reversal fixtures and changed 82/7,999 first-main views (1.03%) versus v4. Over 2,304 crossed games it lost 0.95 points (paired 95% interval −1.78 to −0.13), with zero invalids. Held-out stays closed. Rules base `88a57c219`, manifest `bdb665e2`, evidence and source in `.runs/mtg687/pass5/`.

- Pass 6 froze the attribution build (manifest `555a6a57`, rules base `88a57c219`): eight 2,304-leg arms, all-off identical to v4 on 28,195 matched views, 25 native reversals reproduced. Receipts in `.runs/mtg687/pass6/`, copied outside the worktree to `/Users/jack/src/mtg687-receipts/pass6/` (89 MB, reproduces passes 1–6) with the inventory.

## Result: the trial is closed, no v5

- **Best candidate.** The checked-outcome candidate is pass 5's declaration rerank with every other flag off. It gained +0.39 points (−0.04 to +0.82) over 2,304 legs, changing 179 of 4,720 declarations and no other decision. Adding it to the other flags gained +0.48 (+0.09 to +0.87). Nothing measured approaches the +3 bar, and it changes no noncombat decision.
- **What hurt.** The remaining pass 5 flags cost 1.43 points (−2.17 to −0.69); the development tier alone cost 0.69 (−1.22 to −0.17). About −0.7 is unattributed between the unscored power-damage rewrite, engines and interactions; v4's bite scoring is retained either way.
- **Reach.** Forecast consumers changed 26 of 7,999 first-main views (0.33%); the earlier Python search changed 1,249 of 2,779 precombat decisions. The decisions exist; a two-swing visible-board forecast does not find them.
- **Screen size.** Pass 4 read +2.60 (+0.78 to +4.43) on 384 tuned games and +0.48 on 2,304. Effects available here are under a point; a screen that cannot resolve half a point cannot steer them.
- **Regime.** Train-split TLA/FDN trophy deals, v4 as incumbent and opponent; no held-out, trained-opponent, replay-verification or final throughput run (reserved for a candidate that cleared development).
- Production keeps `native-v4`; `HEURISTIC_VERSION` is unchanged and nothing enters git. The 25 rules each carry a status (existing in v4, tested, or deferred) in [the inventory](limited-inventory.md).

## What the person receives

The closing report `.runs/mtg687/pass6/report.md` (copy in `/Users/jack/src/mtg687-receipts/pass6/report.md`) and the 25-rule inventory. Headless choice (review question 1, option a): no commit, report and inventory handed over at ship-review, receipts kept outside the worktree. Passed over: committing the null under `experiments/reports/` (the repository rule) because the Task forbids committing negative results; a person may choose it.

## What would reopen it

A bounded native search over precombat decisions, as its own Task with a speed bar set for it and a 2,304-leg screen from its first pass (review question 3b). Not filed headlessly.

## Review targets

Met by this realign (pass 6 review findings 1–5): candidate named by its own number in plan, report and inventory row 12; status column on all 25 rules; small-screen limit in the report; receipts outside the worktree; plan closed. No code target remains.

## Open for a person

- Accept the null and choose where the report lives (question 1: Task only, or commit under `experiments/reports/`).
- The +0.39 declaration rerank: record only (default) or its own v4-patch Task (question 2).
- Bounded native search as a separate outcome (question 3).
- Moot unless a v5 exists later: `native-v4` selectable beside v5, and restating the speed bar in selector time.

## Deferred findings

- Scoring the power-damage rewrite's isolated games (one more 2,304-leg arm). Drop: no decision depends on it.
- Widening `DeadToReply` to activations and the forecast to triggers and later spells. Drop: that is the bounded search above.
- `Trial`, `Consumer` and `heuristic_pass4` exist only in ignored source. Drop.
