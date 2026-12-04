# A fast game-level Limited player

Work from native-v4 at `88a57c219`. All trial source, scripts, decisions and receipts stay in ignored `.runs/mtg687/` or `scratch/`. Only a combined candidate that passes strength and native throughput gates enters git. Use an ignored source copy, an optimized native build and source hashes before scoring. Reuse the local corpora and inference artifacts.

## Completed development passes

- Pass 1 passed counter, development and Passage reversals. Over 128 crossed games it scored −0.8 points vs v4 (paired 95% interval −3.1 to +1.6), with 99.8% / 89.9% of v4 throughput on TLA / FDN. Base `88a57c219`, manifest `153d4aed`, receipts in `.runs/mtg687/pass1.md`.
- Pass 2 fixed menace and combat casualties and passed the engine-trade and protection reversals. The combined arm gained +0.78 points in 384 crossed games (paired 95% interval −0.26 to +2.08) with 109.3% / 87.9% v4 games/s, zero invalids and near-even mean FDN selector time on identical states. Base `88a57c219`, manifest `c4653ca7`, source and receipts in `.runs/mtg687/pass2/`. Keep the forecast and ablations available as controls. The combined trial falls short of both development targets.
- Pass 3 passed native lethal, development and protection fork reversals. Combined gained +0.52 points in the 384-game screen and 0.00 on 192 disjoint confirmation games, with median throughput 116.0% / 107.3% of v4 (noisy); only one outcome moved from pass 2, a loss. Rules base `88a57c219`, manifest `563ad719`, receipts in `.runs/mtg687/pass3/`.
- Pass 4 verified the full-swing and bite-spell reversals and reproduced the pass 2 and 3 controls. Declaration alone gained +2.60 points in 384 screen games and +1.04 in 192 disjoint confirmation games. The combined arm gained +2.08 and +1.04 points. Base `88a57c219`, manifest `30ed7bf2`, source and receipts in `.runs/mtg687/pass4/`.
- Pass 5 passed all reversal fixtures and changed 82/7,999 first-main views (1.03%) versus v4. Over 2,304 crossed games it lost 0.95 points (paired 95% interval −1.78 to −0.13), with zero invalids. Held-out stays closed. Rules base `88a57c219`, manifest `bdb665e2`, evidence and source in `.runs/mtg687/pass5/`.

## Pass 5 result and review (`scratch/concept-review.html`, pass 5 state)

Pass 5 replaced the five additive bonuses with one ordered `Verdict` (tier, then v4 material) and priced the reply once with v4's block search; it lost 0.95 points over 2,304 crossed games (interval −1.78 to −0.13). Matched-view mean/p99 2.11/80.46 µs on TLA; +0.131 ms of 5.41 ms per TLA game. Games/s ratios ran 0.34 to 20.96 across repetitions, so laptop games/s cannot carry a 95% bar. Full receipts in `.runs/mtg687/pass5/report.md`.

What the review established (by substance):
- The tier is sound only where every competing play is projected by the same search (the declaration loop). In first main, unprojected plays inherit the position's tier, so any projectable creature outranks v4's whole score. TLA deal 38: Earth Kingdom Soldier beat Allies at Last every turn until turn 27, where casting it won and passing lost (`pass5/tla-deal-38-1-0.trace`).
- `LethalNext` mixes a checked block-search result with a clock-inequality estimate (`race.rs:229-238`); estimate tiers (`Behind`, `Even`, `Ahead`) veto a better v4 score.
- Pass 5 also removed v4's own multi-source `bite`/`bite_sources`/`bite_gain` scoring and replaced it with single-source `power_damage_removal`, with no flag: an incumbent change outside every arm.
- Of 82 first-main changes vs v4, only 27 (0.34%) move with any consumer flag; 36 TLA and 19 FDN survive every single ablation (unflagged edits: power-damage rewrite, 10,000 unblockable-lethal score, `impact >= 100` promoted to `LethalNow`). The 1% reach gate passed on changes the forecast did not make.
- The screen played one arm, so −0.95 cannot be split between the declaration rewrite (99 TLA declarations changed, down from pass 4's 196) and the noncombat tiers.
- `DeadToReply` checks visible creatures, not activations (TLA deal 16: animated Forest line).
- Noncombat reach of a two-swing visible-board forecast is 13–27 of ~8,000 first-main views across both shapes, versus 1,249/2,779 for the earlier Python search: the decisions exist; this forecast does not find them at this cost.

## Pass 6 result

- Pass 6 froze the ignored attribution build at manifest `555a6a57` on rules base `88a57c219`. It restored v4 bite scoring behind the power-damage flag, reproduced 25 native reversals and matched all-off to v4 on all 28,195 sampled decisions. The eight 2,304-leg ledgers, bootstrap summary, source and report are in `.runs/mtg687/pass6/`.

The historical pass 4 declaration arm gained +0.48 points against v4 (paired 95% interval −0.43 to +1.39), so the plan's positive lower-bound gate for a checked-outcome candidate did not open. It was paired with its pass 2 control because its earlier “declaration-only” label left the pass 2 engine and protection flags enabled. Pass 5 reproduced its −0.95 points. Without declarations it lost 1.43 points (−2.17 to −0.69). Adding declarations back recovered +0.48 points (+0.09 to +0.87). With every other flag disabled, declarations gained +0.39 points (−0.04 to +0.82). Removing the development tier recovered +0.69 points (+0.17 to +1.22), although that arm still scored −0.26 against v4. The FDN deal 67 replay follows both development choices through the next first main and shows the recovered win.

In the matched views, forecast consumers for development, countering, removal timing and protection changed 26 distinct first-main choices out of 7,999 (0.33%). The power-damage scoring rewrite changed 51 choices when ablated, compared with 82 changes in full pass 5 versus v4. These measurements come from the same live offers, so the original 1% first-main rate did not show material reach for the forecast. The development tier also hurt the aggregate paired result. The remaining dispositions are in [the 25-rule inventory](limited-inventory.md).

No candidate cleared development. The population was train-split TLA and FDN trophy deals, with v4 at `88a57c219` as incumbent and opponent. The forecast saw visible creatures over the attack and reply, with one extra checked attack for declaration lethal. The production selector retains native-v4. Held-out play, the pinned trained-opponent comparison, full replay verification and final native throughput remain deferred.

## Final bar (unchanged)

Held-out TLA and FDN play, full replay verification and the pinned TLA QK-RMS u400 comparison require a candidate that clears development. At least +3 points averaged equally across sets, a paired 95% interval above even, no material format regression, corroboration against the trained opponent and at least 95% of optimized v4 native games/s. Shipping diff: `combat/race.rs`, edits to `combat.rs`, `priority.rs`, `impact.rs`, `knowledge.rs`, directed tests; no `Trial` thread-local, no `heuristic_v4/` or `heuristic_pass1/` copies.

## Open choices

- Irreversible, needs a person before shipping: if v5 ships, does `native-v4` stay selectable in the same build as a frozen anchor, or is it reproduced from its commit? (`HEURISTIC_VERSION` in `manabot/sim/heuristic.py` stays `native-v4` until then.)
- Restating the final speed bar in selector time instead of laptop games/s (review question 4) is a person's call; pass 5 showed laptop games/s ratios too noisy (0.34–20.96) to carry it.
- Whether a confirmed ~+2-point combat-only gain may open held-out play below the +3 bar (review question 2), and whether a combat-only v5 satisfies the brief's "noncombat decisions must materially change" (question 3). Headless default: keep +3 and the noncombat requirement; report a smaller gain as measured.

## Deferred findings

- Widening `DeadToReply` to activations (deal 16) and the forecast to triggers and later spells. Drop: it is the bounded search again and fails the speed bar by construction; a separate bounded-native-search outcome with its own speed bar would be a new Task if a person wants it (review question 3c).
- `Trial` and `Consumer::mark` thread-locals. Drop: harness-only, never ship.

- Combat triggers and later spells are outside the forecast (TLA screen deal 7 lost to a full swing that tapped an animated Forest). Drop for this candidate: widening the forecast adds machinery; the DeadToReply tier makes the reply a hard veto instead.
- The opening, scry, mana sequencing, sweeper and library-count ideas remain deferred. The complete dispositions are in [the inventory](limited-inventory.md).
