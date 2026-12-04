# A fast game-level Limited player

Work from native-v4 at `88a57c219`. All trial source, scripts, decisions and receipts stay in ignored `.runs/mtg687/` or `scratch/`. Only a combined candidate that passes strength and native throughput gates enters git. Use an ignored source copy, an optimized native build and source hashes before scoring. Reuse the local corpora and inference artifacts.

## Completed development passes

- Pass 1 passed counter, development and Passage reversals. Over 128 crossed games it scored −0.8 points vs v4 (paired 95% interval −3.1 to +1.6), with 99.8% / 89.9% of v4 throughput on TLA / FDN. Base `88a57c219`, manifest `153d4aed`, receipts in `.runs/mtg687/pass1.md`.
- Pass 2 fixed menace and combat casualties and passed the engine-trade and protection reversals. The combined arm gained +0.78 points in 384 crossed games (paired 95% interval −0.26 to +2.08) with 109.3% / 87.9% v4 games/s, zero invalids and near-even mean FDN selector time on identical states. Base `88a57c219`, manifest `c4653ca7`, source and receipts in `.runs/mtg687/pass2/`. Keep the forecast and ablations available as controls. The combined trial falls short of both development targets.
- Pass 3 passed native lethal, development and protection fork reversals. Combined gained +0.52 points in the 384-game screen and 0.00 on 192 disjoint confirmation games, with median throughput 116.0% / 107.3% of v4 (noisy); only one outcome moved from pass 2, a loss. Rules base `88a57c219`, manifest `563ad719`, receipts in `.runs/mtg687/pass3/`.

- Pass 4 verified the full-swing and bite-spell reversals and reproduced the pass 2 and 3 controls. Declaration alone gained +2.60 points in 384 screen games and +1.04 in 192 disjoint confirmation games. The combined arm gained +2.08 and +1.04 points. Base `88a57c219`, manifest `30ed7bf2`, source and receipts in `.runs/mtg687/pass4/`.

## Concept review (pass 4 state, `scratch/concept-review.html`)

The shared two-swing forecast (`Clocks`, `Race::new`) is right, but it is spent as small additive bonuses behind five entry points (`development`, `can_allow`, `winning_threat`, `attack_line`, `declaration_rank`), each re-deriving "am I ahead" with its own inequality and constants. Only `declaration_rank` returns an ordered verdict (tier, then material), and only it moved games: 196 of 2,345 matched TLA declarations, versus 13 of 4,376 first-main and 14 of 8,605 other views for every noncombat mechanism together (`pass4/tla-matched.json`). The earlier Python search changed 723/4,246 declarations and 1,249/2,779 precombat views. Explanation, not proof: a 0.3-per-turn bonus cannot overturn v4 impact scores that run to 100; a tier can. The engine profile reads rules types and is sound but inert.

## Pass 5: one verdict

Delivers a trial (still in `.runs/mtg687/pass5/`, frozen and hashed as before) where:

- `Race::after(board, Change) -> Verdict { tier, material }` replaces the five bonus shapes and their constants. `Change` is Nothing / Add(body, side) / Remove(target, now or second main) / Declare(fights); `Tier` is DeadToReply < Behind < Even < Ahead < LethalNext < LethalNow. Development, the counter hold, removal timing, protection (removing the threat drops a tier) and the declaration all compare `after(X)` against `after(Nothing)` by tier, with v4's score breaking ties inside a tier.
- The reply is priced once, by v4's `attacks()` `best_blocks` reply. The trial adds the next attack (dead and tapped creatures carried one more swing) to it and enters the full swing and the hold as two more masks in v4's mask loop. The trial's greedy `pressure`/`defense` remain only for main-phase forecasts.
- The bite arm (`bite_sources`, `combat_bite`, `bite` flag) is deleted. A power-scaled damage spell may return only as computed-amount removal inside `combat_removal`.
- Order of checks: fixtures (every pass 1–4 reversal) → matched-view change counts per decision kind → games. A mechanism changing under ~1% of the views it applies to does not reach a game screen. If the tiered form still changes only a fraction of a percent of first-main views, the two-swing horizon (`BEYOND_HORIZON = 4`) is the limit; report that a cheap native forecast does not carry noncombat planning rather than tuning further.
- Development gate: all 96 deals per set from `development_deals.py`, several seeds per deal, four-leg paired deal as the unit, one pooled paired 95% interval across sets. Held-out opens when its lower bound is above zero and the point estimate is near +3. This replaces "point ≥ +3 on the 384 screen and on the 192 confirmation" (half-widths ~2 and ~2.9 pp; both splits are already reused). Marked for review: the alternative was keeping the two-split gate, passed over because a true +3 candidate clears both only about a quarter of the time.
- Development speed reading: added matched-view selector µs per decision × decisions per game against v4 seconds per game, with laptop games/s reported beside it (pass 4 per-repetition ratios ran 81–282%). The final shipping bar stays as the Task states it (≥95% of optimized v4 native games/s plus mean/p99 selector time); the review's suggestion to restate the final bar in selector time challenges a person-set criterion and is surfaced, not adopted.

Teaches whether an ordered verdict reaches noncombat decisions at all, which decides whether more passes are worthwhile.

## Review targets

- The trial has one forecast entry point returning an ordered verdict; `development`, `can_allow`, `winning_threat`, `attack_line`, `declaration_rank` and their constants are gone, and no bite path remains.
- The declaration reply is computed once per mask by v4's block search; matched-view TLA mean/p99 selector time is no worse than pass 4 (7.17 / 155 µs) and its added cost per game is reported against v4 seconds per game.
- All pass 1–4 fixture reversals still hold (wall/Wind Drake counter hold and its flying reversal included).
- Matched-view counts per decision kind (declaration, first-main, other) on both sets are recorded before any game screen, and each noncombat consumer's change rate is stated.
- If counts justify games: a pooled paired interval over all 96 development deals per set with multiple seeds, reported with its point estimate and the decision whether held-out opens.

## Final bar (unchanged)

Held-out TLA and FDN play, full replay verification and the pinned TLA QK-RMS u400 comparison require a candidate that clears development. At least +3 points averaged equally across sets, a paired 95% interval above even, no material format regression, corroboration against the trained opponent and at least 95% of optimized v4 native games/s. Shipping diff: `combat/race.rs`, edits to `combat.rs`, `priority.rs`, `impact.rs`, `knowledge.rs`, directed tests; no `Trial` thread-local, no `heuristic_v4/` or `heuristic_pass1/` copies.

## Open choices

- Irreversible, needs a person before shipping: if v5 ships, does `native-v4` stay selectable in the same build as a frozen anchor, or is it reproduced from its commit? (`HEURISTIC_VERSION` in `manabot/sim/heuristic.py` stays `native-v4` until then.)
- Restating the final speed bar in selector time instead of laptop games/s (review question 3) is a person's call.

## Deferred findings

- Combat triggers and later spells are outside the forecast (TLA screen deal 7 lost to a full swing that tapped an animated Forest). Drop for this candidate: widening the forecast adds machinery; the DeadToReply tier makes the reply a hard veto instead.
- Twenty of 25 catalogued rules stay deferred (mulligans, scry, tapland sequencing, sweepers, library count; `scratch/limited-inventory.md`). Drop unless a matched-view count shows reach: no shared forecast.
