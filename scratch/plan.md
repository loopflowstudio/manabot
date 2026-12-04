# A fast game-level Limited player

Work from native-v4 at `88a57c219`. All trial source, scripts, decisions and receipts stay in ignored `.runs/mtg687/` or `scratch/`. Only a combined candidate that passes strength and native throughput gates enters git. Use an ignored source copy, an optimized native build and source hashes before scoring. Reuse the local corpora and inference artifacts.

## Completed development passes

- Pass 1 passed counter, development and Passage reversals. Over 128 crossed games it scored −0.8 points vs v4 (paired 95% interval −3.1 to +1.6), with 99.8% / 89.9% of v4 throughput on TLA / FDN. Base `88a57c219`, manifest `153d4aed`, receipts in `.runs/mtg687/pass1.md`.
- Pass 2 fixed menace and combat casualties and passed the engine-trade and protection reversals. The combined arm gained +0.78 points in 384 crossed games (paired 95% interval −0.26 to +2.08) with 109.3% / 87.9% v4 games/s, zero invalids and near-even mean FDN selector time on identical states. Base `88a57c219`, manifest `c4653ca7`, source and receipts in `.runs/mtg687/pass2/`. Keep the forecast and ablations available as controls. The combined trial falls short of both development targets.
- Pass 3 passed native lethal, development and protection fork reversals. Combined gained +0.52 points in the 384-game screen and 0.00 on 192 disjoint confirmation games, with median throughput 116.0% / 107.3% of v4 (noisy); only one outcome moved from pass 2, a loss. Rules base `88a57c219`, manifest `563ad719`, receipts in `.runs/mtg687/pass3/`.
- Pass 4 verified the full-swing and bite-spell reversals and reproduced the pass 2 and 3 controls. Declaration alone gained +2.60 points in 384 screen games and +1.04 in 192 disjoint confirmation games. The combined arm gained +2.08 and +1.04 points. Base `88a57c219`, manifest `30ed7bf2`, source and receipts in `.runs/mtg687/pass4/`.
- Pass 5 passed all reversal fixtures and changed 82/7,999 first-main views (1.03%) versus v4. Over 2,304 crossed games it lost 0.95 points (paired 95% interval −1.78 to −0.13), with zero invalids. Held-out stays closed. Rules base `88a57c219`, manifest `bdb665e2`, evidence and source in `.runs/mtg687/pass5/`.

## Concept review (pass 4 state, `scratch/concept-review.html`)

The shared two-swing forecast (`Clocks`, `Race::new`) is right, but it is spent as small additive bonuses behind five entry points (`development`, `can_allow`, `winning_threat`, `attack_line`, `declaration_rank`), each re-deriving "am I ahead" with its own inequality and constants. Only `declaration_rank` returns an ordered verdict (tier, then material), and only it moved games: 196 of 2,345 matched TLA declarations, versus 13 of 4,376 first-main and 14 of 8,605 other views for every noncombat mechanism together (`pass4/tla-matched.json`). The earlier Python search changed 723/4,246 declarations and 1,249/2,779 precombat views. Explanation, not proof: a 0.3-per-turn bonus cannot overturn v4 impact scores that run to 100; a tier can. The engine profile reads rules types and is sound but inert.

## Pass 5 review

The trial used one ordered verdict and priced the reply once per mask with v4's block search. It kept the full swing and hold in the mask loop and folded computed power-scaled damage into ordinary removal. Casting, protection and countering reused the same forecast. On matched views, noncombat ablations accounted for 26/7,999 first-main changes. The counter reversals passed in fixtures and had no eligible matched views. TLA matched mean/p99 was 2.11/80.46 µs against pass 4's 7.17/154.83. Added selector time per game was 0.131 ms of 5.41 ms on TLA and 0.110 ms of 3.89 ms on FDN. Interleaved games/s medians were 104.2% and 99.7% of v4, with wide spread across repetitions.

The ordered verdict reached some noncombat choices, but the combined candidate lost on both sets. In the TLA deal 38 replay, the candidate repeatedly postponed Allies at Last. From the turn 27 position, casting it won immediately and passing lost in the reply. The limited projection also allowed lethal return damage on deal 16. The pass is complete and ready for review. No further implementation pass is planned. See `.runs/mtg687/pass5/report.md` for the full screen, timing and replay forks.

## Final bar (unchanged)

Held-out TLA and FDN play, full replay verification and the pinned TLA QK-RMS u400 comparison require a candidate that clears development. At least +3 points averaged equally across sets, a paired 95% interval above even, no material format regression, corroboration against the trained opponent and at least 95% of optimized v4 native games/s. Shipping diff: `combat/race.rs`, edits to `combat.rs`, `priority.rs`, `impact.rs`, `knowledge.rs`, directed tests; no `Trial` thread-local, no `heuristic_v4/` or `heuristic_pass1/` copies.

## Open choices

- Irreversible, needs a person before shipping: if v5 ships, does `native-v4` stay selectable in the same build as a frozen anchor, or is it reproduced from its commit? (`HEURISTIC_VERSION` in `manabot/sim/heuristic.py` stays `native-v4` until then.)
- Restating the final speed bar in selector time instead of laptop games/s (review question 3) is a person's call.

## Deferred findings

- Combat triggers and later spells are outside the forecast (TLA screen deal 7 lost to a full swing that tapped an animated Forest). Drop for this candidate: widening the forecast adds machinery; the DeadToReply tier makes the reply a hard veto instead.
- Twenty of 25 catalogued rules stay deferred (mulligans, scry, tapland sequencing, sweepers, library count; `scratch/limited-inventory.md`). Drop unless a matched-view count shows reach: no shared forecast.
