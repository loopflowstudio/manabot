# Direction for replanning MTG-535 (from ship-review, 2026-11-30)

MTG-535 reached `ship-review` with 36 admitted TLA positions across 6 families (26 `win_by(1)` lethal puzzles and 10 `horizon_turns=2` board-predicate puzzles using `absent(...)` / `life_at_least(...)`), where calibration failed (`w64` ρ = 0.233, `w160l8` ρ = 0.731, and every checkpoint scored 0/6 on `holding_instants`).

The change is sent back to `plan` with the following direction:

> "i think its a lot stronger if its always set up as win or lose the game to start, an we should try to push that as far as we can. eventually i can iagine hitting limits but its harder to be confient that its measuring something correctly then. palying your 2 drop instead of holding up quench on 2 forexample is usually going to be correct"

> "send it back. make the plan be more ambitious to design harder puzzles that are provably correct. study old starcity games articles, patrick chapin writings, mtg the puzzling etc to generate ideas. Aim for 10 categories of at least 10 puzzles each. ok to require up to ~100 cards to be built to make it work, though clearly we want some set we can launch with"

## Requirements for the revised plan

1. **Win-or-lose-the-game outcomes only (push as far as possible):**
   - Anchor puzzles in actually winning or losing the game (`win_by` / forced win-or-die outcomes) rather than author-opinion board predicates (`absent(...)` / `life_at_least(...)`) that stop short of proving the worse play loses.
   - Example to avoid: holding up `It'll Quench Ya!` on turn 2 against an unknown non-haste 2-drop instead of playing your own 2-drop is usually wrong in real Magic; defensive and instant-holding puzzles must be constructed so the wrong play loses the game (or misses a forced crackback win).
   - Only introduce non-terminal goals if a concrete hard limit is hit and explicitly justified.

2. **Higher ambition and genuine puzzle depth, grounded in MTG puzzle literature:**
   - Study classic StarCityGames strategy/puzzle articles, Patrick Chapin's writings (*Next Level Magic*, SCG columns), *MTG: The Puzzling* (and related classic MTG tactical puzzles) to generate non-trivial, provably-correct puzzle ideas and mechanics.
   - Keep the exhaustive/adversarial verification bar so every admitted puzzle has a provably sound target play.

3. **Target taxonomy and scale: 10 categories × ≥10 puzzles each (≥100 puzzles):**
   - Expand from the initial 6 families / 36 positions to **10 named tactical categories with at least 10 admitted puzzles each**.

4. **Card budget and launchable subset:**
   - Up to ~100 new cards may be built in `managym` (on top of the ~2,483 cards already in `managym/cards/src/`) to support genuinely deep, classic tactical puzzles.
   - Define a clear **launchable subset** that works immediately (including scoring retained world-bound TLA checkpoints) alongside the full card-backed 10×10 suite, so we can launch with real signal right away while scaling to the full 100+ puzzle benchmark.

5. **Build on existing branch work:**
   - `manabot/tactics/` (position schema, choice resolution, exhaustive adversary proof, ladder, admission, CPU scoring, calibration) already exists and works on HEAD (`60ea709ef`). Reuse and evolve it rather than rebuilding from scratch.

---

# Direction update: playing around hidden opponent cards (2026-11-30)

After `code` (`cf7e6009-c0cd-45d1-ba8d-babf0bd98f4e`) completed the 105-position public-information win-or-lose suite and opened PR #672, additional scope was added directly to MTG-535 (not as a follow-up Task), to be executed via `pursue`:

> "this is a good start but we definitely are goin to want a class of puzzles that involves playing around waht the opponent might have"

> "not as a follow upt aks, but just upate the plan and then launch a pursue graph when its done"

## Requirements for the `playing_around` class

1. **Preserve the 105-position public-information suite and win-or-lose rigor:** Keep all 10 existing categories and their two-sided `win_by(turn)` proof intact.
2. **Add a provably-correct `playing_around` category (≥10 admitted positions) via multi-world dominance (`∀ h ∈ H`):**
   - A position may declare a set `H` of ≥2 plausible villain hands (`villain_hands`) of **equal card count** legal for villain's decklist (e.g., blank land vs. instant removal / combat trick / counterspell / sweeper), so hero sees the exact same closed-decklist root observation across all `h ∈ H` with zero engine or observation-format changes.
   - **Win:** A single hero opening move/prefix (which cannot branch on hidden `h` before villain acts) forces `win_by(turn)` against every legal villain reply in **every** world `h ∈ H`.
   - **Trap:** Each tempting trap wins in at least one world (e.g., blank hand) and loses to a villain refutation in at least one other world `h* ∈ H`, proving the puzzle genuinely tests playing around what villain might hold.
   - **Cook check:** No root move outside `allow_prefixes` forces a win across all `h ∈ H`.
   - **Scoring:** Checkpoint plays greedily in every world `h ∈ H` against that world's plan-free refuting adversary; the position is solved iff hero wins in all worlds `h ∈ H`.
3. **Include TLA-only `playing_around` positions** so retained world-bound TLA checkpoints (`w64` / `w160l8`) can be scored on them immediately alongside any broader-catalog positions (staying within the ~100 total new-card budget; 10 cards built so far).
4. **Keep belief-weighted EV trade-off puzzles deferred** (where playing around Card X genuinely loses in the blank-hand world and requires a prior over `H`).

