# Reversible Assumptions (3fba6b kickoff)

1. **Fix the four small probe-discovered divergences inline rather than filing separate bug Tasks** (`tla.the_earth_king` `TriggeringAmount`, `search_and_exile_named` `LibrarySearched` own-library check, `advance_to_next_step` `PlayerControl` activation after skipping combat, and `MayOnceEachTurn` re-trigger suppression).
   - Rationale: matches `5df356` (which fixed Ardyn and Dion inline and regenerated conformance/Academy fixtures in place) and keeps TLA's closing census at 0 ignored witnesses.
   - Reversible fallback: if any fix turns out to require broader engine vocabulary or breaks unrelated invariants during Pass 1, revert that fix, file a child bug Task, and keep the failing reproducer with `#[ignore = "<6-hex-id>: <reason>"]`.

2. **Two rulings classified as `needs` due to absent catalog mechanics:**
   - `tla.avatar_aang` `48a3344dab8e` -> `needs: ["counter-placement-prohibitions"]` (existing slug in `external_scenarios.jsonl`) (no catalog card prevents placing counters on permanents).
   - `tla.secret_of_bloodbending` `70151223eeea` -> `needs: ["master-warcraft"]` (no catalog card delegates a controlled player's normal decision to another player).
   - Reversible fallback: if a catalog card is found during Pass 1 that exercises either rule without test-only cards, replace `needs` with a real witness.

3. **Attacking token defender-choice rulings (`tla.fire_navy_trebuchet` `82b981e7cf44`, `tla.suki_kyoshi_warrior` `6fd03b830921`) classified as `tested`** using player-vs-planeswalker defender choice (matching existing `vow.dorothea_vengeful_victim` `f223d1a76f71` precedent; battles remain tracked by `tla.the_walls_of_ba_sing_se` `f912d4f39238` `needs: ["battles"]`).

4. **`tla.secret_of_bloodbending` `448b81551fd6` ("skips their next combat phase or turn") classified `needs: ["skip-turn"]`** (concept review, 2026-12-06). The engine fix and a combat-phase reproducer (`ptk.empty_city_ruse`) still land, but no catalog card skips a turn, so no test can assert the "or turn" clause and the plan forbids partial witnesses.
   - Reversible fallback: if the looser precedent of assumption 3 (witness the clauses the catalog can reach) is preferred, flip the row to `tested` citing the combat reproducer; the count stays 826 either way.

5. **Use a fixture-granted shroud on a real Gray Ogre, and reuse the FIN Ragnarok test for Lost Days.** No built definition grants shroud. The Aura test exercises both actual keyword flags without inventing a card, and the FIN test already builds the meld through real play.

6. **Classify Avatar Aang `87b40a513534` as superseded.** The Oracle note allows the trigger even when every airbend action is impossible. CR 701.65b requires exiling at least one object. The Avatar's Wrath witness checks both zero creatures to exile and two creatures exiled together, which yields one trigger. The empty batch does not justify changing the engine. [Wizards Comprehensive Rules, 2026-11-06](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt)

7. **Use fixture grants on real cards for the mixed mana tap and lifelink source contrasts.** Supportive Parents has shared taps but no printed ability in the catalog combines that mana cost with a source tap. A second activation on Parents combines the two existing costs and must produce exactly one Cub bonus. No damage-by-creature spell in the catalog has the Lesson type, so classify Rocky Rebuke as a Lesson in the fixture to exercise the printed Lo and Li grant without defining a card.

8. **Use the fixture to animate real Saga fronts so Clone can copy them.** The animation is not copiable. One chapter III test covers all four single-faced copies without defining a card.
9. **Fix Iroh inline with an all-targets-legal resolution condition.** Crystal Barricade reproduced the gift to an illegal opponent. Preserve CR 608.2b's usual partial resolution and enforce the dependency only on this indivisible gift.

10. **Compose existing mechanics on catalog cards for the C7 contrasts the printed pool lacks.** The Serpent fixture pairs Thalia's cost rule with a creature tax and a paid exile grant. The foretell fixture grants the existing keyword to a Lightning Bolt for instant timing and to Alchemist's Retrieval to contrast foretell with its printed cleave and fixture-granted additional costs. No new card or mechanic was needed.
