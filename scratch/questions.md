# MTG-588 assumptions and questions

Recorded during headless kickoff (2026-12-01). All reversible; defaults taken in `scratch/plan.md`:

1. **Ledger status for Task 2 & Task 3 sections (Parts 2, 3, 609–616, 700–703/705+):**
   Marked `unreviewed` (renamed from `pending` per concept review) (with clear multiplayer/casual/procedure rows marked `out-of-scope`) rather than `needs`, so MTG-588 does not conflate deferred sections with verified missing engine mechanics. Guard test forbids `unreviewed` inside its reviewed-section list.
2. **Stickers (`123.6b #1`, `123.6c #1–#3`) and `Blatant Thievery` (`608.2f #1`):**
   Marked `out-of-scope` (Unfinity/casual stickers outside modeled competitive formats; Blatant Thievery requires 2+ opponents to exercise simultaneous multi-target control gain). `101.4 #1` (APNAP simultaneous sacrifice) applies in 2-player and is tested rather than excluded.
3. **Full-card fidelity gate on missing cards:**
   Cards that have any ability needing a whole new keyword mechanic (e.g. `Heart-Piercer Manticore` for Embalm, `Spitting Image` for Retrace, `Plague Spores` for Regeneration, `Stormscape Battlemage` for multi-kicker + Regeneration) stay `needs` rows instead of being authored with omitted abilities.
4. **CR 111.4 unnamed token naming (`Dwarven Reinforcements`):**
   Settled headless per concept review: ignored test + filed bug Task here; the rename (~50 tokens, naming vocabulary) is its own outcome.
5. **No content-hash or refresh script (Vision D):**
   Deferred out of MTG-588 per `scratch/design.md`.
6. **Concept review questions 1–3 (2026-12-01)** were unanswered; recommended answers (a) taken for all three — see plan "Concept review" section. Reversible until cards and tokens ship.

7. **CR 112.4 #1.** This example needs a stack continuous-effect model.
   The spell path reads colors from the spell's characteristics and the
   battlefield path applies color modifications to live permanents. No
   existing effect changes a spell's color and carries it into its successor
   appearance. The row records `stack-continuous-effects` as a missing
   subsystem, leaving the other Pass 1 examples independent of it.

8. **Pass 2 printing selection.** Use the regular printing when a card has
   showcase or etched variants in its debut set. Use the earliest paper
   token with the same characteristics, including the 2001 Magic Player
   Rewards Saproling.

9. **Worms of the Earth.** Keep CR 101.2 #1 and CR 608.3e #1 classified as
   needing land prohibitions and ordered optional payment. The land clauses
   in the plan cover the examples but leave the upkeep ability incomplete.
   The engine needs a choice in upkeep order that can accept two selected
   land sacrifices, accept damage or pass to the next player. Dryad Arbor
   has a complete definition and a separate land-play and mana test.
10. **Color exclusion.** Store a compact mask and serialize the excluded color
    names. A vector widened the inline `Game` past its existing size limit.

# MTG-611

11. **Mana and cost commits during resolution.** No separate state-trigger
    check after mana-ability or tap/life cost commits inside a resolution
    payment. The resolving frame's next instruction checks the committed state.
    Only a condition that becomes true and false again within one payment
    would be missed; no card in the catalog does that.
    **Superseded by the concept review:** the Sunbaked Canyon probe misses
    exactly this (ends 18, expected 22). Pass 4 checks after each activation.

12. **Concept review questions 1–3** unanswered; recommended "yes" taken for
    all: completed actions own detection with the resolving ability kept on
    the stack; simultaneous picks commit together; occurrence identity comes
    from the retained stack entry.
