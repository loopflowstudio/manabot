# MTG-612 assumptions and decisions

Recorded during headless `card-batch` planning (2026-12-01). All reversible; defaults taken in `scratch/plan.md`:

1. **`token.jace` and `token.heartwood` are unnamed tokens under CR 111.4.**
   `fra.rs` creates `token.jace` with *"create a blue Jace planeswalker token"* (subtype `Jace`, no explicit *"named Jace"* clause) and `token.heartwood` with *"Create a Heartwood token"* (predefined artifact subtype `Heartwood`, analogous to Treasure/Food/Clue under CR 111.10). Both derive `"Jace Token"` and `"Heartwood Token"`. Only the 9 tokens whose creating text specifies a name or copies a named card (`Ajani's Pridemate`, `Ballistic Boulder`, `Boo`, `Cadet`, `Koma's Coil`, `Marit Lage`, `Scion of the Deep`, `Tarmogoyf`, `Zeppelin`) keep explicit names.

2. **`ContentPack::token_name` strips trailing `" Token"` for prose descriptions.**
   Its only three callers format `"Create {count} {} token(s)"`, `"Create a {} token"`, and `"Pending: create {count} {} tokens."`. Stripping `" Token"` avoids stuttering `"Create 1 Clue Token token"` while keeping `Object::name`, `ObjectDefinition::printed.name`, `registry_name`, and on-board labels faithful to CR 111.4 (`"Clue Token"`).

3. **Frozen Academy `v2/manifest.json` packs stay immutable.**
   Modifying `managym/academy/packs/*/v2/manifest.json` would invalidate `manifest_sha256` pinned by frozen study receipts and `-w17*.json` evidence. Instead, `academy/ui/src/lib/curated-pack.ts` (`resolveTreatment`) falls back to stripping trailing `' Token'`, while `card_art.py` and `card_faces.py` resolve `"Ally Token"` directly from the live catalog (`scryfall_id` cache keys are unchanged).

4. **No new wire field on `TokenDefinition` / `PoolDefinition`.**
   Deriving `printed.name` when empty in `TokenDefinition::new` / `ObjectDefinition::token` keeps `managym/__init__.pyi` and `tests/public_api.json` patch-clean, with zero runtime overhead. `check_scryfall.py` derives the Scryfall printed token title from `token_definitions()` subtypes for unnamed tokens.

5. **Pre-0.3.0 synthetic `execution/6/<old>` retirements stay covered.**
   Because the 41 old unnamed token names leave live `content_names()`, `token_renames::record_renames()` also emits retired `("token", "execution/6/<old>", None)` entries for renamed `"name"` records so pre-0.3.0 checkpoints remain loadable.

## Implementation pass 1 (2026-12-01)

6. **Name derived in the token helper, not in `TokenDefinition::new` / `ObjectDefinition::token`.**
   `default_token_name` lives in `managym/state/src/card.rs` as planned, but `tokens.rs::face` calls it when it builds the subtypes, and `named_face` overrides the name. No constructor or empty-name normalization: the catalog is the only token source, and `scryfall::unnamed_tokens_are_named_for_their_subtypes` guards every row. Fewer paths that can disagree.
7. **`check_scryfall.py` accepts `<Scryfall title> Token` for any token** rather than recomputing subtypes; same coverage, no extra catalog read.

## MTG-588 sync (2026-12-01)

Kept the MTG-612 plan and decisions in this checkout. The README examples
follow the merged ledger, which marks CR 111.4 #1 tested and CR 603.8 #1 a bug.

## Implementation pass 2 (2026-12-01)

8. **Re-record the `cr-examples` evidence and receipts in place.** `evidence-cr-examples.json` and the `*-cr-examples.json` authored-match receipts come from the unmerged parent MTG-588 (`f336d01fb`, not on `origin/main`). They are not frozen evidence yet, so they are overwritten for the current catalog rather than given a new suffix. If MTG-588 re-records first, take its files and record again on sync.

## Realign after concept review (2026-12-01)

9. **Seed both spellings on checkpoint load.** A writer's `Text("Ally")` row initializes the new `Text("Ally Token")` row and stays on the bare subtype. Alternative: leave the new row unseen. Marked for ship-review.
10. **Historical "Ally" resolves to today's "Ally Token" printing in Academy**, label unchanged. Alternative: no alias. Marked for ship-review.

## MTG-588 card crate sync (2026-12-01)

11. Keep the split card test roots and the shared prepared-inset helper from
    MTG-588. Apply the CR 111.4 expectations in that helper and refresh the
    three `cr-examples` artifacts and the live Academy opening fixtures
    against the combined catalog.

## Realign after concept review 2 (2026-12-01)

12. **An ambiguous token label shows no printed P/T or art.** "Beast Token" names three definitions; Inspect shows only recorded values and shared face fields. Alternative: a representative printing (wrong credit, possibly false printed abilities). Marked for ship-review.

## MTG-588 catalog-kind sync (2026-12-01)

13. Keep the MTG-612 plan, decisions and tour. Use the incoming ledger prose
    with the active CR 111.4 card test command. Use the incoming live fixture
    files as the replay input because both sides pin the same configurations,
    offer IDs and labels. Replay reproduced the branch's four demos and five
    navigation positions. Keep the recorded navigation frames since replay
    only changed the session IDs and their frame hashes. The semantic corpus
    and authored authority also reproduced byte for byte.

## Main sync (2026-12-02)

14. Keep the MTG-612 plan, decisions and tour after main removed the parent
    task's notes. Replay main's live Academy fixture Commands against the
    combined catalog and record fresh conformance evidence under
    `cr-examples-token-names` now that the earlier receipts are on main.
    Retain the branch's navigation frames after comparing their values with
    the replay, which changed their session IDs and frame hashes only.

## Realign after concept review 4 (2026-12-02)

15. **A name-only history link omits disputed rules text.** Old viewer tracks stay readable; no namesake's abilities on an earlier event. Alternative: first visible match (current). Marked for ship-review.
16. **Name-based art URLs carry `of=` and revalidate**; server cache stays keyed by Scryfall ID. Alternative: public printing-ID immutable route. Marked for ship-review.

## Realign after concept review 5 (2026-12-02)

17. **Deck-tracker Clone miscount deferred to its own Task**, though the review filed it as this work: `deck-tracker.ts` is unchanged on this branch and the bug exists on main with the old names; the fix needs native physical-card evidence in the viewer projection. Alternative: fold it into pass 8. Marked for ship-review.
18. **Stack spells carry an optional `object_id` in new Academy frames** (review Q2, recommended). Alternative: guess by controller and printed name, which fails for copies and control changes.
19. **Closed tracker keeps "visible at the selected stop"** (review Q1, recommended); moot here until #17's Task.

## Realign after concept review 6 (2026-12-02)

20. **Priority button reads "Pass priority"**; prompt names the stack object's kind and controller, row quotes the text (review Q1, recommended). Alternative: conjugate "you" in rules text, which needs to parse costs, targets and quotations.
21. **Recorded stack entries own row count and order** (review Q2, recommended). Alternative: keep spell-card fallback rows beside entries, which duplicates a spell in older frames.

## Pass 9 (2026-12-02)

22. **Exact ability sources come from native presentation subjects** (`stack_source:<stack id>`, present only while `zones.zone_of(source)` still finds the recorded appearance in a public non-stack zone with a visible slot) and reach the wire as optional `StackEntryView.source_object`. Reason: a graveyard card keeps its public id across zone changes, so Academy cannot tell the activating appearance from a successor by `source_permanent`. Older frames without `source_object` join only a permanent by `source_permanent`. Alternative: correct `source_permanent_id` in the observation, which changes policy input.

19. **Stack-row text and source lifetime (review 7 Q1, Q2).** Took the recommended directions: the row exposes the complete recorded effect, visibly and accessibly, even after its source leaves; inspection follows a source spell only while it is on the stack. Alternative (follow the card to the graveyard) passed over: CR 400.7 makes it a new object.
20. **Cast-trigger "delayed" wording deferred.** Pre-existing producer bug on main; fixing it changes native labels consumed by LLM text and recordings, so it is a separate Task rather than pass 10.

## Realign after concept review 8 (2026-12-02)

23. **A pinned stack ability follows the entry, not its source** (review 8 Q1, recommended): source preview while the source link is live, then the entry's recorded instructions, cleared when the entry leaves. Alternative: frozen source-card preview, which needs a historical label and viewer scope. The dock's cross-viewer retention predates this branch but the new stack preview feeds it, so it is fixed here. Marked for ship-review.
24. **Target labels use the projection that draws the stack row** in Play, Replay and Study (review 8 Q2, recommended). Alternative: live-tip lookup, which loses what the player knew at the stop.

## Pass 11 (2026-12-02)

25. **Inspection scope is `match_id` plus viewer seat.** A pinned selection reappears when the same viewer returns; a Study branch shares the match id, and its entries and objects are re-read from the branch's drawn board. Alternative: clear the pin on every viewer switch, or add a branch identity prop to Board.
26. **Stack rows carry `targets`** named in `boardView` rather than Rail reading a frame, so the row and its labels cannot come from different projections. Alternative: a `drawn` prop on Rail.

## Realign after concept review 9 (2026-12-02)

27. **An object pin goes blank when its object leaves the shown evidence** (review 9 Q1, recommended); a name selected from a still-visible history line keeps its label. Alternative: keep the cached name, which leaks a closed optional reveal into the dock.
28. **Switching Study lines clears the pin, dock stays open** (review 9 Q2, recommended). Alternative: remember a pin per branch, which needs branch lifetimes the board does not track.

## Pass 12 (2026-12-02)

29. **Graveyard target exactness is certified natively, not in the frame.** `Observation::stack_target_data` reads `game.state.object(object).ok()?`, which rejects a stale appearance (CR 400.7), so a frame's graveyard target is the current exact appearance; Academy joins it by card id without checking incarnation. A decision card the board does not draw (an arranged library card) inspects by its offer label as a name pin.

## Realign after concept review 10 (2026-12-02)

30. **A history pin restores when the same viewer, branch, line and segment are shown again** (review 10 Q1, recommended). Alternative: clear permanently at the first missing stop, which loses the selection on a round trip.
31. **Continuation race deferred to its own Task** though review 10 filed it as this work: `seeLine` and Study entry are unchanged from main apart from the `branch` key. Recommended direction for that Task: the first selection wins and both entry controls show the pending read (review Q2). Alternative: fold into pass 13. Marked for ship-review.

## Pass 13 (2026-12-02)

32. **History scope is the presentation track's own scope plus the Board branch** (`live:<match>`, `replay:<id>:viewer:<seat>`). A non-Watch recording whose rail reads `index.history` still keys by the acting viewer's presentation scope, so stepping to a position of the other acting seat blanks the pin until that seat's positions return. Alternative: give Board an explicit history-scope prop from each page.

## Realign after concept review 11 (2026-12-02)

33. **A Lesson pin returns with its original decision** (review 11 Q1, recommended): pin the candidate reference, resolve against the displayed decision; empty panel → empty dock. Alternative: clear permanently at first rewind, which loses the round trip.
34. **Keyboard reach for names in jump rows deferred to its own Task** though review 11 filed it as this work: jump rows were non-focusable on main. Recommended direction (Q2): keep the jump, make each name reachable. Marked for ship-review.
35. **History pin follows the history source the rail selected** (review 11 Q3, recommended), replacing #32's presentation-scope assumption. Alternative: clear on every viewer change.

## Pass 14 (2026-12-02)

36. **Offered pins share one id space for tray candidates and group items.** The tray and a grouped panel are never shown together (`trayShown` excludes both groups), so `offeredCards` returns one list. #32 is superseded by #35 as built (`replay.ts::historyScope`).

## Realign after concept review 12 (2026-12-02)

37. **An open zone stays open when the shown stop has zero cards** (review 12 Q1, recommended), within the same game, viewer and branch; stepping forward restores its rows. Alternative: close every dialog on a revision change, which loses valid open zones and misses distinct boards sharing a revision (Learn `after:60`). The dialog predates this branch but feeds the inspection path changed here, so it is fixed in pass 15.
38. **A spell label titles the preview when the exact card join fails** (review 12 Q2, recommended); object-specific text and ids stay absent. Alternative: guess the card by order, which attaches another object's state.

## Realign after concept review 13 (2026-12-02)

39. **An empty open-zone list says "No cards visible at this stop"** (review 13 Q1, recommended); the plate keeps the public count. Alternative: a count-aware message inside the dialog, which makes both surfaces read the zone total.

## Card performance check (2026-12-02)

40. Used the merge base with local main (`b593967e8`) for the release comparison. Its Git tree is identical to the merge base with origin/main (`4433cd324`).

## Compress (2026-12-02)

41. The two earlier `lf compress:` commits entered through the MTG-588 merge. Used the MTG-612 diff against its merge base with main for this first pass on the token changes.

## Ship review (2026-12-02)

42. Kept the published implementation. The last pass corrected the empty visible-zone message and the published revision still passes the Dwarven Reinforcements witness. Grouped deck counts, exact faces and transport retry in MTG-653, and the continuation race and keyboard history navigation in MTG-654. Added Cityscape Leveler as an ordinary cast-trigger witness to MTG-625, which already owns trigger event provenance. Dropped additional standalone CR 111 tests given the derived-name witness, Boo's type-change test and directed name-predicate probes. The choices on the ship-review page concern the follow-ups. Nobody participated in this headless decision.
43. CI found three fixtures with old names. Updated Sanar's battlefield assertion to Treasure Token and the synthetic deck import and training-corpus fixtures to Ally Token, following the native deck import tests. Both old and current token labels are rejected from decklists. The current label exercises the existing unsupported-token diagnostic. All three targeted reruns passed.
