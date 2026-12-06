# Open questions & headless assumptions

1. **Pin `"fin"` in `CLOSED_SETS` now, or wait until FIN 4–7 land?**
   - **Assumption taken (changed by concept review, 2026-12-06):** pin both `("hob", 553)` and `("fin", <live count, 615 at the probe>)`.
   - **Why:** the gate checks that every *built* card printed in a set is audited; it has no notion of a fully built set, and FIN 1–3 meets it after this Task. `card-implement` and `card-review` already make each card batch classify its own cards' rulings, so the pin turns that prose into CI. Without it, `MTG-714` (checkout predates the ledger; its plan covers only `mechanic_rulings.jsonl`) can merge ~51 unaudited cards that no Task owns, and `MTG-710` inherits a failing `--set fin` census.
   - **Cost:** `MTG-714`, `MTG-710`, `MTG-715` and `MTG-713` must each audit their cards' Oracle rulings and bump the count before merging. `MTG-714` meets this on its next sync with main.
   - **Fallback:** if a FIN batch merges unaudited cards before this Task's final sync, leave `fin` unpinned and report the owed cards instead of absorbing them.
   - **Reversible:** delete the `("fin", …)` entry; then file a "Close Oracle rulings for FIN 4–7" Task, since `795ee9` does not name FIN.

2. **How do the FIN face rulings apply to Fang and Vanille?** Keep the shared ruling classification on both cards, as Oracle attaches that conditional advice to them too. The broader witness checks that neither has a transforming back face and that each uses its own front characteristics until meld. Ragnarok remains covered by the separate meld witnesses. Treat Hades' graveyard replacement as an actual move to exile, not an exception to front-face restoration.

3. **Can the Gandalf, Party Guest example be played as printed?** That card is not built. Use Burglar's Plot with a fixture permission that checks the same type and mana-value ceiling, proving both sides of the ceiling and both free and alternate mana costs. Use a separate exact grant on an opponent-owned card already in exile to set up a different owner and caster. This isolates the Adventure's own exile grant when the card returns as a new object.

4. **Does an Orc-subtype fixture establish Amass Orcs?** Use it only as evidence that amassing Goblins adds Goblin without removing Orc. Neither an Orc Army token nor a card that amasses Orcs is cataloged, so classify that release note as `needs: amass-orcs` in both ledgers without expanding the catalog in this Task.

5. **Which test should cite the Uneasy Partings ordering ruling?** Use the joint FIN Ragnarok departure witness for both the HOB card ruling and the FIN meld ruling. It can share the meld setup for a lethal-damage branch and the real Uneasy Partings branch, while the HOB witness checks the cost and position of a single target.

6. **Which cards witness the linked-exile examples?** Use the built Roads Go Ever, Ever On for Gogo's source link instead of the unbuilt Clive's Hideaway. That proves both cards remain linked, not the example's free casts. For the sum, give Ori a fixture exile-and-read pair and run the real Bifur and Wizard's Staff separately so neither can hide a failure in the other.

7. **Which witnesses cover copied entry and flicker state?** Use the real Ardyn and Sin with Zegana for the enters-with counters and the separately stacked draw, and Quirion Elves for the pre-entry color choice. Use the same Ogre with an Aura, Equipment, a counter, and Overrun's temporary trample for all three HOB effects. Gone Fishing returns it during combat, Elrond exiles it during combat before its delayed return, and Roll-Roll-Roll-Roll exiles it during the main phase.

8. **Which exile witness should the three identical rows cite?** Use Brynhildr for the shared engine rules because its test checks mana, the stack, the step, and land plays remaining. The separate real Hunter and Great Goblin test checks that both grant a land play on your own turn but not on the opponent's.

9. **What witnesses the acquired pair and back-face returns?** Keep Viridian Joiner's real mana activation for the self-reference, then give its graveyard object a fixture pair because no built Elf has both linked exile abilities. Activate the pair through Thranduil before and after ability loss. Use a fixture spell for copying Bard's Ogre spell and for the direct back-face moves, keeping all affected cards' printed abilities intact. Esper Maduin's return must finish both the fixture's enters-tapped replacement and the Saga lore replacement before checking its zone.

10. **How far do the FIN turn-order examples extend?** Use both active seats for Hecteyes and Malboro, both chapter triggers for Braska's Final Aeon, and real choices plus cross-player death observation for Zodiark. Kefka and the named discard cards have only one opponent in the supported two-player game. These witnesses cover the two-player parts of the mixed rulings and make no claim about a multiplayer runner.

11. **What should witness copied announcement versus a fresh choice?** Use a fixture Ogre ability that pays {X} and sacrifices itself to divide damage or counters, with a matching activation watcher that really draws once. Use real Bifur and Wizard's Staff separately with a modal trigger on Ori that asks for payment on resolution. For Cerberus, use Rolling Thunder, Divination, and The Eagles Are Coming! so the spell copy tests exercise actual X, absence of targets, and retained kicker without editing those definitions. Leave the mixed Gift ruling open until a witness covers both spell and permanent copies.
