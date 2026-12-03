# MTG-580 questions

- Slice 1: Skull Skaab creates `token.zombie` (plain 2/2 black Zombie, Oracle has no decayed). Assumed either existing 2/2 black Zombie token key is acceptable; `token.zombie` chosen.
- Slice 1: no VOW set ledger exists under `.lf/wave/coverage/research/`; none created (VOW is off-Standard, tracked by MTG-576).
- Slice 1: exploit text description prefixes "Exploit: " to the sacrifice instruction; change if Academy copy wants reminder text only.
- Slice 5: Doomed Dissenter, Dying to Serve and Headless Rider create `token.zombie` (same as Skull Skaab), not `token.zombie_2_2_b`; the two keys are identical 2/2 black Zombies.
- Slice 5: Wedding Security's test uses a real `token.blood` (now on this branch from the VOW Blood merge) instead of a subtype-granted stand-in.
- Slice 5: Wretched Throng's "you may search" is a two-mode Modal (search / decline) like Micromancer; declining doesn't shuffle.
- Realign 1: review finding 1 names the merged countering verb `Effect::Counter` (over keeping `CounterStackObject`); reversible until shipped, marked for ship-review in the plan.
- Realign 1: review finding 4 (TargetSpec reshape) needs a declared pinned-pilot break — left for a person to file as a Task.
- Sync with state-trigger capture uses main's Academy fixtures as the replay input because both sides have identical authored setups and Commands. The `vow-training-exploit` conformance receipts bind the combined catalog.
- Card performance fixtures use charge counters to keep otherwise equivalent sacrifice and payment choices distinct. S6 uses an attacking six-counter Pummeler blocked by N Ogres under two Gratuitous Violences, the legal many-to-one combat shape. S5 uses two Necrodualities, so each nontoken cast adds one original and two copies.
- Slice 8 assumes training eligibility can be derived while matching one declaration and discarded when matching ends. This keeps the event and replay formats intact.
- Compress keeps Hiveheart Shaman's captured exclusions in alphabetical order so the stored selection has the same representation when controlled lands enter in a different order.
