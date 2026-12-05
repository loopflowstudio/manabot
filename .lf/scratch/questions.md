# MTG-228 decisions

- Keep the six cases under their respective CR 400 and CR 603 filters. Unsummon and Honest Work use independent scenarios. Banisher Priest forks at the pending return because both resolution orders need the same exiled object.
- Use direct zone moves for the graveyard round trip and for the Forest after it is replayed. The latter is a plain land. Unsummon itself and the land play use the normal actions.
- Cast Honest Work and Banisher Priest from seat 1 on its main phase. Both require an opposing creature.
- Check exact appearances with the zone manager when a second move would invalidate the assertion. The test helper `zone_of` follows the physical card across moves.

- Keep the root decisions scoped to MTG-228 in this sync. MTG-227 and MTG-740 notes remain in the incoming main revision `617131ca72`.

- Keep the root plan, decisions, review pages, and tour scoped to MTG-228. The MTG-764 versions remain in main at `53d535a912`, and its code and shared QA notes merge unchanged.
