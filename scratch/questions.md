# MTG-577 open choices (Slice 1)

- Day/night lives on `TurnState::day_night` (with `previous_turn_spells`),
  not a new `GameState` field: the turn state is already hashed, cloned and
  walked, and the count is recorded only once it is day or night, so games
  without daybound keep their canonical hashes. Reversible.
- No `GameEvent::DayNightChanged`: nothing reads one yet. Slice 2's
  `PermanentTransformed` is the first event day/night needs; add the change
  event with a consumer (history line, Academy delta) if one appears.
- "Enters transformed at night" is decided at commit (`EntryFace::Front` arm
  of `commit_zone_move`), not in `zone_move_proposal`: entry replacements see
  the front face. No VOW card has an entry replacement that reads the face.
- A daybound/nightbound permanent entering while it is neither sets day/night
  at entry only; gaining daybound later while neither (copy/grant) does not.
  No installed card does that.
- Volatile Arsonist deals its damage as three sequential target clauses (Way
  of the Warlord precedent), not one simultaneous damage event.
- `DayNight` serializes as `Day`/`Night` (learning tokens, rules JSON); the
  observation/Python wire name is lowercase via `DayNight::name`.
- VOW has no set ledger under `.lf/wave/coverage/research/standard-2026-11/sets/`
  (not a Standard set); none written.
