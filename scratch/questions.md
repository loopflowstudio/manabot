# Open questions (MTG-666)

Defaults taken headlessly on 2026-12-02 from scratch/concept-review.html; each is reversible before ship.

1. How does a person supply `cards.json` for a log with corpus-local negative ids?
   Taken: found beside/above the log, plus `--cards`; History accepts both files
   in one selection or through an optional second field for a different folder.
   Alternatives: import the table once into Academy; log carries its own cards (reverses the MTG-539 steer).
2. Real fixture source (repo is public; a real log carries screen names and account ids).
   Taken: two games cut from this machine's Player.log. The cut retains only GRE board and result fields, with match IDs replaced.
   Alternatives: wait for MTG-665's 17Lands log; use the local log only for development and commit only MTG-539/export_arena fixtures.
3. MTG-539's typed state record: taken — build on plain dicts now, `lf sync` once it lands on main.
4. Will Academy ever take log uploads from anyone but the person running it? Assumed no; if yes, the dropped hardening (finding 7) returns.
5. Bottom seat of a broadcast (both-hands) log: defaults to seat 1.
6. Reopening a log with different card rows used by that game gets a separate
   recording id. Unused rows can grow without changing it. The local face
   table uses the latest import for non-engine names.
7. History keeps a multi-game log in the browser until a game is chosen.
   Opening the selection sends the log again, so listing games creates no
   recording and the server has no pending upload to clean up.
8. Imported log players are stored as kind `human` (as-built review finding 1).
   Alternative: a new `recorded` kind, which needs a players-table rebuild that
   older builds cannot open. 17Lands' "Opponent" and Arena's Sparky also read Human.
9. Merging `arena_log_reader.py` with MTG-539's `arena_log.py` and settling
   `ArenaLogGame`/`ArenaGame` names: whichever Task lands second.
   MTG-665's `tests/eval/seventeenlands/test_seventeenlands_gather.py` should
   switch its `state_messages` import to `read_arena_games` on sync.
10. Format rule for zones (after-Pass-4 review Q1). Taken: no zone row means
    not recorded; a row always means a known size, so a writer with an unknown
    count omits the row. Alternatives: explicit marker on the row; MTG-539
    writes inferred counts. Affects MTG-539's `object_count: None`.
