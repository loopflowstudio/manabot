# Open questions & assumptions (MTG-665)

Reversible choices taken headless after the concept review; each is recorded
in `scratch/plan.md` under "Choices made for review".

1. Per-game JSON shrinks to an `index.json` entry; the Arena log is the record
   (brief said "structured JSON"). Alternative: full turns/boards JSON.
2. Selected logs (opponent names replaced) are published to the artifact store
   under `experiments/data/17lands_pro_games/`. Alternative: local only.
3. If MTG-666's reader is not on `main` when Pass 3 starts, stack on its branch
   with `lf sync MTG-666`. Alternatives: wait, or a private reducer (rejected).
4. `nlaframboise` (17Lands/Bluesky spelling) is the intended player.
5. Academy import, card faces and the reducer belong to MTG-666; Arena-log
   framing and `cards.json` to MTG-539. This Task writes neither.
6. MTG-666 documents parent-directory `cards.json` lookup. Keep one corpus
   card table above the player folders and verify lookup in the playback pass.
7. Pass 1 puts the fixture and tests in `tests/eval/seventeenlands/`, under the
   existing evaluation CI root.
8. Pass 2 keeps the original scope of published links. `sources` holds
   public histories with live account attribution, and `linked_games`
   holds first-party event or game shares with live replay availability.
   Alex's two draft/deck shares supply games, but neither link endorses an
   individual game as a ranking label.
9. Pass 3 samples only the first history page. It reads up to four Cube and
   four other Limited events per history, then up to twelve replays per format
   group per player. The bounded sample retains Cube and keeps requests modest.
10. Reusing an output directory replaces indexed games and their generated
    files after the next selection's card metadata is ready.
11. The MTG-666 sync keeps this Task's plan, questions, and tour as the
    working notes. Playback details that affect gathering are recorded in
    the plan, and gather calls the reader's renamed `read_arena_games` entry
    point.
12. The optional local file adds histories by player slug. Keep its output
    under `.runs/seventeenlands/private-out` and publish the public-catalog run.
13. Use art from an exact-name Scryfall printing when the Arena print ID
    resolves only through the 17Lands or bundled card table.
14. After-Pass-4 review Q1: one `shares` list per player (recommended a).
15. Review Q2 (person's call, for ship-review): keep the README's
    local-only subscriber-history practice, now via a gitignored `--sources`
    catalog. Alternative: public links only.
16. Review Q3: the shared viewer-position Task is recorded under Deferred
    findings for ship-review to file after MTG-666 lands.
17. After-Pass-5 review Q2: rename index rows' `source` to `share` in the
    Pass 6 republish (recommended a). Q1 (subscriber histories) remains #15;
    Q3 (viewer-position Task) remains #16.
18. Keep each measured candidate's Arena log through its player's ranking.
    Only selected logs survive into export. This uses more memory per player
    and lets the transcript and log come from the exact recording measured.
19. Rebuild the review branch on the current MTG-666 base with a commit for the
    product changes and a commit for the review notes. Preserve the original
    branch tip through a local-only recovery reference.
