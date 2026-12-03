# Open questions & headless assumptions (MTG-539)

Concept-review questions (`scratch/concept-review.html`), answered headless with the recommended option; ship-review can reverse:

1. Transcript record: observed states authoritative, plays as narration (not events + required checkpoints).
2. Known card without Arena id: corpus-local negative id in one card table (not `grpId: 0` + `name`). Hard to change once MTG-665/666 read logs.
3. Arena-log writer: this Task lands the state record + writer in managym and routes `export_arena.py` through it; MTG-666 adds the reader (not three writers).
4. Fifty-game transcription waits until Pass 1's game is watched in Academy.
5. Target ~5 per player, shared head-to-head games count for both; no separate ≥ 50 distinct target.

Earlier assumptions still standing:

- Corpus at `content/pro_games/`; compiled Arena logs are build output under `.runs/pro-games/`, not committed.
- Decklists from MTGTop8; `magic.gg`, `melee.gg`, `mtggoldfish.com` cited only. Chatter from Arctic Shift + `yt-dlp` comments; no commenter usernames committed.
- Unstacking PR #669 from MTG-535 (`lf sync main`) is left to ship-review.

The sync applied the planned prototype cleanup because its remaining callers
depended on the conflicted tactics APIs. The QA pages and reading order from
MTG-535 replaced the prototype's copies.

The initial pilot used reviewed `--observations` input. Keep the paid whole-chapter
draft in the cache as evidence of its coverage gap. Both decklists are
registered lists. Academy's card table and visible zones suffice for Watch, so
the GRE ConnectResp carries the primary list only. Event date plus VOD seconds
anchors timestamps; the clock is a VOD offset rather than the venue time.

Keep unsegmented match VODs in the catalog and admit game IDs when a range is
known. The selection is a queue for broadcast review. Use exact registered
lists from MTGTop8 where available and link official reference lists for
Draft or older events.

The bounded extraction benchmark reused the pilot's available keyframes and
stopped shortly after its reviewed finish. The production workflow still
needs source-range review for other games.

Concept review 2 (`095a34009`), answered headless with the recommended option:

6. Remaining games: review three more, one per broadcast style, measure cost, then propose the rest (not all 39 now; not stop at the pilot).
7. Minimum for a game to count: every visible change narrated, cuts as gaps, hidden hands counted.
8. One-shot model draft: deleted; `look` + reviewed `admit` replace `transcribe`.
9. Token appearances: name the token as a play target unless the pilot shows the source-naming rule is needed.

Pass 4 kept explicit token targets. Reviewed tracks declare both player slugs
in seat order and use `target_seat` when the action affects the other player.
`look` uses the first source and includes both requested endpoints. The
migrated named pilot track is cached at
`.runs/pro-games/cache/review/duke-steuer-g5.track.json`.

Pass 5 used Worlds 2017 final Game 2 as the classic sample after checking the
2016 opener. Game 2 shows its first land drop and keeps the original review
queue size when substituted for Game 1 from the same final. Review took
about 5–13 minutes per admitted game with $0 in separate model calls. The
Codex session has no itemized dollar receipt. The next five candidates cover
all six roster players still at zero. [Measurements and candidate games](broadcast-review.md)

Pass 6 used the MTG-666 companion checkout at `b673b27ee`. The classic game's
last two log snapshots differ only in timestamp and log sequence number.
Keep both source snapshots and accept the viewer's single terminal stop for
the unchanged board. [Browser verification](broadcast-review.md#verification)

Concept review 3 (`faa6dac97`), answered headless with the recommended option:

10. Which file is the game: the reviewer's file with card names, committed; ids and decks derived (not integer transcripts plus an export; not tracks committed beside them).
11. Watch with plays in a separate Markdown is enough for this Task; the plays-in-Academy outcome goes under MTG-666 as a deferred finding.
12. Fix the record (findings 1–4) before reviewing the five zero-coverage games.

Pass 7 requires the exact cataloged video source in the reviewed file and
preserves its bytes on admission. The four endings use `how: "concession"`.
An Arena board snapshot can land after the recorded concession because the
video keeps displaying it, so the ending must follow the narrated plays
and stay inside the source range.

Pass 8 uses verified Arena identities for printings absent from Scryfall.
The card table leaves Scryfall metadata absent for those records. The Karlov
final counts two lands whose names the overhead leaves unclear. The readable
headings label the destination position in each interval, allowing snapshots
from both before and after a turn's plays.

Concept review 4 (`e46b7d80b`), answered headless with the recommended option:

13. The record is one timeline of plays (card moves) and looks (what was seen); positions derived. Reverses answer 1. *Passed over:* full positions marked seen/computed; leave as built.
14. Fix findings 2–5 (game-turn numbering, provenance for Scryfall-less cards, catalog owns the range, named Arena result reasons) on the nine games now.
15. Land at nine games; the 30 queued selections become their own Task.

Pass 9 retains the original zone and object ordering in the GRE logs so
the timeline migration can be compared byte for byte. Moves use
`[seat, zone]` addresses and looks can check a count or a card's appearance
without repeating the rest of the position. The five builder conversions
carry forward the earlier review, with specific later looks checked against
cached frames or captions.

Concept review 5 (`5621b604d`), answered headless with the recommended option:

16. Timeline becomes `turn | play | look`; a position after every entry; looks hold only what was seen. *Passed over:* emit per play in `compile` only, keeping empty looks; leave as built.
17. Fix findings 2 (erasure coverage in `report`) and 4 (`Ending.how` literal + one reason table) now; 3 (drop `ZoneLook.index`/`CardMove.index`) with 16.

Pass 11 moved turn markers to already narrated turn actions where those precede
the first look of that turn. The existing look marks the boundary where earlier
plays belong to the previous turn or the transition is off camera. Kaldheim
turn 7 starts at the first confirmed draw at 194s. Watch opens on the first
look with a board, while the play-by-play retains earlier narration. The ending
vocabulary covers the two finishes present in the nine reviewed games.

Concept review 6 (`13f2c437a`), answered headless with the recommended option:

18. Plays carry card state (one name-addressed type shared with look details, optional `nth`); turn entries forget the active seat's taps and all attacks. *Passed over:* forget only; document as built.
19. Read all nine games for moves on the wrong play, fix, and print moves under each play in the Markdown. *Passed over:* fix the two confirmed games; a name-in-text validator.
20. Fix 1–3 on the nine games, then land. *Passed over:* land now and hand the findings to the 30-game Task.

Pass 12 uses one-based `nth` in visible order when a resolved printing has
multiple copies in the addressed zone. An omitted attribute carries forward.
An explicit null clears an optional attribute. Erasure removes the play's
card states alongside its moves and life changes so a play cannot check its
own arrivals.

Concept review 7 (`1dd361722`), answered headless with the recommended option:

21. Build findings 1–4 here, then land (Q1 (a)). *Passed over:* land now and hand them to the 30-game Task.
22. Zone listings name cards only; matched copies keep recorded state (Q2 (a)). *Passed over:* keep both spellings and document the reset.
23. Leave `Play.kind`/`Play.seat` until something reads them (Q3 (a)). *Passed over:* delete both now.

Pass 13 puts the nine attack clears on the first recorded play after
combat. This keeps the attackers visible on the damage step, including plays
that describe the attack and damage together.

## Concept review 8 (headless, Q1 (a))

`CardMove.nth` is required only when the origin's copies of the printing differ in recorded state. Alternatives for ship-review: require it on every duplicate departure; document first-copy and keep the Kaldheim 314 s repaint; defer to the 30-game Task.

## Concept review 9 (headless, Q1 (a), Q2 (a))

The report splits erased plays into seen by a look / needed by a later play / unconfirmed; "seen" is a floor. One copy selector for states and moves: `nth` required only when the copies differ. Alternatives for ship-review: one reworded number; keep the stricter state rule; defer both to the 30-game Task.

## Compression after Pass 15

Used the nine compiled logs and the full Pass 15 report as the byte-level
baseline for simplifying timeline processing. All ten players are represented
in those nine games. The other 30 selections remain in the transcription queue.
