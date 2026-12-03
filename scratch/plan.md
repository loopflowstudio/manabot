# MTG-539 — Premiere On-Camera Pro Games: Catalog, Transcripts, Arena Logs

## Verbatim direction (Jack Heart, 2026-12-02; full text in `scratch/review-notes.md`)

> Lets identify the 10 best players of the last ten years: … then lets try to find all the premiere games they've played on camera and see if we can at least start with just getting a full game transcription of at least ~5 games a piece, trying to identify chatter on the internet about which games were particularly interesting dont worry about turning into puzzles yet.

> i like arne and eli over  yuta and paulo

> i would say its a success if we can [1] turn those games (17l + top player transcirpts) into arena game logs and [2] watch those games in academy, even independent of whether the engine can replay them

> i want to prove out the pipeline and make sure we can look at these games befoer we try to craft it into a full eval actually

Roster (2016–2026): Jean-Emmanuel Depraz (JED), Nathan Steuer, Javier Domínguez, Seth Manfield, Stefan Schütz, Simon Nielsen, Ken Yukuhiro, Reid Duke, Arne Huschenbeth, Eli Kassis.

Siblings: **MTG-665** (17Lands games from known Limited/Cube players → Arena logs; in kickoff) and **MTG-666** (watch Arena logs in Academy without engine replay; in concept-review). Stack parent **MTG-535** (graph at end).

## Outcome

1. `content/pro_games/catalog.json`: events → matches → games for all 10 players' premiere on-camera appearances, each game with its watch `sources` (video, start_s, end_s) and decklist links.
2. Chatter items on matches (permalink, short quote, what it is about, engagement figures; no commenter usernames) and a `selected` list of games with a one-line reason each. No computed interest score.
3. Transcripts for ~5 selected games per player (`content/pro_games/transcripts/<game_id>.json`) plus committed readable play-by-play (`readable/<game_id>.md`) and `INDEX.md`.
4. Each transcript compiles to an MTG Arena GRE log that Academy (MTG-666) can watch, independent of managym card support.
5. PR #669's rejected 17Lands lethal-cut prototype removed; shared `manabot/tactics/` edits reverted to MTG-535.

## Concept decisions (from `scratch/concept-review.html`, adopted headless; marked for ship-review)

Each was the review's recommendation; the alternative is named so ship-review can reverse it.

1. **Observed states are the transcript's record.** `GameTranscript.states[]` (one per look: `at_s`, frame ref, turn, step, life, zones → objects; unseen cards counted, never invented) with `plays[]` between states (`after_state`, kind, card, targets, text, `evidence: frame | caption | both | inferred`). A camera cut is two states with a marked gap and no plays. The validator checks that every difference between neighbouring states is explained by a play or a gap — no card rules. Object identity across states is the one derived fact, in one named function that flags ambiguous matches. *Passed over:* events authoritative with required per-turn board checkpoints (keeps two representations and an unnamed rules replay). Most expensive to reverse after Pass 3, so settled before any transcription.
2. **Evidence replaces `visibility × confidence`.** A play has `evidence`; an unseen card is an unknown object counted in its zone. Uncertainty notes stay in the transcript, keyed by state number, never in fake chat messages.
3. **Card identity: one corpus card table keyed by the id in the log.** Arena printings use their Arena id (Scryfall `game:arena` search fallback, see probes); known cards without an Arena printing get a stable corpus-local negative id recorded in `cards.json`; an absent object is the only meaning of "unknown". *Passed over:* `grpId: 0` plus a `name` field (two identity paths, a third meaning of zero). Hard to change once siblings read logs — tell MTG-665/666 with the first log.
4. **Game id from the domain:** `<event>/<round>/<player-a>-<player-b>/g<n>` (e.g. `pt-phyrexia-2023/qf/duke-steuer/g5`), with `sources: [video, start_s, end_s]`. Day streams and re-uploads map to one game.
5. **One Arena-log format, owned by managym.** A typed state record, a writer and a reader in managym (Academy cannot import manabot). `manabot.pro_games` builds states and calls the writer; `managym/export_arena.py` (296 lines; same `[UnityCrossThreadLogger]` framing) becomes a caller of it in this change. State time goes in the native log-line timestamp (event date + VOD offset), not `UIMessage`/`onChat`. MTG-666 adds/uses the reader. *Passed over:* MTG-666 owns both (this Task waits); three writers.
6. **Coverage is a report, not validity.** `validate` checks what is present is correct; `report` counts games per player and the distinct total. Target is ~5 per player; a head-to-head game counts for both players. The added "≥ 50 distinct games" target is dropped.
7. **Arena logs are build output.** Compile to a directory (gitignored under `.runs/pro-games/`), publish through the artifact store if Academy wants files; a test compiles every committed transcript. Readable Markdown is committed. Review estimate: ~1–2 MB per log; Pass 1 measures it.
8. **Corpus path `content/pro_games/`** (passed over gitignored `experiments/data/` and the wheel-bloating `manabot/pro_games/data/`). Reversible.
9. **Stack:** keep PR #669 on MTG-535 with zero `manabot/tactics/` diff; `lf sync main` is a one-command option at ship-review.

## Probes already run (2026-12-02; do not re-probe)

- VODs: official channel is **Play MTG** (`UCi-qnGn71s174-ipyy4GvKA`, 1,463 videos, `yt-dlp --flat-playlist` ~20 s); 2016–2019 events live on `@mtg` playlists. `--dump-single-json` gives game chapters (e.g. `eFBR-fFpV5g` has Game 1..5), views, comment counts and `automatic_captions.en`. Comments: `--write-comments --write-info-json --extractor-args "youtube:max_comments=50,all,0,0"`, read the `.info.json` (ignore the `deno` warning).
- Keyframes: `yt-dlp -f "bestvideo[height<=720]/best[height<=720]" -g` then `ffmpeg -ss <t> -i <url> -frames:v 1 -q:v 2` gives one 720p JPEG in 1–2 s; never hardcode format ids.
- Vision: `claude -p --model sonnet --output-format json --tools "Read" --strict-mcp-config --setting-sources "" --no-session-persistence --add-dir <frame_dir>` (prompt on stdin) read both players' names, life and full hands from a PT Phyrexia tabletop-overlay frame. Boards from an overhead camera across a whole game are **not** yet proven.
- Decklists: `mtgtop8.com` search POST (`player=…&compet_check[P]=1`) and `/mtgo?d=<id>` give plain-text 75s. `magic.gg` pages are client-rendered (cite only). `melee.gg`, `mtggoldfish.com` download and direct `reddit.com` return 403 — cite only, never bypass.
- Chatter: Arctic Shift (`arctic-shift.photon-reddit.com/api/posts/search`, `/api/comments/search`) returns `r/spikes`/`r/magicTCG` JSON.
- Scryfall `/cards/named?exact=` can return a printing without `arena_id`; `/cards/search?q=!"<name>"+game:arena` resolves it (Indomitable Creativity → 90723).
- Existing: `managym/export_arena.py`, `docs/arena-export.md`, pinned parser `tests/fixtures/seventeenlands/mtga_follower.py` via `tests/eval/arena_log_harness.py` (documented as checking a subset, not general Arena conformance).

## Module shape (`manabot/pro_games/`, Torch-free, unpublished, no `__all__`)

`schema.py` holds the catalog, card table, and `GameTrack` / `GameTranscript` records. `sources.py` caches HTTP, captions and keyframes for `look`. `admit.py` resolves named cards and writes the validated transcript and the Markdown from `readable.py`. `identity.py` matches copies between states, `validate.py` checks the corpus and its narrated changes, and `compile.py` projects states through `managym.arena_log`. `__main__.py` exposes `look`, `admit`, `compile`, `validate`, and `report`.

## Passes

### Pass 1 — Complete: shared writer `cf89b6322`; reviewed Duke–Steuer G5 committed and watched `5b844c54a`.

### Pass 2 — Complete: initial 61-match catalog, 136 game ranges, 49 discussion items and 39 selections across all ten players in `077d58afb`.

### Pass 3 — Extraction benchmark complete `7c2166cd1`: bounded and one-shot model drafts both fail the gate ([evidence](extraction-benchmark.md)); no candidate rows entered the corpus.

### Pass 4 — Complete in `79dc5925b`: reviewed `look` / `admit`, state-derived validation, explicit seats and shared GRE zone IDs.

The re-admitted Duke–Steuer G5 has 26 states and 58 plays. Six intervals needed structured references to the cards already named in the narration, including explicit Shark and Treasure targets. The 105,636-byte log is byte-identical to Pass 1 and passed the pinned parser. Twenty focused tests passed, including native exports and the Torch-free check. The public API matched its snapshot. The MTG-666 checkout read all 26 states and resolved their card objects with the migrated sidecar. MTG-665 received the writer and raw-envelope guidance.

### Pass 5 — Complete in `db9ffe940`: three broadcasts (Arena, modern tabletop, classic) admitted in ~5–13 min each, $0 in separate model calls. [Measurements and queue](broadcast-review.md)

### Pass 6 — Complete in `4fbf964c8`: Academy Watch (MTG-666 at `b673b27ee`) verified all three new logs with the sidecar. [Browser results](broadcast-review.md#verification)

### Concept review 3 (`faa6dac97`, `scratch/concept-review.html`) — adopted headless, marked for ship-review

Q1 (a), Q2 (a), Q3 (a), the review's recommendations:

1. **The committed transcript is the game the reviewer wrote.** Card names as written, not ids; the `[CardId]` type parameter, the id-rewriting half of `transcript_from_track` (`admit.py:51-87`), `GameTranscript.game_id` (the path is the id) and the per-transcript deck copies go. Each registered list is stored once under the corpus, keyed by its link. `admit <game> [file]` validates, extends `cards.json`, writes the transcript (when given a file), the Markdown and the index; with no file it re-checks the committed game in place. `compile` maps names → ids through `cards.json`. *Passed over:* committing tracks beside transcripts (two records, an equality test) and an export back to tracks (a round trip).
2. **A card reference may be a name or a Scryfall `set/number`** (e.g. `tfra/4`). `cards.json` allows two entries sharing a name; a bare name matching two entries is an admission error listing both (`cards.py:117-140` today maps a name to its first identity forever). *Passed over:* per-game alias maps.
3. **Delete the `turn` play kind and its check** (`validate.py:166-167`); `Observation.turn`/`active_seat` are the record (45 of 282 plays are restatements). An extra turn shows as the same `active_seat` twice.
4. **The ending is its own record** beside `result`/`winner_seat`: `at_s`, how, text, evidence. The compiler passes the reason to the writer (all four logs say `"WinningReason": null` today); the classic game's repeated terminal state goes. Lethal on camera stays an ordinary damage play that the ending names.

## Next passes

### Pass 7 — Make the committed transcript the reviewed record (findings 1–4)

Deliver: the schema, `admit`, `validate`, `compile`, `readable` and docs changes above; the four games re-admitted from their cached tracks (`.runs/pro-games/cache/review/{duke-steuer-g5,MqZT1s-tyuQ,EbJLZGhmmNQ,y-qJV5NtaUc}.track.json`, still present 2026-12-02) into named committed transcripts.
Order the proof: first convert to names with ids unchanged and show all four compiled logs byte-identical to the current build; then apply the ending record and show the only log differences are `WinningReason` and the classic game's dropped duplicate snapshot. Tests: a fix-in-place round trip (edit committed transcript → `admit <game>` → outputs rewritten); an unexplained change rejected with nothing written; an ambiguous token name rejected listing both printings, and `set/number` resolving it. Pinned parser and `scripts/public_api.py check` clean; update the pro-games doc for the new `admit` form.
Teaches: whether one record holds for every game before the queue grows.

### Pass 8 — Review the five games covering the six roster players at zero

Karlov QF Depraz–Manfield G4, Karlov final Manfield–Nielsen G4, Final Fantasy final Robb–Yukuhiro G1, Worlds 2026 SF Drake–Schütz G4, Neon Dynasty upper QF Davis–Kassis G1. Confirm source ranges first; write named transcripts directly; compile, pinned parser, open each in Academy History. Teaches: whether the 5–13 min/game rate holds; leaves every player with ≥ 1 game and the measured cost for ship-review to schedule the remaining ~30 selections (≈ 3–8 h).

## Done when

- Catalog covers all 10 players with sources, decklists, chatter and a reasoned selection.
- ~5 transcribed games per player with readable Markdown; each compiles through the managym writer to a log the pinned parser accepts and Academy (MTG-666) plays.
- Prototype removed, `manabot/tactics/` matches MTG-535, `manabot.pro_games` Torch-free and off `PUBLIC_MODULES`; `uv run python scripts/public_api.py check` clean.

## Deferred findings

- **Academy shows a pro game's plays between positions and opens it from one choice** (concept-review 3 finding 5; Q2 (a)): Watch shows one position per ~3.7 plays (Kaldheim G1: 17 positions, 90 plays); narration, gaps and VOD links live only in the Markdown, and opening takes two file choices (log + `cards.json`). Would take `compile` writing the game's own cards and its plays keyed by state number beside each log, and the MTG-666 reader showing that file. File under MTG-666 at ship-review. *Passed over:* reviewers recording a position after every play (3–4× review time).

- **Exhaustive appearance index for the ten players** (concept-review finding 6): a per-player, per-event record of which day feeds were searched (Arena Championship 10/13 day feeds and older unindexed day streams are unconfirmed). Needed for "all the premiere games they've played on camera"; a separate Task once the review cost is known.

- **Academy reader for real Arena logs** (state diffs, one viewer, hidden opponent hand): MTG-666's work. Build it against a real 17Lands log first so the reader is not shaped by this corpus's full-state, both-hands dialect.
- **Transcription accuracy across broadcast styles**: a hand-checked set beyond Pass 1's one game. A Task once the corpus is used for evaluation.

## Open choices for ship-review

Concept-review 2 (`095a34009`) questions taken headless: Q1 (a) three-style measurement before scaling; Q2 (a) every visible change narrated; Q3 (a) delete the one-shot model draft — *passed over* keeping it as a cache-only `draft` command, since its only measured output was rejected and a reviewer can use any model on `look` output.

Decisions 1, 3, 5 above are the ones that are expensive to reverse once siblings consume logs; all were taken as the review recommended. Spend: transcription via `claude -p` is this Task's real cost — Pass 1 states the per-game figure; it is not "$0".

## Pass 1 evidence

- The reviewed game covers 12 turns in 26 states and 58 plays. The evidence
  entries mark 32 plays supported by both frames and captions, 24 by frames,
  and two inferences. Validation found zero unexplained transitions and three
  indistinguishable copy joins, all reported. Opening hands show Duke's seven
  and Steuer's five. The finish is a concession at 20–19 after the Wurm and
  Shark attack. The hypothetical Dromoka block and lethal calculation stay in
  the narration. The MTGTop8 60+15 lists for both players are registered lists.
- The 105,636-byte log passed the pinned parser with two viewer seats. The
  primary registered deck is in `ConnectResp`. The transcript holds both lists.
  The prototype was removed in the sync onto MTG-535 at `338a84b70`. The tactics
  tree matches that base. The existing engine export cases, corpus checks,
  Torch-free import, and public API check passed.
- The visual check opened the log from the MTG-666 companion checkout with the
  sidecar, stepped through the 26 positions and compared the opening and finish
  with the video. The final board showed two Lotus Fields, Dromoka, the 1/1
  Shark, Xenagos and the 30/30 attacking Wurm. The browser reported no page
  errors. At the time Academy displayed omitted library counts as zero. The
  Pass 6 build leaves them blank. The raw log omits those unknown counts.
  MTG-665 has `format_line` and its timestamp convention.
- Two Sonnet calls cost $0.4081 at the CLI's reported rates. The $0.0741
  five-frame probe largely read the overlays and identified only the labeled
  Lotus Field on the final tabletop frame. The $0.3341 whole-chapter draft
  returned 11 states and four plays in 108 seconds. Two play placements failed
  admission. It missed most turns and confused the final concession with
  damage. This is the automation failure to address before Pass 3, and the
  observed cost covers the pilot probes rather than a per-game production rate.
