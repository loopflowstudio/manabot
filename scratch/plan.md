# MTG-539 — Premiere On-Camera Pro Games: Catalog, Transcripts, Arena Logs

## Verbatim direction (Jack Heart, 2026-12-02; full text in `scratch/review-notes.md`)

> Lets identify the 10 best players of the last ten years: … then lets try to find all the premiere games they've played on camera and see if we can at least start with just getting a full game transcription of at least ~5 games a piece, trying to identify chatter on the internet about which games were particularly interesting dont worry about turning into puzzles yet.

> i like arne and eli over  yuta and paulo

> i would say its a success if we can [1] turn those games (17l + top player transcirpts) into arena game logs and [2] watch those games in academy, even independent of whether the engine can replay them

> i want to prove out the pipeline and make sure we can look at these games befoer we try to craft it into a full eval actually

Roster (2016–2026): Jean-Emmanuel Depraz (JED), Nathan Steuer, Javier Domínguez, Seth Manfield, Stefan Schütz, Simon Nielsen, Ken Yukuhiro, Reid Duke, Arne Huschenbeth, Eli Kassis.

Siblings: **MTG-665** (17Lands games from known Limited/Cube players → Arena logs; in kickoff) and **MTG-666** (watch Arena logs in Academy without engine replay; in concept-review). Stack parent **MTG-535** (graph at end).

## Outcome

1. `content/pro_games/catalog.json`: events → matches → games for all 10 players' premiere on-camera appearances, each game with its watch `sources` (video, start_s, end_s), decklist links, and an event searched but without a VOD recorded as such.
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

`schema.py` (roster, catalog, card table, `GameTranscript` with states/plays), `sources.py` (cached paced HTTP, `yt-dlp`, `ffmpeg`; cache under gitignored `.runs/pro-games/cache/`), `cards.py`, `catalog.py`, `chatter.py`, `transcribe.py` (captions + keyframes → states, then plays; one bounded refinement on flagged gaps), `identity.py` (object matching across states), `compile.py` (states → managym Arena-log states; readable Markdown; INDEX), `validate.py`, `__main__.py` (`catalog`, `transcribe`, `compile`, `validate`, `report`). Add `manabot.pro_games.__main__` to the Torch-free set in `tests/test_package_boundaries.py`. Subprocesses use argument lists; prompts treat captions/frames/comments as data.

## Passes

### Pass 1 — Complete: shared writer `cf89b6322`; reviewed Duke–Steuer G5 committed and watched `5b844c54a`.

### Pass 2 — Complete: initial 61-match catalog, 136 game ranges, 49 discussion items and 39 selections across all ten players in `077d58afb`.

### Pass 3 — Extraction benchmark complete `7c2166cd1`: bounded and one-shot model drafts both fail the gate ([evidence](extraction-benchmark.md)); no candidate rows entered the corpus.

### Pass 4 — Corpus concepts as built (from the fresh `scratch/concept-review.html` at `095a34009`; next)
One batch, all recommended "fix here":
1. **Split `transcribe` into `look` and `admit`.** `look <game> [--from s --to s --every n]` caches frames + captions for a range and prints paths (no model, no corpus write). `admit <game> track.json` is `transcript_from_track` on a reviewed `GameTrack`. Delete `extract`, its prompt, `--selected` and the budget flag (~65 lines). `content/pro_games/transcripts/` holds reviewed games only; no `reviewed` field. Today `transcribe --selected` would overwrite the pilot (`__main__.py:40-57`, `transcribe.py:153-165`). Move `bounded_probe.py`/`refine_probe.py` ideas nowhere: a model draft is the reviewer's own cache file. Rewrite `docs/pro-games.md`, which still presents the model draft as the way to transcribe.
2. **Validator reads the game, not the play's own bookkeeping.** Delete `Play.zones`, `Play.life`, `ZoneChange`. Compute each interval's difference from the two states; every card that entered or left a visible zone must be some play's `card` or a `targets` entry in that interval; a count or life change for a seat needs a play by or against that seat; tap-only changes need none. Unseen draws are covered by a draw play for the seat. Tokens (pilot's Shark, Treasures): name the token as a target, or relax to "a play in the interval names its source" — let the pilot decide; re-admit the pilot track under the new schema.
3. **Seat order on the transcript.** `GameTranscript.players: [slug, slug]` in seat order, checked against the match; `compile.py:45-47` reads it instead of catalog order.
4. **Arena format owns zone ids and GRE vocabulary.** `ArenaZone` holds its objects and `managym.arena_log.write_log` assigns zone ids (drop `seat*10+n` in `compile.py` and `(seat−1)*10+n` in `export_arena.py`); move the `Phase_*`/`Step_*` literals from `manabot.pro_games.schema` into `managym.arena_log`. Tell MTG-665 (about to be the third caller).
5. **Card path duplicates.** Drop `Card.arena_id` (the table key is the id) and its sync loop in `load_corpus`; parse Scryfall `type_line` once into `Card`; remove `Play.kind == "observe"` (notes live on `Observation.note`).
6. **Unused `CatalogEvent.searched_without_vod`:** delete it and its `report` line; search coverage stays the docs paragraph (exhaustive index deferred below).
7. **Readable Markdown stays current.** `admit` writes `readable/<game>.md` and `INDEX.md` with the transcript; a test compares committed Markdown with what each transcript renders. `compile` writes logs only (drop `--logs-only`).

Checks: corpus tests, existing `export_arena` cases, pinned-parser pass on the recompiled pilot (byte size vs. 105,636), Torch-free import, `scripts/public_api.py check`. Teaches: whether the stricter validator still admits the pilot and how tokens are best named.

### Pass 5 — Measure review on three broadcast styles, then decide the rest
Concept question 1 answered headless with **(a)**: review three more selected games, one each of Arena client, tabletop with overlays, classic tabletop (hidden hands, side-camera cuts), with `look` + reviewer session + `admit`. Record per game the reviewer's model spend and wall time, states/plays, gaps. Check the VOD opening and finish first (some chapters join in progress; 22 matches still unsegmented). *Passed over:* (b) commit to all 39 now — cost unmeasured; (c) stop at the pilot — Jack asked for ~5 per player. Then write the measured per-game cost and a proposal for the remaining games in the plan and `scratch/questions.md`; scaling to ~50 is a decision for Jack if it exceeds the USD 25 no-ask bound.
Question 2 answered **(a)**: a game counts when every visible change is narrated, cuts are marked gaps, hidden hands counted never named — what the validator enforces. *Passed over:* turn-end positions only.

### Pass 6 — Compile, report, QA
Compile every transcript; `validate` zero errors; `report` shows per-player counts; all logs pass the pinned parser; open each in Academy via MTG-666; docs.

## Done when

- Catalog covers all 10 players with sources, decklists, chatter and a reasoned selection.
- ~5 transcribed games per player with readable Markdown; each compiles through the managym writer to a log the pinned parser accepts and Academy (MTG-666) plays.
- Prototype removed, `manabot/tactics/` matches MTG-535, `manabot.pro_games` Torch-free and off `PUBLIC_MODULES`; `uv run python scripts/public_api.py check` clean.

## Deferred findings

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
  errors. Academy currently displays omitted library counts as zero. MTG-666
  has the limitation, final log and card table paths. The raw log omits those
  unknown counts. MTG-665 has `format_line` and its timestamp convention.
- Two Sonnet calls cost $0.4081 at the CLI's reported rates. The $0.0741
  five-frame probe largely read the overlays and identified only the labeled
  Lotus Field on the final tabletop frame. The $0.3341 whole-chapter draft
  returned 11 states and four plays in 108 seconds. Two play placements failed
  admission. It missed most turns and confused the final concession with
  damage. This is the automation failure to address before Pass 3, and the
  observed cost covers the pilot probes rather than a per-game production rate.
