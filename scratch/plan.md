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

1. **[Reversed by concept review 4, below.]** **Observed states are the transcript's record.** `GameTranscript.states[]` (one per look: `at_s`, frame ref, turn, step, life, zones → objects; unseen cards counted, never invented) with `plays[]` between states (`after_state`, kind, card, targets, text, `evidence: frame | caption | both | inferred`). A camera cut is two states with a marked gap and no plays. The validator checks that every difference between neighbouring states is explained by a play or a gap — no card rules. Object identity across states is the one derived fact, in one named function that flags ambiguous matches. *Passed over:* events authoritative with required per-turn board checkpoints (keeps two representations and an unnamed rules replay). Most expensive to reverse after Pass 3, so settled before any transcription.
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

`schema.py` holds the catalog, card table and game timeline. `sources.py` caches HTTP, captions and keyframes for `look`. `admit.py` checks the reviewed file, records card printings and registered decklists by source link, and refreshes Markdown from `readable.py`. `positions.py` applies moves and reconciles each look, and `validate.py` checks catalog joins and timeline order. `identity.py` links visible copies across derived positions. `compile.py` projects positions through `managym.arena_log`. `__main__.py` exposes `look`, `admit`, `compile`, `validate`, and `report`.

## Passes

### Pass 1 — Complete: shared writer `cf89b6322`; reviewed Duke–Steuer G5 committed and watched `5b844c54a`.

### Pass 2 — Complete: initial 61-match catalog, 136 game ranges, 49 discussion items and 39 selections across all ten players in `077d58afb`.

### Pass 3 — Extraction benchmark complete `7c2166cd1`: bounded and one-shot model drafts both fail the gate ([evidence](extraction-benchmark.md)); no candidate rows entered the corpus.

### Pass 4 — Complete in `79dc5925b`: reviewed `look` / `admit`, state-derived validation, explicit seats and shared GRE zone IDs.

The re-admitted Duke–Steuer G5 has 26 states and 58 plays. Six intervals needed structured references to the cards already named in the narration, including explicit Shark and Treasure targets. The 105,636-byte log is byte-identical to Pass 1 and passed the pinned parser. Twenty focused tests passed, including native exports and the Torch-free check. The public API matched its snapshot. The MTG-666 checkout read all 26 states and resolved their card objects with the migrated sidecar. MTG-665 received the writer and raw-envelope guidance.

### Pass 5 — Complete in `db9ffe940`: three broadcasts (Arena, modern tabletop, classic) admitted in ~5–13 min each, $0 in separate model calls. [Measurements and queue](broadcast-review.md)

### Pass 6 — Complete in `4fbf964c8`: Academy Watch (MTG-666 at `b673b27ee`) verified all three new logs with the sidecar. [Browser results](broadcast-review.md#verification)

### Concept review 3 (`faa6dac97`) — built in Pass 7: names committed, lists stored once, `turn` play deleted, ending its own record.

### Pass 7 — Complete in `ed689b175`: four named transcripts, linked decklists and explicit endings. [Log comparison and checks](broadcast-review.md#named-transcripts)

### Pass 8 — Complete through `0a3aeb247`: five more reviewed games bring coverage to all ten players. [Verification and source anchors](broadcast-review.md#pass-8)

### Concept review 4 (`e46b7d80b`) — built in Pass 9: timeline of plays and looks (reverses decision 1), game turns, Arena card provenance, catalog-owned ranges, named Arena result reasons. Passed over: full positions marked seen/computed; leave as built.

### Pass 9 — Complete in `69d45574f`: nine timelines, corrected game turns, Arena card provenance, catalog ranges and Arena result reasons. [Byte comparison and broadcast checks](broadcast-review.md#pass-9)

### Pass 10 — Release check complete: Academy at `67db43774` showed all 163 positions across nine games, including all five corrected turn sequences. The public API, Torch-free imports, and 30 focused checks passed. [Release verification](broadcast-review.md#pass-10)

### Concept review 5 (`5621b604d`) — built in Pass 11: turn entries, a position per play, erasure report, `Ending.how` literal, `ZoneLook.index`/`CardMove.index` deleted.

### Pass 11 — Complete in `ba3afa4c2`; Academy verified per-play stepping across nine games in `e82763d04` (879 GRE states). [Verification](broadcast-review.md#pass-11)

### Concept review 6 (`13f2c437a`) — built in Pass 12: name-addressed card state on plays, turn entries forget taps/attacks, moves audited and printed under each play. Stale-tap states went 148 → 0; Goblin Army shows all thirteen sizes.

### Pass 12 — Complete in `06e3b5ecf`: name-addressed card state, turn resets, and the nine-game move audit. [Parser, erasure and Academy checks](broadcast-review.md#pass-12)

### Concept review 7 (`1dd361722`, `scratch/concept-review.html`) — adopted headless (Q1 (a), Q2 (a), Q3 (a)), marked for ship-review

Verdict: review 6's fixes hold and the stated success is met; what remains is one idea in two spellings and a report/reader that lags the record. None changes the log format the siblings read.

1. **A zone listing names cards; card state has one spelling.** `ZoneLook.cards` becomes `tuple[CardReference, ...]`. A listing keeps what is recorded about each copy it matches (by resolved printing, in order); added copies start blank; `gap_before` still starts from the new frame. `CardState` (on `Play.cards` and `Look.cards`) is the only way anything is said about a card; `ObservedCard` is the derived position's object only (drop the inherit-plus-custom-serializer coupling if the split allows). Migrate the inline attributes at Worlds 2017 final G2 109 s into `cards`. Today a listing resets every unstated attribute (dropped four taps at Worlds 2026 SF G4 2638/2891 s). *Passed over:* keep both and document the reset; make a listing forget on purpose and delete `Look.cards`.
2. **Report counts only what a look can check.** `report` prints "Unconfirmed moves or life: N/M plays" and, apart, "card state only (never checked): K plays" (review measured 172/525 and 62 across nine games, vs. today's 234/587). Erasure still removes a play's card states with its moves. *Passed over:* a look contradicting a play's card state is an error (rejects true off-camera changes).
3. **Markdown prints card states under a play**, like moves (e.g. "- Mightform Harmonizer: tapped, attacking"); 62 state-changing plays print nothing today.
4. **Clear attackers after combat on nine plays** (Neon Dynasty 5, Worlds 2026 SF 3, Kaldheim 1): explicit `"attacking": false` on the last combat play of each turn. No rule. *Passed over:* a damage play ends attacks (multi-damage combats); phase-based clearing (phase rarely recorded).
5. `Play.kind`/`Play.seat` still have no reader — left (Q3 (a)); *passed over:* delete both now.

*Passed over (Q1 (b)):* land now and hand 1–4 to the 30-game Task.

### Pass 13 — Complete in `03859f353`: name-only zone listings preserve card state, Markdown shows card changes, the report counts unconfirmed moves and life, and nine post-combat plays clear attackers. [Verification](broadcast-review.md#pass-13)

### Concept review 8 (`6bd9dfb74`, `scratch/concept-review.html`) — adopted headless (Q1 (a)), marked for ship-review

Verdict: review 7's fixes hold and the stated success is met. One mismatch: `CardState.nth` can name which copy, `CardMove` cannot; `apply_move` (`manabot/pro_games/positions.py:46`) pops the first copy of the printing. Wrong at Kaldheim upper final G1 314 s (the tapped 3/2 Thieves' Guild Enforcer leaves instead of the fresh blocker; a hand-written card state repaints the survivor and untaps it). Right only by zone order at Neon Dynasty 385 s and 857 s and Karlov QF 3331 s. 313 of 317 named departures are unaffected. Combat clears (finding 2) and `Play.kind`/`Play.seat` (finding 3) left as built.

*Passed over:* `nth` required on every move among duplicates (numbering every Island/token); document "first copy leaves" (keeps the repaint, recurs on token boards in the 30-game queue); reviewer-chosen copy labels (a second identity, removed by review 5); land now and hand it to the 30-game Task (Q1 (c)).

### Pass 14 — Complete in `c58c4cbbc`. Moves name the departing copy when recorded states differ. Four departures needed ordinals. [Parser, log comparison and Academy checks](broadcast-review.md#pass-14)

### Concept review 9 (`efbd873c6`, `scratch/concept-review.html`) — adopted headless (Q1 (a), Q2 (a)), marked for ship-review

Verdict: review 8's fix holds and the stated success is met. One mismatch: `unchecked_plays` (`manabot/pro_games/validate.py:125-151`) counts any `ValueError` after erasing a play as "confirmed". Across nine games (at `f6c89553f`): 201 plays are rejected at a look, 153 only at a later play (136 card absent, 17 copy ordinal; e.g. Kaldheim 55 s draw needed by the 57 s land drop), 171 accepted. Pass 14's 172 → 171 moved with no new look.

1. **Report says what rejected an erased play.** `positions` raises `TimelineError(ValueError)` carrying the entry (message unchanged); the erasure trial returns per play: look, later play, or nothing; report prints "Moves or life: N seen by a look · M needed by a later play · K unconfirmed (of T plays)" then lists the unconfirmed group by VOD second as now; "card state only (never checked)" line unchanged. Docs paragraph: a look is the only confirmation, "seen by a look" is a floor. Test: draw + land drop with no look → needed by a later play (also when a hand listing follows); life change + life look → seen. Kaldheim upper final G1 expected 41 · 7 · 13 of 61. *Passed over:* one number reworded to "plays nothing depends on"; list all 153; land now and hand to the 30-game Task.
2. **One rule for "which copy".** One selector shared by `apply_card_state` and `departing_copy`: ordinal required only when the copies differ in recorded state, for states and moves alike. All 55 existing ordinals stay valid; no transcript changes. *Passed over:* leave two rules (states always need `nth` among duplicates).
3. `Play.kind`/`Play.seat` and hand-cleared combat: left (reviews 7–8 answers).

### Pass 15 — Next: build concept review 9 findings 1–2 (code + docs + test only; no data or log-format change)

Deliver the three-way report and the shared copy selector; rerun `report` over all nine games (expect 201 · 153 · 171 of 525, give or take ordinals the relaxed state rule no longer forces), the corpus tests, compile byte-comparison of all nine logs (must be unchanged), Torch-free import and `scripts/public_api.py check`. Teaches whether the record is otherwise settled for the 30-game Task.

## Scope (Q3 (a))

Land this Task at nine games covering all ten players with the record fixed; the 30 queued selections become their own Task (direction: "prove out the pipeline … before we try to craft it into a full eval actually"). *Passed over:* transcribing the queue here.

## Done when

- Catalog covers all 10 players with sources, decklists, chatter and a reasoned selection. (Done, `077d58afb`.)
- Nine reviewed games in the timeline record (turn | play | look) with readable Markdown showing each play's moves and card states, one spelling for card state (listings name cards only), moves and card states that name a copy by one rule (ordinal only when copies differ), per-play positions whose card state (moves, life, taps, attacks, sizes) matches the narration at each step; `report` splits erased plays into seen by a look / needed by a later play / unconfirmed and prints state-only plays apart; each compiles through the managym writer to a log the pinned parser accepts and Academy (MTG-666) plays.
- Prototype removed, `manabot/tactics/` matches MTG-535, `manabot.pro_games` Torch-free and off `PUBLIC_MODULES`; `uv run python scripts/public_api.py check` clean.

## Deferred findings

- **Transcribe the remaining 30 selected games toward ~5 per player** (CR4 Q3 (a)): a separate Task after Pass 9, in the timeline record; queue and per-game cost (~5–13 min each) in `broadcast-review.md`. File at ship-review.

- **Academy shows a pro game's narration and opens it from one choice** (CR3 finding 5, narrowed by CR5 finding 1): after Pass 11 card moves are visible per step; narration, gaps and VOD links live only in the Markdown, and opening takes two file choices (log + `cards.json`). Would take `compile` writing the game's cards and play text keyed by state beside each log, and the MTG-666 reader showing that file. File under MTG-666 at ship-review.

- **Exhaustive appearance index for the ten players** (concept-review finding 6; carried by CR4 finding 6): a per-player, per-event record of which day feeds were searched (Arena Championship 10/13 day feeds and older unindexed day streams are unconfirmed). Needed for "all the premiere games they've played on camera"; a separate Task once the review cost is known.

- **Academy reader for real Arena logs** (state diffs, one viewer, hidden opponent hand): MTG-666's work. Build it against a real 17Lands log first so the reader is not shaped by this corpus's full-state, both-hands dialect.
- **Transcription accuracy across broadcast styles**: a hand-checked set beyond Pass 1's one game, starting from the plays no look settled (the "needed by a later play" and "unconfirmed" groups). A Task once the corpus is used for evaluation.

## Open choices for ship-review

Concept-review 2 (`095a34009`) questions taken headless: Q1 (a) three-style measurement before scaling; Q2 (a) every visible change narrated; Q3 (a) delete the one-shot model draft — *passed over* keeping it as a cache-only `draft` command, since its only measured output was rejected and a reviewer can use any model on `look` output.

Concept review 4 reversed decision 1 (Q1 (a)); concept review 5 added turn entries and per-play positions (Q1 (a)) and the erasure report (Q2 (a)); decisions 3 and 5 above are the ones that are expensive to reverse once siblings consume logs; all were taken as the review recommended. Spend: the Pass 1 Sonnet probes cost $0.41; reviewed games since Pass 5 used no separate model calls (reviewer session time only).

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
