# MTG-665: Gather public 17Lands games from 10 top Limited and Cube players

## Outcome

For each of ten players (HamTV, Alex Nikolic / `chord_o_calls`, LSV,
JustLolaMan, Dafore, Haumph / Paul Cheon, nequam / goldslime, eken,
nlaframboise, JiRock), a reader can see where their 17Lands games are public,
and open about five well-chosen games each as MTG Arena logs in Academy, even
for cards managym does not support (Powered Cube included).

Success criterion (Jack Heart steer): "[1] turn those games (17l + top player
transcripts) into arena game logs and [2] watch those games in academy, even
independent of whether the engine can replay them."

## Done when

- `content/seventeenlands/sources.json` lists all ten target players and
  Veveil, with verified sources and places searched. Each source records
  the share link, verified screen-name pattern, and where the link was
  published. An empty source list documents a gap. `check` re-verifies
  every history source's `account` live.
- `uv run python -m manabot.seventeenlands gather --out <dir>` (Torch-free,
  paced ≥0.5 s, disk-cached, resumable) writes per selected game
  `<player>/<game>.log.gz` (plain `Player.log` text with match-room event,
  `ConnectResp`, and one `[UnityCrossThreadLogger]` line per recorded
  server message or client response, preserving payloads with chat removed)
  and `<player>/<game>.md`, plus one
  `index.json` and one `cards.json` (MTG-539's schema) per output directory.
- Every log passes the pinned parser (`tests/eval/arena_log_harness.py` over
  `tests/fixtures/seventeenlands/mtga_follower.py`).
- Game-state features are measured per game, non-game flags named, and the
  ranking is evaluated against held-out player-linked games; the report states
  the result either way.
- The selection is published under `experiments/data/17lands_pro_games/` and
  one Cube game is opened with `uv run managym replay <log>` (MTG-666's reader)
  and its screenshot checked.
- No file under `managym/academy/` or `academy/ui/` changes;
  `scripts/public_api.py check` and `tests/test_package_boundaries.py` pass.
  No puzzle conversion or engine proofs.

## Ownership across siblings

- **MTG-539** (parent, PR #669) owns the Arena-log writer in `managym` and the
  `cards.json` convention (positive Arena `grpId`; corpus-local negative id for
  cards with no Arena printing). Its `cf89b6322` adds
  `managym.arena_log.format_line`. Adopt it and regenerate the fixture when
  the writer is in this checkout. MTG-666's reader accepts both the Arena
  client's M/D/Y timestamps and the writer's ISO date prefix.
- **MTG-666** owns the Arena-log reader in `managym` and Academy playback
  (`.log`/`.gz`, no wrapper, `source_kind = "mtg_arena_log"`, card faces from
  the corpus `cards.json`). This Task hands it a real 17Lands Cube fixture
  (opponent name replaced) from Pass 1. Gather uses `read_arena_games`, which
  retains each update's `annotations` for stack and combat features.
- This Task uses the shared reader and writer interfaces. Gather reads cached
  public card metadata to assemble the corpus card table.

## Verified during kickoff (keep)

- 17Lands boundary: `robots.txt` disallows crawlers on per-user paths;
  `/usage_guidelines` exempts individual-user data from the aggregate
  restriction. Never call `/api/trophies/`, `/card_data`, or
  `/data/leaderboard` (aggregate; kickoff read it once to confirm six players
  are active — the report may say so, the pipeline must not call it).
- Endpoints: `/api/user_history/events/<token>` (paged events with
  authoritative `account`); `/data/event_details?draft_id=` (per-game summary:
  turns, mulligans, on_play, won, opponent cards, `history_s3_path`) for a
  cheap first filter; `/data/history_info/` → `/data/history?history_path=`
  (gzipped `{seat_id, opponent_seat_id, events:[GRE messages…]}`, ~25 KB);
  kickoff used `/data/cards?ids=` for card metadata. Pass 3 received 403s,
  and Pass 4 uses the approved public bulk files below.
- Dafore's Nightbot `!b2m` points to a public history with `Cube - Powered`
  runs, including the Pass 1 game `ad3d4816ea7f4a5fa3ee7a14f9bfa8b5/0/0`.
  First-party publication evidence for all admitted links is in the catalog.
- Misattribution trap: a search-suggested token for eken/nlaframboise resolved
  to `Veveil#04357`. A token whose `account` does not match raises
  `AttributionMismatchError`; third-party links without primary provenance are
  rejected.
- Handle: 17Lands and Bluesky spell `nlaframboise`; the brief's
  `nlaframbroise` is kept as an alias.

## Design

- `manabot/seventeenlands/` (internal, Torch-free, no `__all__`, no Academy
  import): `client.py` (paced cached fetch, bounded backoff honoring
  `Retry-After`, attribution check), `sources.py` (Pydantic loader for the
  catalog), `export.py` (17Lands replay → `.log.gz` + `cards.json` rows),
  `features.py` (cheap event-summary filter; game-state features from MTG-666's
  reader states), `transcribe.py` (Markdown from reader states), `cli.py`
  (`gather`, `check`).
- Catalog at `content/seventeenlands/sources.json` (outside the wheel, like
  MTG-539's `content/pro_games/`). Commit share links and screen-name
  patterns; never `mtga_account_id`. Replace opponent names in any committed
  fixture and published log.
- Per game: the log is the record. `index.json` holds player, 17Lands
  event/game ids, source link and where it was published, format, result,
  measured features, rank. No per-game turns/boards JSON
  (choice for review below).
- Features are measured facts: turns, life-lead changes, winner's lowest life,
  responses on a non-empty stack, spells on the opponent's turn, multi-block
  combats, hand size on own turns, spells per turn, lands by turn five. Rank =
  a stated ordering over them. Non-game flags (`mana_screw` — not counting fast
  mana in Cube, `mana_flood`, `one_sided_stomp`) are named reasons, hand-checked
  on a sample.
- Evaluation: player-linked games (podcast, video, post) are held out as the
  label, never a score term. Question: do the features rank a player's linked
  games above the rest of that player's history? Draft/deck links label an
  entire event and can supply games for selection. A per-game evaluation needs
  specific game links and a comparison set from that player. Report the
  ranking as unvalidated where those are missing. No caption mining.
- Log-line timestamps use recorded `_timestamp`, falling back to the event's
  `event_time` for messages missing a timestamp.
- Report: `experiments/reports/17lands_pro_games.md` (or beside the catalog
  in `content/seventeenlands/`; either works) — access table, evaluation,
  game index, how to open a game. Written from `index.json`.

## Passes

1. **Done.** Dafore’s Powered Cube replay exports to Arena logs with 431 source events and 70 card IDs in the first fixture.
2. **Done.** The ten-player audit and live `check` verified two public histories and two player-linked events.
3. **Done.** Gather ranks complete replays with MTG-666's reader. The pinned parser accepted 15 selections, including eight Powered Cube games.
4. **Done.** The catalog adds Veveil and supports local histories. Cached bulk card metadata resolved the cards for 20 published games. A Powered Cube game opened in Academy.
5. **Done.** One `shares` list, one corpus ranking comparison, responses in `client.py`, and one Dafore fixture. The 26 directed tests, Ruff, the public API check, four package boundary tests, and live `check` passed.

## Pass 1 findings

- History info takes `draft_id`, `match_index`, and `game_index` as
  query parameters. Its `history_path` passed to `/data/history` is an opaque
  relative key. The summary's `history_s3_path` serves only as a replay
  availability signal. The history-info response also supplies that game's
  maindeck and sideboard, including Bo3 changes.
- `account` is on each row in `.events`, outside the response root.
  Use this shape for live source attribution in Pass 2.
- The fixture round-trips all 431 ordered events, including 6 client
  selection responses, through the pinned parser with zero errors. All
  431 events had a timestamp, which the export preserves. MTG-666's
  in-progress reader reconstructed 425 states with viewer and winner seat
  2. The fixture was sent to MTG-666 and the shared framing request to
  MTG-539. Their reader docs cover parent-directory `cards.json` lookup.
- The live export and companion reader smoke
  passed. The cached export reproduced the committed bytes in 0.76 s.
  Focused tests passed (3 tests, 1.16 s) and Ruff passed. The repository
  verifier reached its five-minute limit while building the dev extension,
  so there is no passing verifier receipt. Its broader checks go to CI.
  The public API check passed in 39.39 s using MTG-666's dev extension
  built from the same engine tree. Package boundaries passed with that
  extension (51 passed, 1 skipped in 151.62 s).

## Pass 2 findings

- The public Nightbot command for `dafore_` and the Limited Resources #648
  show notes are the first-party links for the two live-verified histories.
  Their first pages contain 49/50 and 37/50 named rows, respectively. Keep
  rows with a matching account when gathering. The history uses `id` for
  event identity, `format` and `expansion` for event type, and `next_cursor`
  for paging. `account` can be null, including on Limited rows.
- Alex's full history is advertised behind a Patreon join gate, and the
  audit found no open first-party copy. His public Limited Level-Ups #207
  show notes identify two Jeskai drafts with eight and nine replayable games.
  The event/draft endpoints carry no Arena screen name. Use those event
  shares as an explicitly published selection pool and report what ranking
  evidence is absent. No catalog entry identifies an individually chosen
  game, and seven players have no attributable public source in the audit.
- Live `check` passed in 2.57 s. Nine focused
  tests passed in 0.67 s, Ruff passed, and the CLI import smoke confirmed
  it loads neither Torch nor Academy.
  The local verifier selected broad Rust checks for the catalog path and
  reached the 30 s cap compiling its first target. Those checks go to CI.

## Pass 4 findings

- Live `check` verified Veveil and all previously admitted public sources.
  Of 73 attempted public replays, 57 were measured and 20 exported, including
  eight Powered Cube games. The 20 logs passed the pinned parser, matched all
  10,473 source messages after chat redaction, and resolved 654 card table
  references. The manifest pins all 42 uploaded files. Zero game-level label
  pairs were available, so the ranking remains unvalidated.
- Alex's extended catalog and five-game output are gitignored. Two of those
  games came from his subscriber history. All five passed the pinned parser.
  Only his #207 show-note games are in the publication.
- 17Lands' current public datasets page links `data.17landscapes.com` for
  `cards.csv`. Direct Scryfall Arena ID matches establish the card identity.
  Same-name printings supply fallback art. The Dafore fixture's former
  card-table row for `90570` was an ability that shared a card's numeric ID.
- The Cube screenshot at `.runs/seventeenlands/academy-powered-cube.png`
  shows position 50 of 165 with names and art for cards outside the engine
  catalog, opponent card backs and the observed event history at 1280×800.
- The MTG-666 sync brings in the renamed `read_arena_games` entry point.
  MTG-539's shared `format_line` remains outside this checkout at
  `79dc5925b`. Adopt it when it is present on the stack.
- Fourteen directed tests passed in 4.90 s,
  three package boundary checks passed in 7.79 s, Ruff passed, and the
  public API check passed in 8.25 s. The scoped verifier
  reached the local 37 s cap compiling Rust conformance targets. The broader
  checks go to CI.

## Pass 5 (done): one share list, honest records, one fixture

5. **Done.** One `Share` per link (scope from the URL, `account` required on
   history shares), `--extra-sources` deleted, one corpus-level
   `ranking_evaluation`, 17Lands responses in `client.py`, one regenerated
   Dafore fixture under `tests/fixtures/arena_logs/17lands/` (no `90570`
   row; the exporter now names the adventure card "Brazen Borrower // Petty
   Theft", and the Academy watch test follows it). No republish: published
   index rows carry only share URL and publication fields. Live `check`
   passes for all eleven players.

## Pass 6 (done): the published record matches the code

6. **Done.** The code and published manifest match.
   Index rows now use `share`, and `discover`/`check` select history
   shares by `share.scope`. `check` prints the scope (`ok    history …`,
   `linked event|game …`). A cache-only re-gather into
   `.runs/seventeenlands/pass6/out` refused all network calls and wrote
   20 games in 77 s. Its 20 logs, 20 transcriptions and `cards.json` match
   the manifest byte for byte. Only `index.json` differed. It was published
   and fetched back unchanged. It has a top-level `ranking_evaluation`
   (0 pairs), no per-player evaluation and `share` rows. The local catalog was
   rewritten as `sources.json` plus Alex's history share with `account`.
   The README's `check --player chord_o_calls --sources …` ran live in 3 s and
   reported two linked events (8 and 9 replayable games) and the `ok history`
   Chord_O_Calls share. The README's `gather --sources … --out
   .runs/seventeenlands/private-out` ran from cache in 40 s and wrote 5 games
   from 5 history events. It found 48 replayable games, measured 28, flagged 1
   and found 10 incomplete. Verified: 15 directed tests (12 s), Ruff, and the
   experiment-data untracked test. The repository verifier was not run because
   earlier passes hit its local Rust compile cap. Its checks go to CI.

## Compress verification

A cache-only gather reproduced all 42 published SHA-256
digests (20 Arena logs, 20 transcripts, the index and the card table).
All 14 directed source, gather and export tests passed.

## Review targets

All met per the after-Pass-6 concept review (`scratch/concept-review.html`):
fetched `index.json` matches the manifest digest with one top-level
`ranking_evaluation` and `share` rows; all 42 files of the cache-only
re-gather match the manifest; the README's local-catalog `check` ran live
(two linked events, one `ok history`); Pass 5 targets still hold. No new
target: the Done-when holds and the loop advances to ship-review.

Open for ship-review (a person's call): question 15 (keep the local-only
subscriber-history section) and question 16 (file the viewer-position Task
after MTG-666 lands). Remaining proof outside this checkout: a first fetch of
the corpus on another machine (the review's fetch was served from the local
artifact cache by digest).

## Choices made for review (headless)

- **Per-game JSON shrinks to an index entry** (concept-review Q1a). The brief
  names "structured JSON"; it predates the steer making the Arena log the
  record. Passed over: a full turns/boards JSON — a second record of the same
  game that nothing reads.
- **Publish the selection to the artifact store** (Q2a), opponent names
  replaced. Passed over: local-only with a re-gather command — a history gone
  private takes its games with it.
- **If MTG-666's reader is not on `main` at Pass 3, stack on it** (Q3a).
  Passed over: a private reducer (two reducers would disagree on exactly the
  games worth watching) or stopping after Pass 2.
- **`nlaframboise` is the intended player** (Q4), brief spelling kept as alias.
- **One `shares` list per player** (after-Pass-4 review Q1a). Passed over:
  renaming `linked_games` to `shared_events` — breaks again the day a player
  links one game, the case the evaluation waits for.
- **Index rows name their `share`** (after-Pass-5 review Q2a). Passed over:
  keeping `source`, which would be awkward to rename after publication.
- **Subscriber histories stay documented as local-only** (review Q2a, a
  person's call surfaced for ship-review): the README describes gathering
  from a gitignored catalog and publishing only public-share games. Passed
  over: removing the section (public links only) — it would discard the
  Pass 4 local practice (question 12) without a person deciding to.
  Re-raised as after-Pass-5 review Q1; still a person's call.

## Deferred findings

- **File Task — one viewer-position projection beside the reader**
  (after-Pass-4 review finding 4). `manabot/seventeenlands/positions.py`
  and `managym/academy/arena_watch.py` copy the visibility rule and zone
  walk. After MTG-666 lands, move `Position`/`Card`/`position` into
  `managym/arena_log_reader.py` and build `project_board` from it; adopt
  MTG-539's `format_line` for the Unity prefix in the same spirit. Not here:
  MTG-666 owns and is changing both files. Its latest Watch projection
  treats private objects as visible to their owner when 17Lands omits
  `viewers`. The Dafore fixture also explicitly reveals five opposing hand
  cards at state 137 and hides them again at state 138. Use these cases
  when sharing the visibility rule.
- **Keep the cleanup guards.** When reusing an output directory,
  `previous_logs` limits deletion to generated paths under player folders.
- **Note — incomplete replays are 17Lands source gaps** (16 of 73; one
  missing state id, every later message a diff). Exclusion is right.

- **File Task — one paced cached fetcher across siblings.**
  `manabot/seventeenlands/client.py`, MTG-539's `manabot/pro_games/sources.py`
  and PR #669's `manabot/tactics/ingest/source_cache.py` each pace and cache
  public fetches. MTG-539 is changing its copy now, so the merge waits until
  both land.
- **Note, not a fix — three narrations.** Academy history (MTG-666), this
  Task's Markdown and MTG-539's play-by-play each describe plays. If the
  Markdown and Academy disagree on real games, play extraction belongs beside
  the reader in `managym`.

## User-facing docs (written before implementation)

- `content/seventeenlands/README.md` — how to fetch and watch published games in
  Academy, run `check` and `gather`, read the output layout (`<player>/<draft_id>-<match>-<game>.log.gz`, `.md`, `index.json`, `cards.json`), edit `sources.json`, and understand feature selection, evaluation, and 17Lands boundaries.
- `README.md` — linked `content/seventeenlands/README.md` from the `content/` row of the repository map.

## QA (after compress)

An empty-cache fetch from the bucket restored all 42 files byte for byte.
Three games (Dafore Cube, LSV, Veveil game 2) played to the end in Academy
with art and no browser errors. Transcripts now name whose zone a card
entered. The 20 `.md` files were republished; everything else was
byte-identical, and a second empty-cache fetch matched the fresh gather. The
README explains the frontend build a checkout needs for `managym replay`.
Details are in `scratch/qa.html`. Outside this Task: Academy History labels a
counter as "Counter #108" (MTG-666).

## Publication

Compared the checkout with its actual stacked base, MTG-666 at `67db43774`.
An earlier sync brought in unrelated training and model changes. Restored
those paths to the base so the review diff contains only the 17Lands work.
On the resulting tree, 78 tests passed and one skipped. Ruff, the public API
check, and live source verification passed. All 42 local corpus files match the
manifest. The pinned parser accepted all 20 logs, preserving 10,473 source
messages after chat redaction and resolving 654 card references.
