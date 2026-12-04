# Public 17Lands games in Academy

The December 2, 2026 gather published 20 Arena logs and turn-by-turn
transcriptions under `experiments/data/17lands_pro_games/`. Alex Nikolic,
LSV, Dafore, and Veveil contribute five games each. Eight are Powered Cube.
The source audit covers the ten original players plus Veveil. Seven of the
original players have no attributable public share in the places searched.
The [source catalog](../../content/seventeenlands/sources.json) records those searches.

## Player access

The replayable count comes from the sampled event summaries before the turn
screen and the per-format cap. The incomplete count covers replays that the
gather attempted and could not reconstruct.

| Player | Public source | Replayable | Measured | Incomplete | Published |
|---|---|---:|---:|---:|---:|
| Alex Nikolic / Chord_O_Calls | [Limited Level-Ups #207 show notes](https://limitedlevelups.libsyn.com/limited-level-ups-207-everything-you-need-to-know-about-drafting-jeskai-in-tarkir), two Jeskai drafts | 17 | 11 | 6 | 5 |
| LSV | [Limited Resources #648 show notes](https://lrcast.com/limited-resources-648-streets-of-new-capenna-format-overview/), public history | 53 | 17 | 7 | 5 |
| Dafore | [Twitch Nightbot !b2m](https://nightbot.tv/t/dafore_/commands), public history | 28 | 18 | 2 | 5 |
| Veveil | [Bryan Hohns’s public post](https://x.com/Veveil/status/2124025580723007695), public history | 19 | 11 | 1 | 5 |
| HamTV, JustLolaMan, Haumph, nequam / goldslime, eken, nlaframboise, JiRock | See the source catalog | 0 | 0 | 0 | 0 |

Alex’s subscriber history was verified and gathered separately for local use.
His two publicly shared events supply the games in the published corpus.

## Ranking evidence

The gather attempted 73 replays, measured 57, and excluded 16 incomplete
recordings. It found zero individually shared games that could be paired with
a sampled game from the same player. Alex’s show notes identify whole draft
events. The held-out comparison is therefore unavailable, and the ranking
remains unvalidated.

The ranking prioritizes games without non-game flags, then stack responses,
off-turn spells, and multi-block combats per turn. Ties favor more changes in
the life lead, a lower minimum life for the winner, a larger mean hand at the
start of the viewer’s own main phases, and more spells per turn. The
[selection rules](../../content/seventeenlands/README.md#game-selection-and-evaluation)
describe the measurements and their thresholds. The Arena logs carry no
commentary labels for this sample.

Both public flags came from Dafore’s sample. The Kaldheim game flagged
`mana_screw` showed two lands in play and seven nonlands in hand at the end
of Dafore’s fifth turn. The Tarkir game flagged `mana_flood` showed nine lands
in play and a three-land hand on turn 23.

## Watch the games

Follow the [fetch and replay commands](../../content/seventeenlands/README.md#watch-a-gathered-game-in-academy)
to open the logs locally. Academy opened Dafore’s first-ranked Powered Cube
game with 165 positions and found the shared card table from the parent
directory. At position 50, the 1280×800 screenshot showed named Cube cards
and art on the board, the opponent’s hand as card backs, and the event
history through turn four. The browser recorded zero errors.

All 20 logs passed the pinned 17Lands parser. The export matched 10,473
ordered source messages after chat redaction and resolved every required card
reference through 654 table entries. Of those entries, 627 include a Scryfall
art identity. [Scryfall Default Cards](https://api.scryfall.com/bulk-data/default-cards)
and the [17Lands public card list](https://www.17lands.com/public_datasets)
supplement the bundled Arena ID table.

## Game index

The path for each downloaded game is relative to
`experiments/data/17lands_pro_games/`. Each log has a sibling Markdown
transcription. Turn counts and results describe the named player’s replay.

| Player | Rank | Set | Turns | Result | 17Lands replay | Local log |
|---|---:|---|---:|---|---|---|
| Alex Nikolic | 1 | TDM | 16 | Win | [Replay](https://www.17lands.com/history/e71d6cfa5d8e46a39818926343d04ee9/7/0) | `chord_o_calls/e71d6cfa5d8e46a39818926343d04ee9-7-0.log.gz` |
| Alex Nikolic | 2 | TDM | 17 | Win | [Replay](https://www.17lands.com/history/5fb59aff1fde453aa956a9727ed0a674/0/0) | `chord_o_calls/5fb59aff1fde453aa956a9727ed0a674-0-0.log.gz` |
| Alex Nikolic | 3 | TDM | 20 | Win | [Replay](https://www.17lands.com/history/5fb59aff1fde453aa956a9727ed0a674/3/0) | `chord_o_calls/5fb59aff1fde453aa956a9727ed0a674-3-0.log.gz` |
| Alex Nikolic | 4 | TDM | 15 | Win | [Replay](https://www.17lands.com/history/e71d6cfa5d8e46a39818926343d04ee9/8/0) | `chord_o_calls/e71d6cfa5d8e46a39818926343d04ee9-8-0.log.gz` |
| Alex Nikolic | 5 | TDM | 18 | Win | [Replay](https://www.17lands.com/history/e71d6cfa5d8e46a39818926343d04ee9/6/0) | `chord_o_calls/e71d6cfa5d8e46a39818926343d04ee9-6-0.log.gz` |
| LSV | 1 | Powered Cube | 15 | Win | [Replay](https://www.17lands.com/history/5af0ce71ae22496a9f6d02f9368f12a5/6/0) | `lsv/5af0ce71ae22496a9f6d02f9368f12a5-6-0.log.gz` |
| LSV | 2 | FRA | 28 | Loss | [Replay](https://www.17lands.com/history/09b67e9bb93f411bb43722f162698f4c/2/0) | `lsv/09b67e9bb93f411bb43722f162698f4c-2-0.log.gz` |
| LSV | 3 | Powered Cube | 14 | Win | [Replay](https://www.17lands.com/history/155924760bfe48458a70fdeb48ba7a8a/0/0) | `lsv/155924760bfe48458a70fdeb48ba7a8a-0-0.log.gz` |
| LSV | 4 | Powered Cube | 20 | Win | [Replay](https://www.17lands.com/history/76614451e3864e1eb8ef466cd815db5d/5/0) | `lsv/76614451e3864e1eb8ef466cd815db5d-5-0.log.gz` |
| LSV | 5 | Powered Cube | 14 | Loss | [Replay](https://www.17lands.com/history/155924760bfe48458a70fdeb48ba7a8a/6/0) | `lsv/155924760bfe48458a70fdeb48ba7a8a-6-0.log.gz` |
| Dafore | 1 | Powered Cube | 12 | Loss | [Replay](https://www.17lands.com/history/ad3d4816ea7f4a5fa3ee7a14f9bfa8b5/7/0) | `dafore/ad3d4816ea7f4a5fa3ee7a14f9bfa8b5-7-0.log.gz` |
| Dafore | 2 | Powered Cube | 13 | Win | [Replay](https://www.17lands.com/history/ad3d4816ea7f4a5fa3ee7a14f9bfa8b5/1/0) | `dafore/ad3d4816ea7f4a5fa3ee7a14f9bfa8b5-1-0.log.gz` |
| Dafore | 3 | Powered Cube | 17 | Win | [Replay](https://www.17lands.com/history/ad3d4816ea7f4a5fa3ee7a14f9bfa8b5/6/0) | `dafore/ad3d4816ea7f4a5fa3ee7a14f9bfa8b5-6-0.log.gz` |
| Dafore | 4 | KHM | 20 | Loss | [Replay](https://www.17lands.com/history/2b157bb3304d40d2838f7cb54e63dd96/1/0) | `dafore/2b157bb3304d40d2838f7cb54e63dd96-1-0.log.gz` |
| Dafore | 5 | Powered Cube | 22 | Win | [Replay](https://www.17lands.com/history/ad3d4816ea7f4a5fa3ee7a14f9bfa8b5/4/0) | `dafore/ad3d4816ea7f4a5fa3ee7a14f9bfa8b5-4-0.log.gz` |
| Veveil | 1 | TRK | 20 | Win | [Replay](https://www.17lands.com/history/7ca0040d058549059c2cb73315b334a5/7/0) | `veveil/7ca0040d058549059c2cb73315b334a5-7-0.log.gz` |
| Veveil | 2 | TRK | 15 | Win | [Replay](https://www.17lands.com/history/0f348dc4dce34b52a890e68a95c8b256/0/1) | `veveil/0f348dc4dce34b52a890e68a95c8b256-0-1.log.gz` |
| Veveil | 3 | TRK | 17 | Loss | [Replay](https://www.17lands.com/history/aa891d026f4948c9bdbd85ce247b4491/1/0) | `veveil/aa891d026f4948c9bdbd85ce247b4491-1-0.log.gz` |
| Veveil | 4 | TRK | 23 | Win | [Replay](https://www.17lands.com/history/0f348dc4dce34b52a890e68a95c8b256/0/0) | `veveil/0f348dc4dce34b52a890e68a95c8b256-0-0.log.gz` |
| Veveil | 5 | TRK | 24 | Win | [Replay](https://www.17lands.com/history/7ca0040d058549059c2cb73315b334a5/3/0) | `veveil/7ca0040d058549059c2cb73315b334a5-3-0.log.gz` |
