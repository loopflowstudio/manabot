# Three-style broadcast review

Pass 4 re-admitted the pilot without changing its Arena log. Pass 5 used the
same `look` and `admit` commands on three more games. The reviewer started
with the opening and finish, then used one-second frames from the same VOD
ranges and checked uncertain sequences against the captions. Two short video
clips were decoded locally after download. A local text recognition pass
helped read the modern tabletop hand overlay.

| Broadcast | Reviewed range | States | Plays | Gaps | Review wall time | Separate model spend |
|---|---:|---:|---:|---:|---:|---:|
| Kaldheim 2021 upper final, Huschenbeth–Domínguez G1, Arena | 44–399s | 17 | 90 | 0 | ~13 min | $0 |
| Worlds 2026 quarterfinal, Huschenbeth–Sajgalik G1, tabletop with hand overlays | 76–507s | 19 | 75 | 0 | ~10–11 min | $0 |
| Worlds 2017 final, Domínguez–Jensen G2, classic tabletop | 33–218s | 15 | 59 | 1 | ~5–6 min | $0 |

Wall time is the approximate elapsed span from the first source check to
first admission, including retrieval, and overlaps across the three rows.
The whole pass through correction of the readings took about 20 minutes.
The session's Codex usage has no itemized dollar receipt. In contrast, the
previous extraction probes spent $1.626186 on separate model calls and
produced no admissible candidate. These three games used direct review.

- Arena. Both kept hands were visible. The bottomed Zagoth Triome, second
  Enforcer trade, two copies of Into the Story, and final concession are
  visible. Some cards in the fast mill animations went unidentified. The
  graveyard count is retained where the animations or client display
  establish it. [Official VOD](https://www.youtube.com/watch?v=MqZT1s-tyuQ&t=32s)
- Modern tabletop. The opening graphic shows both keeps before the first
  play. The hand overlay lags the physical moves and drops labels during
  card close-ups. The transcript counts two unidentified early lands and
  marks inferences about draw identities and ordering. The finish is a
  concession to two attacking 12/12 Illusions at 20–15. The initial exact-name
  Scryfall response was a different 3/3 artifact Illusion. The sidecar now
  uses the 1/1 Reality Fracture token that Jace creates. [Official VOD](https://www.youtube.com/watch?v=EbJLZGhmmNQ&t=76s) · [Illusion printing](https://scryfall.com/card/tfra/4/illusion)
- Classic tabletop. The 2016 Braun-Duin–Duke opener first shows a land already
  down and has repeated side-camera segments. The 2017 final supplies a
  shorter complete play sequence. The overhead view begins during the first
  Mountain placement. Opening hand counts come from the visible fans and
  subsequent moves. The broadcast shows Domínguez's hand briefly and leaves
  Jensen's card identities unknown. One player close-up hides the turn change
  at 109s. The game ends after Hazoret's activation puts Jensen at one.
  [2016 source](https://www.youtube.com/watch?v=39oovVH43Yw&t=73s) · [2017 source](https://www.youtube.com/watch?v=y-qJV5NtaUc&t=33s)

Compiled logs and review evidence are under `.runs/pro-games/`. Named input
tracks are under `cache/review/`: `MqZT1s-tyuQ.track.json`,
`EbJLZGhmmNQ.track.json` and `y-qJV5NtaUc.track.json`. Video frames at one
second intervals are under `cache/dense/`. The transcript and its readable
version are the durable artifacts. The validator checks narration against
changes in represented state. Visual completeness and uncertain identities
still depend on review of the footage.

## Remaining queue

Four of 39 selected games are admitted. Cover the six roster players with
zero transcripts first. Five candidates cover those six: Karlov quarterfinal
Depraz–Manfield G4, Karlov final Manfield–Nielsen G4, Final Fantasy final
Robb–Yukuhiro G1, Worlds 2026 semifinal Drake–Schütz G4, and Neon Dynasty
upper quarterfinal Davis–Kassis G1. Confirm full source ranges before
transcribing. Then take head-to-head games that reduce the remaining deficits
for both players. The transcripts to date cover six of roughly fifty roster
credits. The 35 remaining queue entries would take roughly three to eight
hours at the observed spans. These were short, selected games with usable
camera angles. Older cut-heavy games and longer games can take more time.
No new paid model runs are needed to use this workflow.

## Verification

All four transcripts validate, compile, and pass the pinned parser. The corpus
has 77 states, 282 narrated plays and one marked camera gap. The new logs are
71,098 bytes (Arena), 91,332 bytes (modern tabletop), and 45,435 bytes (classic).
The pilot remains 105,636 bytes. The Academy companion checkout at `c015d6124`
read all 77 log snapshots with the current sidecar and recovered each winner,
final turn and both life totals.

Pass 6 opened the three new logs through **History** in headless Chromium
(1280 × 800) against Academy at `b673b27ee`, supplying `content/pro_games/cards.json`
separately. Each timeline stop and displayed turn matched the transcript's
board positions. The imported games appeared in History, with zero page or
browser console errors.

| Broadcast | Opening hands, in seat order | Watch positions | Finish, in seat order |
|---|---|---:|---|
| Kaldheim 2021 | 6 and 7 face up | 17 | Turn 14, 19–4, Huschenbeth wins. Ruin Crab and Goldspan Dragon on the board. |
| Worlds 2026 | 7 and 5 face up | 19 | Turn 13, 20–15, Huschenbeth wins. Two attacking 12/12 Illusions and both Jaces visible. |
| Worlds 2017 | 6 and 7 card backs, with one Mountain on the board | 14 | Turn 11, 20–1, Domínguez wins. Hazoret and Rogue Refiner on the board. |

The classic log carries 15 snapshots. Its last two encode the same board and
hands at 216s and 218s. Academy coalesces them into one terminal position and
shows the recorded winner. Unrecorded library counts stayed blank. Gaps,
editorial notes, and details such as Jensen's energy remain in the transcript
and readable play-by-play. The opening and finish screenshots are under
`.runs/pro-games/watch-qa/`.

The 16 focused transcript and Torch-free checks passed. The public API
snapshot matched. The repository-wide suite is left to CI.

## Named transcripts

Pass 7 re-admitted the four games from the cached named files. All four
Arena logs matched byte for byte after moving the registered lists to
`decks.json`. After moving four concessions into endings and dropping 45
turn restatements, the byte comparison needed only the two result reason
fields in each game and the last duplicate Worlds 2017 snapshot at 218s.
The corpus now has 76 states, 233 plays, four endings and one camera gap.
The 216s Worlds 2017 position remains, and its ending links to 218s.

All four logs passed the pinned parser and projected all states in the
MTG-666 checkout at `93c673bbc`, with the expected final life totals and
winner. Nineteen focused tests passed, including the in-place edit path,
rejection before publishing, explicit printings and the Torch-free module
check. The public API snapshot matched. Fifty-two validations cycling
through the four real games over the current card table took 0.63 seconds.
The five games in the remaining queue are the next review pass.

## Pass 8

Final Fantasy final G1 took about 35 minutes. Most of that went to
tooling: the native rebuild from a plain `uv run`, and turn boundaries in
the generated Markdown. Run `admit` and `compile` with `uv run --no-sync`.
The pinned-parser test needs `--with python-dateutil`. The FF overlay lists
both hands continuously. Local Vision OCR of the left panel
(`.runs/pro-games/pass8/labels`) reads them every 3 s. Hand lists lag board
moves by a few seconds. Order plays by the board and life overlays. The
game ends at 443s. The cataloged 179–616s range also holds the shuffle and
G2 mulligans.

Place each state at the start of the next player's turn and set its
`turn`/`active_seat` to that player. `readable.py` lists the plays leading
to a state under the previous state's heading.

Worlds 2026 SF G4 runs 2358s to about 3165s, a 13-minute game. Its
overlay spotlights the last cast card instead of listing hands. Only
opening hand sizes are shown: Drake 6 on the play, Schütz 7. Hands must be
counted, as in the classic game, and card identities need full-resolution
crops. The 720p clip is `.runs/pro-games/pass8/dudq-g4.mp4`. One-second
frames are in `cache/dense/dudq18qZa0E`, and spotlight OCR is in
`pass8/sf-labels.tsv`. The reconstruction through Drake's Harmonizer turn
(about 2545s) is in the Pass 8 builder notes. The remaining three games
are 19–23-minute Pro Tour games and an unchaptered 20-minute Arena game.
At this rate, the four games need about 2–3 hours of review.
