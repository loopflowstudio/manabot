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

## Queue after Pass 5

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

Worlds 2026 SF G4 runs 2358–3168s. The side panel spotlights spells, and
the overhead view and captions supply the sequence. The game has 17 states,
110 plays, and no camera gap. The opening graphic gives Drake six on the play
and Schütz seven. Drake's kept fan shows Mightform Harmonizer, and plays and
draws establish the later hand counts. One late spell that grows the Army
to 11/11 has an unreadable name. The final frames show Drake blocking the
13/13 Army and falling to 16 from Noisemaker before conceding. The clip and
reviewed builder are `pass8/dudq-g4.mp4` and `pass8/games/sf_g4.py`
under `.runs/pro-games/`. [Official VOD](https://www.youtube.com/watch?v=dudq18qZa0E&t=2358s) · [Official decklists](https://magic.gg/news/magic-world-championship-32-top-8-players-and-decks)

The pinned 17Lands parser submits a result only after seeing at least
one named object in a hand. It returned zero results when all hands in the
Worlds semifinal were represented as counts. The opening overhead frame
supplies the Harmonizer with five other cards counted as backs, and both
the parser and the transcript's compiled-position check pass.

Academy History at `67db43774` opened Final Fantasy G1 and Worlds SF G4
with their compiled logs and the corpus card table. It displayed all 7 and
17 positions. The logs used each player's own turn count, an error corrected
in Pass 9. Final Fantasy ended 19–4 for
Yukuhiro, and Worlds ended 8–16 for Schütz, in their transcript seat orders.
The Worlds opening displayed seven card backs for Schütz, five backs and
the Harmonizer for Drake. Chromium reported zero page and console errors.
The review screenshots are in `.runs/pro-games/watch-qa/pass8/`.

Karlov quarterfinal G4 reaches concession at 3697s and has 21 states,
69 plays, and no camera gap. The broadcast shows both opening hands.
The physical showcase printing identifies Manfield's first land as Hive of
the Eye Tyrant where the broadcast list briefly says Sulfurous Springs.
The two identical Hives produce one ambiguous copy join when the first
one dies. Three Treasure Cruises stay in Depraz's hand under Leyline of the
Void. His final Opt finds Steam Vents. Academy History displayed all 21
positions and the 3–13 finish for Manfield with zero page and console errors.
The reviewed builder is `pass8/games/karlov_qf_g4.py` under
`.runs/pro-games/`. [Official VOD](https://www.youtube.com/watch?v=EC3crsMZR-g&t=2756s)

The focused Markdown, pinned-parser, and spotlight-combat tests pass. The
corpus has seven distinct games, covering eight of the ten players.

The last two reviews used footage and captions cached under
`.runs/pro-games/pass8/`. The Karlov final clip `qa8i8qujJS8-review.mp4`
starts at VOD second 4219. The chapter starts at 4226, the overhead is in
place by 4232, and the last game life totals shown are Nielsen 16 and
Manfield 2 at 5316, before the overlay resets. The Neon Dynasty clip
`IYd1YUPVONk-review.mp4` starts at VOD second zero. Both Arena opening hands
are on screen by 44s, Davis is on the play, and the finish is visible
between 1155s and 1161s. Check the last attack and damage in that interval.
Opening and ending frame sheets are `karlov-final-anchors.jpg` and
`neon-anchors.jpg`. [Karlov final VOD](https://www.youtube.com/watch?v=qa8i8qujJS8&t=4226s) · [Neon Dynasty VOD](https://www.youtube.com/watch?v=IYd1YUPVONk&t=44s)

The Neon opening frame at 49s shows the rebalanced Alchemy versions of
Triumphant Adventurer and Precipitous Drop. Scryfall exact-name and
rebalanced searches returned only the base card identities or no match.
Resolve the historical Arena printings before admitting this game. The
official January 2022 rebalancing announcement confirms both versions
were in use. [Alchemy rebalancing announcement](https://magic.wizards.com/en/news/mtg-arena/alchemy-rebalancing-january-27-2022)

Karlov final G4 has 13 positions and 63 plays. Manfield blocks Swiftspear
with Vein Ripper, takes 12 from the two unblocked attackers, and puts a
counter on the Ripper with Sorin. Nielsen reveals his next card and
concedes at 5316s. Nielsen's fourth and fifth land drops are visible but
their names are unclear. They contribute to the observed battlefield count.
[Karlov final play-by-play](../content/pro_games/readable/pt-karlov-2024/final/manfield-nielsen/g4.md)

Neon Dynasty G1 has 29 positions and 137 plays. Both opening hands are
visible and there are no camera gaps. The broadcast shows the 2/1
Adventurer and the two-mana Drop. Both local Arena database snapshots agree
on `Cards.GrpId` 81195 (AFR 237), 81189 (AFR 115), and 81196 (primary
AFR 255, A-Dungeon Descent in the registered list). The original
printings have Arena IDs 77342, 77220, and 77360. `Cards.RebalancedCardGrpId` links
each Arena variant to its original. The January 2022 announcement and the
opening frame agree on the changed power and cost. Kassis completes Lost
Mine twice, then uses Power Word Kill on the Ninja before both Samurai
connect at 1160s. Academy draws the recorded Kaito card on the board
without the Arena phase-out treatment, and the dungeon rooms are in the
play-by-play. [Neon Dynasty play-by-play](../content/pro_games/readable/neon-dynasty-2022/upper-qf/jim-davis-kassis/g1.md)

Both compiled logs passed the pinned parser. Academy History at
`67db43774` showed all 13 and 29 positions, the two rebalanced card names
in Kassis's opening hand, and both winners. The terminal life totals in seat
order were 2–16 for Karlov and −2 to 4 for Neon Dynasty. Headless Chromium
reported zero page or console errors. Opening and finish screenshots are
in `.runs/pro-games/watch-qa/pass8/`. Four focused tests and the public
API snapshot check passed. The nine-game corpus has 163 positions, 641
narrated plays, and one marked camera gap, with one or two games per roster
player. The other 30 selections remain in the queue.

## Pass 9

The nine recompiled logs total 718,093 bytes. Comparing each complete file to
its Pass 8 version passed after substituting the corrected turn fields and
Arena result reasons. The comparison found 83 changed turn fields. Neon
Dynasty ends on turn 28. Final Fantasy starts on
turn 3 because the broadcast joins after the first full round of turns.

The five builders supplied the plays and their movements. Later looks carry
broadcast facts such as life totals, a visible hand, or a card's appearance.
Davis's six cards and tapped Stormcarved Coast at 76s were checked against
the cached Arena broadcast. At 2436s the Worlds semifinal's captions give
Drake's four cards. The count verifies the timeline while the log retains
one named card and three backs at that position. Neon Dynasty's timeline is
1,598 JSON lines, down from 6,568 for the prior transcript. Its review
builder was 314 lines.

The MTG-665 client fixture records `ResultReason_Concede`. It only has
concessions. Arena's extracted protocol enum and a published Arena
capture corroborate the game-result label used for lethal damage.
[Arena protocol](https://github.com/riQQ/MtgaProto/blob/master/messages.proto) · [Captured game result example](https://garden.linusboyle.cn/source/clipped/Everything-We-Know-About-the-MTG-Arena-Log-File-in-2026)

## Pass 10

Offline validation and recompilation reproduced all nine Pass 9 logs byte for
byte. Comparison against the retained Pass 8 baseline confirmed that the only
changes were 83 game-turn fields across five games and the two Arena result
reason fields in each log.

Headless Chromium at 1280 × 800 opened the nine logs through Academy History
in the MTG-666 checkout at `67db43774886ab145ffbcfc37cd4088336729679` with
`content/pro_games/cards.json`. Every displayed turn number and active seat
matched its transcript look, including all five corrected sequences.

| Game | Positions | Displayed turns | Winner | Final life in seat order |
|---|---:|---:|---|---:|
| Kaldheim upper final G1 | 17 | 1–14 | Arne Huschenbeth | 19–4 |
| Neon Dynasty upper quarterfinal G1 | 29 | 1–28 | Eli Kassis | −2 to 4 |
| Final Fantasy final G1 | 7 | 3–8 | Ken Yukuhiro | 19–4 |
| Karlov final G4 | 13 | 1–13 | Seth Manfield | 2–16 |
| Karlov quarterfinal G4 | 21 | 1–20 | Seth Manfield | 3–13 |
| Phyrexia quarterfinal G5 | 26 | 1–12 | Reid Duke | 20–19 |
| Worlds 2017 final G2 | 14 | 1–11 | Javier Domínguez | 20–1 |
| Worlds 2026 quarterfinal G1 | 19 | 1–13 | Arne Huschenbeth | 20–15 |
| Worlds 2026 semifinal G4 | 17 | 1–16 | Stefan Schütz | 8–16 |

The browser checked opening hand counts and visibility, sampled card names
and battlefields, and verified that each game reappeared in History. The
2017 opener showed six and seven backs. Drake's opening six included one
named card. Kassis's rebalanced Adventurer and Drop resolved by name. Each
game stayed within the viewport, with zero page or console errors. The API
process refused imports of manabot, Torch, MLX and Etude, and would fail on
any call to construct a game through `managym.Env`. The browser results and
opening and finish screenshots are under `.runs/pro-games/pass10/`.

The public API matched its snapshot. All pro-game modules and both Arena
export paths imported with Torch and MLX blocked. The 26 focused corpus,
Arena conformance and package boundary cases passed, as did four Arena Watch
cases in MTG-666. The tactics tree matches the MTG-535 stack base.

## Pass 11

The migration replaced 30 empty looks with explicit turn entries or dropped
them after the preceding entry supplied the position. The remaining 133 looks
and all 641 narrated plays still use their original VOD seconds. The earlier
turn boundaries use already reviewed plays as anchors. Opening footage before
the first visible position stays in the play-by-play. Removing insertion
indexes changed display order, so the retained detail keys were adjusted to
point at the same observed cards.

Compared with `68329fb70`, all 163 former look positions agree on game turn,
active seat, phase, step, life totals, zone counts, and the multiset of visible
cards with their observed attributes. For a dropped look, the comparison uses
the position after the last entry at or before its VOD second. The nine logs
grew from 718,093 to 4,009,541 bytes and contain 879 GRE states.

`report` took about six seconds locally. It flagged 125 of 507 plays with
moves or life changes. In Worlds 2026 semifinal G4, erasing Schütz's 2374s
draw passes validation, while erasing Drake's 2385s draw fails the hand count
check at 2436s. The report shows where checks are missing. It measures whether
validation notices one erasure at a time.

| Game | GRE states | Academy stops | Unchecked plays |
|---|---:|---:|---:|
| Kaldheim upper final G1 | 103 | 84 | 9/54 |
| Neon Dynasty upper quarterfinal G1 | 181 | 146 | 15/112 |
| Final Fantasy final G1 | 41 | 34 | 8/28 |
| Karlov final G4 | 81 | 69 | 13/51 |
| Karlov quarterfinal G4 | 99 | 81 | 17/60 |
| Phyrexia quarterfinal G5 | 79 | 69 | 3/35 |
| Worlds 2017 final G2 | 72 | 52 | 3/28 |
| Worlds 2026 quarterfinal G1 | 90 | 80 | 3/51 |
| Worlds 2026 semifinal G4 | 133 | 112 | 54/88 |

Headless Chromium at 1280 × 800 opened each log from History with the card
sidecar on MTG-666 at `67db43774`. It stepped through all 727 stops and
checked the turn and active seat at each one. The first play in Phyrexia
moved Breeding Pool from Steuer's hand to the battlefield before the next
look. Opening hands, sampled cards, winners, final life totals and History
entries passed with zero browser console or page errors. No reader limit
surfaced through Neon Dynasty's 181 GRE states and 146 stops. The server
refused engine-game construction and imports of manabot, Torch, MLX and
Etude. Logs, screenshots and the check output are in `.runs/pro-games/pass11/`.

The pinned parser accepted all nine logs. All 26 focused corpus and Arena
export tests passed after restoring missing local test dependencies from the
lock. The public API matched its snapshot and every pro-game module and both
Arena exporters imported with Torch and MLX blocked.

## Pass 12

The nine transcripts use name-addressed card states in plays and looks.
All 155 index-keyed details migrated. The move audit reviewed all 641
plays. It moved the four-card draws and separate mill triggers to their
own steps in Kaldheim, separated the Army's growth from Mission's draws
in the Worlds semifinal, and put removal, triggers, and damage at the
corresponding plays in the other broadcasts. Cached frames at 231s and
338s show the same four Huschenbeth lands in the Worlds quarterfinal.
The Seam Rip play no longer removes an unnamed land. The Karlov final
keeps Nielsen's 4737s draw in his turn and starts Manfield's turn at the
5120s look. Details without clear evidence, such as the name of the
fourth land in the Karlov final, stay unknown.

All 879 GRE states passed the pinned parser and projected to 785 Academy
stops through MTG-666 at `67db43774`. A per-object check of the GRE logs
counted a state when it showed an active player's tapped permanent and
that visible object's last recorded tap came from an earlier turn. The
same check found 148 of 879 states in the Pass 11 logs and zero of 879 in
Pass 12. The concept review reported 127 with an unretained probe.

Chromium stepped through all 67 Phyrexia stops and all 120 Worlds semifinal
stops. Breeding Pool moved from Steuer's hand to the tapped battlefield on
the first play and lost its tap marker when he began turn 3. The Army
displayed all thirteen sizes from 1/1 through 13/13 and was marked attacking
at the finish. Neither recording raised a browser console or page error.
The compiled logs, diagnostics and screenshots are under
`.runs/pro-games/pass12/`.

The erasure report now removes card states, moves and life changes together.
It found 234 of 587 plays with recorded changes that can be removed
individually without a validation failure. This includes attributes that
later looks can overwrite and does not measure placement accuracy.

| Game | Academy stops | Erasure unnoticed |
|---|---:|---:|
| Kaldheim upper final G1 | 98 | 22/70 |
| Neon Dynasty upper quarterfinal G1 | 162 | 46/130 |
| Final Fantasy final G1 | 35 | 8/29 |
| Karlov final G4 | 70 | 22/55 |
| Karlov quarterfinal G4 | 91 | 30/67 |
| Phyrexia quarterfinal G5 | 67 | 11/42 |
| Worlds 2017 final G2 | 58 | 12/36 |
| Worlds 2026 quarterfinal G1 | 84 | 11/57 |
| Worlds 2026 semifinal G4 | 120 | 72/101 |

The 24 transcript checks and the framework-free package import check passed.
The public API matched its snapshot.

## Pass 13

All nine transcripts were re-admitted and compiled through the CLI. The
Worlds 2017 gap still opens with two tapped creatures. Their attributes now
use the look's card state rows. Later zone listings carry forward state for
matched printings, including duplicates in visible order. Every play's
recorded attributes appear beside its moves in the readable transcription.

All 879 GRE states passed the pinned parser. The only differences from Pass
12 are 26 attack flags removed across 18 snapshots after nine combat turns,
and 32 tap flags restored across the Worlds semifinal looks and later
snapshots. The 2638s look keeps both Llanowar Elves and Mightform Harmonizer
tapped. The 2891s look keeps the Harmonizer tapped until Drake's next turn.
The rest of the GRE payload matched field for field.

| Game | Pass 12 bytes | Pass 13 bytes | Delta | Unconfirmed moves or life | Card state only |
|---|---:|---:|---:|---:|---:|
| Kaldheim upper final G1 | 448,791 | 448,715 | −76 | 13/61 | 9 |
| Neon Dynasty upper quarterfinal G1 | 1,100,023 | 1,099,719 | −304 | 29/113 | 17 |
| Final Fantasy final G1 | 140,859 | 140,859 | 0 | 7/28 | 1 |
| Karlov final G4 | 348,684 | 348,684 | 0 | 18/51 | 4 |
| Karlov quarterfinal G4 | 456,592 | 456,592 | 0 | 23/60 | 7 |
| Phyrexia quarterfinal G5 | 316,321 | 316,321 | 0 | 7/38 | 4 |
| Worlds 2017 final G2 | 210,986 | 210,986 | 0 | 10/34 | 2 |
| Worlds 2026 quarterfinal G1 | 436,098 | 436,098 | 0 | 8/54 | 3 |
| Worlds 2026 semifinal G4 | 597,428 | 597,332 | −96 | 57/86 | 15 |
| Total | 4,055,782 | 4,055,306 | −476 | 172/525 | 62 |

Academy at `67db43774` opened the semifinal from History with the card table.
Headless Chromium stepped through all 120 stops. The three attackers were
visible at 2589s and 2616s and cleared on the 2619s cast. The three tap markers
survived the listing at 2638s, and the Harmonizer's tap survived the 2891s
listing. The final position showed Schütz winning. The browser recorded zero
console or page errors. The server rejected imports of manabot, Torch, MLX
and Etude, and any attempt to construct a rules-engine game.

The transcript suite and the framework-free import check passed all 25
focused tests. The public API matched its snapshot. The tactics tree matched
the shared MTG-535 base. The compiled logs, report and screenshots are under
`.runs/pro-games/pass13/`.

## Pass 14

The Kaldheim move at 314s names the second Enforcer. The first remains a
tapped 3/2 through the 315s look and its tap state clears at the 319s turn
entry. The two Neon Dynasty moves and the Karlov quarterfinal move name
copy 1. All nine transcripts validate and the three affected Markdown
files show those copy numbers.

All nine Arena logs, totaling 879 GRE states, passed the pinned parser.
Eight logs are byte-identical to Pass 13. The Kaldheim log corrects the
Enforcer's tap flag at 314s and 315s and keeps the surviving card in its
earlier battlefield order through the finish. Zone membership, object IDs
and other state fields match Pass 13. The erasure report now counts
171/525 unconfirmed moves or life changes, down from 172/525. The removed
item is Neon Dynasty's 494s Goblin removal. It still counts 62 plays with
only card state.

Academy at `67db43774` opened Kaldheim from History with the card table.
Chromium stepped through all 98 positions. It showed two Enforcers before
combat damage, one tapped Enforcer at 314s and 315s, and one with no tap
marker at 319s. It showed Huschenbeth winning and recorded zero browser
console or page errors. The server ran with training imports and engine
game construction disabled. The logs, report and screenshot are under
`.runs/pro-games/pass14/`.

The transcript and framework-free import checks passed all 26 tests. The
public API matched its snapshot.

## Pass 15

Across nine games, the report counts 200 of 525 moves or life changes seen
by a look, 153 needed by a later play, and 172 unconfirmed. It counts 62
state-only plays separately. Kaldheim upper final G1 shows 41 seen, 7
needed, and 13 unconfirmed of 61.

The shared copy selector accounts for the difference from the strict
ordinal baseline of 201 seen, 153 needed, and 171 unconfirmed. Erasing the
97s combat damage in Worlds 2017 leaves two identical Khenras. The 103s
look can now address the first copy, and the 109s camera gap resets the
position. Four other trials reach a later rejecting play after passing a
card-state update that previously required `nth`.

All nine CLI compiles match Pass 14 byte for byte, retaining the 879 GRE
states previously checked in Academy. All 27 transcript and framework-free
import checks passed, including the pinned parser and the draw, land drop,
and life-look regression. The public API matched its snapshot. The report
and compiles are under `.runs/pro-games/pass15/`.
