# Bounded VOD extraction benchmark

The scale-up gate asked whether short clips and one targeted frame pass
recover the reviewed Duke–Steuer Game 5. The reference has 26 states and
58 plays across 12 turns, including the opening mulligans and the concession
at 5534s. [Reviewed play-by-play](../content/pro_games/readable/pt-phyrexia-2023/qf/duke-steuer/g5.md)

Sonnet read English captions and cached 720p JPEGs in eight independent
windows with 5s of frame context and 8s of caption context on each side.
Window boundaries in VOD seconds were 4820, 4925, 5042, 5138, 5222, 5310,
5400, 5468 and 5550. The reviewed finish supplied the approximate cutoff
because the catalog chapter continues through the postgame interviews. The
model received the players' seats and a structured output schema. The
reference transcript, winner, and registered decks were withheld. The
frame cache included dense samples acquired during the original review,
so uniform sampling may perform worse.

| Check | Bounded output against reviewed Game 5 |
|---|---|
| Opening | Recovered the 7/5 keep counts, all five of Steuer's kept cards, the two bottomed cards and his starting seat. At 5041s Duke's count was present, with no card identities in that state. An earlier frame named his seven. The first opening window labeled Duke the active seat and described a mulligan with a six-card draw. |
| Turns | The 5042–5138s window tracked turns 1–5. Later windows disagreed on turn ownership. The 5310–5400s window left Steuer active at 5397s, after Duke's turn began at 5376s. No draft recorded all 11 changes of turn. |
| Individual plays | Recovered Sylvan Scrying into Lotus Field, Aether Gust returning Dromoka to the library, and Big Score creating two Treasures and finding Creativity. Missed Steam Vents by name, the Lotus Field land drop and sacrifice trigger, the second Vizier cycle, and the Shark attack and damage. One Dromoka cast was placed at 5420s, when Duke responded with Big Score. |
| Finish | Recovered Creativity for two, the Wurm and Xenagos, Duke as winner, and the 20–19 totals. The final window omitted the attack, the Xenagos trigger, and the concession. Its 5534s description called the handshake an arm clearing cards. A direct check of the 5530s and 5534s frames showed the Wurm and Shark moving into combat, followed by the handshake with both life overlays intact. |

The eight calls returned 46 state rows and 88 play rows, of which 43 were
general observations, including commentary and repeats. Five rows were
explicitly tagged as turn changes and none as attack, damage or concede.
The raw counts include overlaps, timestamp errors and observations before the
first keep. They cannot serve as a recall score or be compiled as a game.
The calls reported $1.359701 in total and 310.953 seconds of summed request
duration. The previous whole-chapter draft produced 11 states and four
plays for $0.3341.

One targeted call read 17 frames covering Duke's first land, Steuer's
Lotus Field and the two Vizier cycles. It recovered the Lotus Field drop
and inferred the two-land sacrifice. It counted both cycles from the
overlays and identified Omniscience. It still could not identify Steam
Vents, the sacrificed lands, the cycle targets, or the second draw.
The extra call reported $0.266485 and 106.664 seconds, bringing the
new probe total to $1.626186. The combined probe failed the scale-up gate.
No candidate rows entered the corpus.

The committed pilot still validates and compiles on the normal CLI path.
All eight corpus tests passed with the pinned parser's dateutil package
supplied to the local environment using
`uv run --no-sync --with 'python-dateutil==2.9.0.post0' pytest -q tests/pro_games/test_transcript.py`.
The Torch-free import test and public API check passed.

Local evidence is under `.runs/pro-games/cache/review/`. The two probe
scripts are `bounded_probe.py` and `refine_probe.py`. Raw replies are in
`bounded/` and the underlying images are in `../frames/eFBR-fFpV5g/`.
