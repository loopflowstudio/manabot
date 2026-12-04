# Direction for replanning MTG-539 (from ship-review, 2026-12-02)

PR #669 built a 17Lands turn-end-snapshot lethal-cut ingester (8 emitted mid-turn trailing cuts from 921 mythic TLA games; 0 verified from 4 Wayback Pro Tour articles). At `ship-review`, this did not achieve the goal and is sent back to `plan`.

## Verbatim direction (Jack Heart, 2026-12-02)

> i dont think this is realy achieving what i was looking for. lets target this instead.  
>
> Lets identify the 10 best players of the last ten years:
>
> - JED
> - Nathan Steuer
> - Javier Dominguez
> - Seth Manfield
> - Stefan Schutz
> - Simon Nielsen
> a few more
>
> then lets try to find all the premiere games they've played on camera and see if we can at least start with just getting a full game transcription of at least ~5 games a piece, trying to identify chatter on the internet about which games were particularly interesting dont worry about turning into puzzles yet.

> i like arne and eli over  yuta and paulo

## Requirements for the revised plan

1. **Fixed 10-player roster (2016–2026):**
   1. **Jean-Emmanuel Depraz (JED)**
   2. **Nathan Steuer**
   3. **Javier Domínguez**
   4. **Seth Manfield**
   5. **Stefan Schütz**
   6. **Simon Nielsen**
   7. **Ken Yukuhiro**
   8. **Reid Duke**
   9. **Arne Huschenbeth**
   10. **Eli Kassis**

2. **Premiere on-camera game catalog (all 10 players):**
   - Enumerate premiere on-camera appearances for each of the 10 players across the last ~10 years (World Championships, Pro Tours, Mythic Championships, Arena Championships, etc.).
   - Record structured metadata for each match/game: event, date, format, round, players, opponent, official YouTube/VOD URL + match/game timestamps, and official 75-card decklist links (Magic.gg / Melee / MTGTop8) where available.

3. **Internet chatter discovery & interest ranking:**
   - Search and record community discussion (Reddit `r/spikes` & `r/magicTCG`, YouTube comments, MTG strategy/coverage articles, X/Twitter mentions where accessible) to identify which on-camera games were widely discussed as particularly interesting, skill-testing, or memorable.
   - Store citations/links and brief quotes/reasons alongside catalog entries so game selection is grounded in real community signal.

4. **Full game transcriptions — target at least ~5 games per player (~50 games total):**
   - Build a reproducible pipeline and output a clean corpus of **full turn-by-turn game transcriptions** for at least ~5 standout on-camera games per player.
   - Combine official decklists, YouTube transcripts/captions, selective keyframes (`yt-dlp` + `ffmpeg`, installed locally), and written coverage where available.
   - Each transcription should capture structured JSON + readable play-by-play: metadata, both 75-card decklists, opening hands/mulligans when visible (e.g., Arena UI / broadcast hand overlays), turn-by-turn draws, land drops, spell casts, targets, triggers, combat declarations/blocks, life totals, VOD timestamps, and explicit visibility/uncertainty markers where information is hidden or unverified.
   - **Do NOT turn games into `managym` puzzles yet.** No `managym` state injection, no puzzle proofs, no `MTG-535` `Position` conversion.

5. **Clean replacement of the rejected prototype:**
   - Replace/remove the earlier 17Lands lethal-cut puzzle prototype and revert PR #669's unneeded edits to shared `manabot/tactics/` files (`proof.py`, `validation.py`, `play.py`, `ladder.py`, `position.py`, `admission.py`, `admitted.json`) that are no longer needed now that this Task focuses on full pro-game cataloging and transcription rather than puzzle proofs.
   - Keep zero GPU spend (local CPU, `yt-dlp`, `ffmpeg`, web/transcript/vision tooling only) and stay Torch-free / off the published `manabot` API.

6. **Parallel child Task (17Lands public games from 6 top Limited players):**
   - Gathering public 17Lands games from HamTV, Alex Nikolic (`chord_o_calls`), LSV, JustLolaMan, Dafore, and Paul Cheon (`Haumph`) is split into a dedicated child Task under `MTG-539` so both tracks move in parallel cleanly.
