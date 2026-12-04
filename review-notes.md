# Ship-review feedback (2026-12-02)

## Verbatim words (Jack Heart, 2026-12-02)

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

> Then lets look at 17lands data. theres a lot of games uploaded there, but theyre not all public by default. but i know e.g. i think chord-ocalls might make his games public? What are the best places we can look to gather 17lands games from known good players.

> i like arne and eli over  yuta and paulo

> lets start with:
> HamTV
> Alex
> LSV
> JustLolaMan
> Dafore
> Haumph
> thats pletny

## Reading

- Do not deliver PR #669's current 17Lands lethal-cut prototype.
- **MTG-539 (replanned from `plan`):** 10-player premiere on-camera catalog + internet chatter ranking + full game transcriptions (~5 games each, ~50 games total), no puzzle conversion yet:
  1. Jean-Emmanuel Depraz (JED)
  2. Nathan Steuer
  3. Javier Domínguez
  4. Seth Manfield
  5. Stefan Schütz
  6. Simon Nielsen
  7. Ken Yukuhiro
  8. Reid Duke
  9. Arne Huschenbeth
  10. Eli Kassis
- **Child Task under MTG-539:** Gather public 17Lands games (`user_history`, `/details/`, `/history/` shared links) from 6 known top Limited players — HamTV, Alex Nikolic (`chord_o_calls`), LSV, JustLolaMan, Dafore, and Paul Cheon (`Haumph`) — and normalize full game logs without puzzle conversion yet.

## Additional verbatim words (Jack Heart, 2026-12-02)

> i would also take nequam/goldslime, eken, nlaframbroise, and JiRock in cube especially
> im not really sure how to to identify good games from the 17lands data

Steered child Task MTG-665 with the 4 added Cube players (10 total) and explicit game-selection criteria.

## Success criterion (verbatim, Jack Heart, 2026-12-02)

> i would say its a success if we can [1] turn those games (17l + top player transcirpts) into arena game logs and [2] watch those games in academy, even independent of whether the engine can replay them

Steered MTG-539 and MTG-665 to target MTG Arena game log format ([1]), and filed a child Task under MTG-539 to watch Arena game logs in Academy independent of managym replay ([2]).

> i want to prove out the pipeline and make sure we can look at these games befoer we try to craft it into a full eval actually

## Additional verbatim words (Jack Heart, 2026-12-02)

> veveil is good enough
> also i am willing to pay for alexs payteo

Steered and resumed child Task MTG-665 to include Veveil#04357, unblock Pass 4 card metadata via Scryfall bulk data + 17Lands public S3 cards.csv, and keep Alex's sources.json entry ready for his Patreon user_history link once Jack provides it.
