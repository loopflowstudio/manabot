# Arena Watch fixtures

- `client.log` contains two games cut from the Arena client. The cut keeps GRE
  board and result fields and replaces match identities.
- `17lands/` contains Dafore's public Powered Cube game and its card table,
  exported by MTG-665. The export labels the other seat Opponent. The test copy
  replaces the room user IDs and keeps the native game events.
- `broadcast/` contains a synthetic two-position game generated with the
  MTG-539 writer at `cf89b6322`. It exercises two recorded hands, an unobserved
  card, names in room metadata, and negative card IDs.
- `pro_games/` contains MTG-539's transcript-derived log of Reid Duke versus
  Nathan Steuer, Pro Tour Phyrexia quarterfinals, game 5. The board is sampled
  from the broadcast. This final pilot export includes observed token status,
  current power and toughness, and Thespian's Stage as a copy of Lotus Field.
  Its card table includes corpus-local Shark and Treasure IDs.
