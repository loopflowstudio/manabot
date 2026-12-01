# Open questions (MTG-578)

Slice 5 choices, each reversible:

- Bloodvial Purveyor's "Blood token defending player controls" counts the
  Blood tokens of the attacking player's opponents. The engine plays exactly
  two players (`setup.rs`), where the defending player is the nonactive
  player (CR 506.2). A multiplayer engine would need a defending-player scope.
- Voldaren Bloodcaster's "Whenever you create a Blood token" is a Blood token
  entering under your control: a token comes into being only by entering
  (CR 111.1) and cannot re-enter.
- Bloodcaster's "this creature or another nontoken creature you control dies"
  is two death triggers (`This`, and another nontoken creature), so a token
  copy of Bloodcaster still bleeds.
