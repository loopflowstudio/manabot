# Questions and assumptions (MTG-545)

Choices made with nobody present; each is reversible.

- **Deck enters the head, not the encoder.** One encoder pass per root. The
  alternative (deck written into the observation's `decklists` rows) is the
  next thing to try if pass 1 shows no gain over the physical deal.
- **No Rust change.** Worlds are re-dealt with `materialize_sampled_hand` on
  the hypothesized branch (~1.8 ms extra per world). A native
  `hypothesize_decklist(hand=)` would save a clone.
- **Training uses closed games only**, as the brief says. Open games would
  give the same target and more data; left out.
- **Buffer default 512 games × 8 roots per seat (~40 MB)** and it is saved in
  continuation state. Rebuilding it from the journal on resume would make
  state smaller but resume inexact.
- **Predictor encoder defaults to 64 wide, 2 layers**, independent of the
  policy's size.
- **New experiment file** `experiments/hand_belief.py` rather than a fourth
  subcommand in the 982-line `experiments/deck_belief.py`.
- Is the encoder container writable under a tensor prefix with the existing
  policy checkpoint code, or does it need its own writer? Not read yet;
  pass 1 settles it.
- 2 of 40 re-dealt worlds in the first probe raised a `TypeError` that was
  not traced. Pass 2's materialization counter will show whether it is real.
