# Questions and assumptions (MTG-545)

Choices made with nobody present; each is reversible unless marked.

- **Deck enters the head, not the encoder.** One encoder pass per root. The
  alternative (deck written into `decklists` rows) is next if pass 1 shows no
  gain over the physical deal.
- **One engine change:** `Env.flat_mc_scores_fixed_world`, required because
  `flat_mc_scores` re-deals the world. It also changes existing
  `closed_flat_mc_scores` numbers for the same seed.
- **Checkpoint layout is persisted once shipped (not freely reversible):**
  own `opponent-hand-predictor/v1` file, unprefixed encoder names, `hand.`
  head. Alternative: `encoder.*` prefix.
- **Roots with foretold / face-down exile / retained selection** use the native
  deal in search and are skipped in training; bearer-count floors in `avail`
  are the alternative.
- **`HandDraw` (counts only)** instead of `HandSample` with an ordered-draw
  log-probability.
- **Memory-trained predictor on a memoryless `Env` raises**, rather than
  scoring blank memory with a counter.
- **Training uses closed games only**, as the brief says.
- **Buffer default 512 games × 8 roots per seat**, saved in continuation state.
- **Predictor encoder defaults to 64 wide, 2 layers, 4 heads.**
- **New experiment file** `experiments/hand_belief.py`.

- **Size the program pass to the format and the current observation.** Torch
  shares policy preparation and adds the format's definitions to the referenced
  programs, keeping one card GRU pass.
- **Memory-enabled encoders retain the configuration's required policy FiLM
  setting.** The unused layer is frozen and excluded from the checkpoint.
- **Count and skip sampled roots that exceed the observation layout.** The
  1,200-game pilot reached 66 continuation relation rows with a native capacity
  of 64. Preserve the typed error at the encoder and keep replaying the game.
