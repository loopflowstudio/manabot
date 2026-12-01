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
- **Keep the live chooser's recent events in search.** The v11 default layout
  reads recent events from the latest step and the fixed-seat view omits them.
  Scalar Python environments enable the existing event retention used by
  vector decision observations. The decision-memory guard reads the capture
  setting so a new game with zero records still qualifies.
- **Archive rows and interned prefixes per game.** Evicting a game releases
  the batch and its memory. The warmup counts games with usable hand targets
  across the run. The saved cursor visits older backlog before a new attempt's
  journal, regardless of shard filenames.
- **Use float32 for the MLX hand predictor.** The hand trainer shares the
  policy learner's Adam implementation and configures decoupled weight decay
  and epsilon to match Torch AdamW. The existing canonical map packs the
  encoder's projections for both weights and moments.

On the authored TLA root at seed 7, the local debug extension completed all
96 playouts in each arm (8 decks × 4 rollouts × 3 offers). The native deal arm
took 21.76 s and the predictor arm 24.39 s. This is elapsed time for two
different sets of playouts on one root.

The default TLA replay buffer held 7,908 roots from 512 pilot games without
decision memory. Journal replay took 259.56 s on the local debug extension.
The 3.32 MiB archive took 0.67 s to write and 0.35 s to restore.

On the local Metal device, the Torch-written TLA pilot matched Torch CPU to
4.77e-7 maximum absolute log-probability error over 16 replayed roots. With
250 roots from the first 16 pilot games retained, two default-size fitting steps
(16 roots, two prefixes per root) took 0.26 s after replay and reported mean
cross-entropy 2.798296. A separate Etude CPU smoke resumed the same self-play
run on Torch, MLX, and Torch, saving one hand optimizer step per update.

- **Concept review 2 choices (taken headless, recorded in the plan's For review):**
  drop the format lock before v1 ships (1a; persisted once shipped), exclude
  unread `name_candidates` (2a), weight the loss by hidden hand size (3a),
  over-capacity search roots use the native deal (4a). Rerun the 1,200-game
  held-out pilot after passes 5-6 so the report matches the shipped model.

- **Pass 5 checkpoint and archive choices.** SHA-256 hashes the exact file
  loaded by either backend. The header records model and observation settings
  and rejects format-bound draft checkpoints. An archive stores one key list
  per game with ragged root counts. Playable cards take priority over tokens
  with the same catalog name, matching native deck admission.

Pass 5 smoke used seed 0, 64 closed TLA training games, 50 CPU updates and
24 held-out games. All 362 roots scored exact multiset likelihood and all
362 samples materialized. Overall nats per card were 2.2327 physical, 2.1027
learned and 2.1048 shuffled. The 1,200-game pilot remains in Pass 6.

On one replayed held-out root, median Torch CPU encode over 20 measurements
was 2.21 ms with catalog caching and 9.02 ms with selected programs encoded on
each call. Torch CPU and MLX Metal differed by at most 2.4e-7 in finite
next-card log probabilities on that root. Torch and MLX saved the same
trainable tensor names. Their Adam state round-tripped exactly, with Torch
allocating moments lazily for optional encoder branches used by a batch.

- **Repeat the full pilot on CPU with seed 0 and 96 held-out games.** This
  matches the first full pilot's device and splits. The training and held-out
  journals were byte-identical to that run. The report records the current
  checkpoint's likelihood and the seed 7 demo.

- **Match both decision-memory capture settings.** The existing native
  getter reports capture enabled even when only `decision_memory_include_own`
  was supplied at construction. The second getter reads the live game's
  own-choice setting, including when no choices have been logged yet.

- **Concept review 3 choices (headless, recorded in the plan):** finish
  `ObjectEncoder` by skipping every policy/value module (1a), fix all three
  program-cache issues together (2a), reject open decklists for both
  `hand_belief` and `deck_belief` in `SelfPlay.valid_settings` (3a).

- **Enter evaluation mode for scoped MLX policy inference.** Collection
  uses the catalog cache on the live policy between updates. The inference
  scope restores the policy's previous training mode when it closes.

- **Concept review 4 choices (headless, recorded in the plan):** MLX matches
  Torch's inference cache lifetime, with a train-mode refusal in
  `cache_programs` and a stale-weight check on reuse (1a). `train_steps` ends
  in `eval()` (2a).

- **Keep MLX parameter array references for cache identity.** A local probe
  reused a Python array ID after two evaluated replacements. Compare live
  references by identity through the compute casts and release them when the
  cache or scope closes.
- **Let `prepare_inference()` enter evaluation mode before casting weights.**
  This keeps the fixed-weight setup callable on a freshly assembled policy.
  A live inference scope rejects a switch back to training mode.

- **Share the journal update across Torch and MLX.** The backend entry points
  both call the same warmup, replay and accounting code. Each trainer owns
  its seeded optimizer update. A two-game CPU smoke crossed the 16-root
  encoding batch boundary and materialized all 32 sampled hands.
