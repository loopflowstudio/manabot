# v0.3.3

## managym

- Card coverage doubles past 3,270 playable cards (71% of post-rotation Standard), completing The Hobbit (`HOB`), Final Fantasy (`FIN`, including melds and Sagas), Marvel Super Heroes (`MSH`), Spider-Man (`SPM`), and Teenage Mutant Ninja Turtles (`TMT`, including `PZA` and 17Lands-fit boosters), alongside substantial Aetherdrift (`DFT`), Lorwyn Eclipsed (`ECL`), Secrets of Strixhaven (`SOS`), and Edge of Eternities (`EOE`) batches — adding Sneak, Class levels, Speed, Crew/Saddle, Exhaust, Warp, Station, Blight, Vivid, Job select, Phyrexian mana, Prepared, Converge, Opus, Web-slinging, and seeded per-set booster collation.
- All card, token, emblem, and meld definitions move from 17 Rust crates into authoring JSON files under `managym/cards/data/` compiled into zero-copy binary blobs at build time, speeding up cold catalog startup and halving rules-type rebuild times with identical world digests.
- Major rules unification and search speedups: CR-faithful `AlternativeCost`, `AdditionalCost`, and `ManaPaymentAssists` separation, direct permanent status and designation fields (`phased_out`, `class_level`, `designations`), copy-on-write `Game::clone_branch`, narrowed `TrackedState` invalidation, pre-bucketed interchangeable-object pruning, automatic mana payment in search rollouts, and stable replay/receipt fingerprints across unrelated card additions.
- Academy displays blocker thresholds, power-up counts, and player effects on the board, and Scene observations surface graveyard cards discarded this turn.

## manabot

- Scene policy batch preparation moves into Rust (~10× faster than NumPy), card rules encode in a single batched pass per forward, and CUDA BF16 collection and learning compile Scene's program encoder and board scorer; Apple Silicon evaluation and Academy run Scene checkpoints directly on MLX Metal.
- Self-play supports scheduled deck mixes (`group_weights`, `same_group_prob`) without restarting training, warm-forking Scene checkpoints with preserved Adam state and EMA age (`DampedPolicyLearning` EMA default `0.99`), and optional SwiGLU backbone and critic clipping stabilization.
- Evaluation consolidates onto one vector runner, adds a 115-position proof-checked tactics benchmark, headless Forge AI cross-engine refereeing, end-of-turn search teacher scoring, and Etude SDK `0.7.0`.

`manabot==0.3.3` installs the matching `managym==0.3.3` engine.
