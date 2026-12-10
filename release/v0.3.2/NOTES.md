# v0.3.2

## managym

- Full Innistrad: Crimson Vow (`VOW`), Reality Fracture (`FRA`, including Special Guests and `Limited.of_boosters(["fra"])` Play Boosters), the remaining Foundations (`FDN`) Special Guests, and initial Hobbit (`HOB`) card batches are playable, adding daybound/nightbound, Blood tokens, exploit, cleave, disturb, training, player Auras, amass, and alternative casting and attachment rules.
- All 278 Comprehensive Rules worked examples are accounted for in engine tests. Resolving stack abilities continue through their final step (CR 608.2), empty declare-blockers and combat-damage steps are skipped when nothing attacks, Delve mana payment no longer hangs on graveyard-reading boards, and the default observation fact limit is raised to 2,048.
- Runtime v11 program tokens are derived from exhaustive witnesses and double-faced copy records omit overridden back faces, preventing missing-vocabulary failures during self-play and evaluation.
- Academy batches search across worlds with Quick and Thorough presets, records public between-decision game history, and validates WebSocket origins.

## manabot

- Torch is the training backend (CUDA self-play enables Inductor `torch.compile`, aligned `bf16`, and fused Adam by default; MLX stays available for fast Apple Silicon evaluation), and evaluation, search, and Academy share one fixed-weight policy path.
- Self-play keeps warm-Adam learner milestones by default and forks them cleanly across card additions and token renames or removals. `UniformDecks` supports balanced multi-set deck sampling via `group_sizes`, and saved runs record full settings and inputs for reproducible recovery.
- Adds the Scene policy input with card rules stats and disclosed sideboards, per-update peak VRAM reporting, and exact-build replay for failed self-play games.

`manabot==0.3.2` installs the matching `managym==0.3.2` engine.
