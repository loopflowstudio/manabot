# v0.3.4

## managym

- Card coverage expands past 4,380 playable cards across 155 set files, completing Aetherdrift (`DFT`), Edge of Eternities (`EOE`, including Stellar Sights and Special Guests), and Tarkir: Dragonstorm (`TDM`, with Play Booster collation), closing the Lorwyn Eclipsed (`ECL`, 268/268) and Secrets of Strixhaven (`SOS`, 266/266, with Play Booster collation) main sets, reaching 251 of 306 Star Trek (`TRK`) cards, and adding 17Lands-validated `MSH` and `SPM` booster collations — alongside suspend, harmonize, endure, mobilize, behold, renew, conspire, embalm, miracle reveals, dilemma choices, and chosen-source damage prevention.
- Built-in heuristic play and Academy's decision surface read the current decision natively through a viewer-safe `DecisionView` without constructing v11 observations, while hot-path engine structs shrink and the card catalog moves onto a dedicated allocator heap.
- Academy imports and replays MTG Arena game logs (`mtg_arena_log`) without requiring their cards in the engine catalog, renders granted abilities and player protections as card text, and accepts either v11 `ObservationLayout` or Scene `DecisionFormat`/`DecisionRows` through one unified `managym.search` seam.

## manabot

- The hosted default on `policies.manabot.gg` is now the 19.0M SwiGLU Scene policy
  `w256l12-p6.2026-12-10@u1500-ema` (75.31% ± 1.60% vs. `native-v4` on 160
  held-out TLA deals). `managym play` loads it on Apple Silicon MLX or Torch
  with `manabot>=0.3.3`. Scene search requires `manabot>=0.3.4`.
- On `0.3.0`–`0.3.2`, the first default launch downloads the 73 MiB checkpoint
  and exits with a compatibility error. Once the checkpoint is cached,
  subsequent default launches play against Heuristic. To play the previous
  hosted policy on any `0.3.x` release, run
  `managym play --opponent tla-trophies-tau-x2-1000`.
- Scene checkpoints reach search parity across Academy Play, Watch, and Analysis (`managym play --opponent manabot --decklists open --search '{"rollouts":64,"depth":12}'`), `flat_mirror` / `mirror_tree` / PUCT evaluation, Forge search, and pure/hybrid Expert Iteration on Torch and Apple Silicon MLX.
- `tla_trophy.settings` defaults to the Scene `W384L12_P6` (`tla-v4`) recipe with EMA export and memory-capped Scene micro-batching. All published v11 flat observation and model APIs emit `DeprecationWarning` ahead of removal in `0.4.0` (pass `scene=None` on `0.3.4` to keep running v11 recipes).
- Adds a unified 9-set Limited 17Lands trophy pool registry (`FDN`, `VOW`, `FRA`, `TLA`, `FIN`, `TMT`, `MSH`, `HOB`, `SPM`), cohort-stratified curriculum telemetry with an observe-only paired-deal progress probe and Warmup-Stable-Decay (`WsdSchedule`) learning rates, and historical v11 token rebinding for crew/saddle and web-slinging renames.

`manabot==0.3.4` installs the matching `managym==0.3.4` engine.
