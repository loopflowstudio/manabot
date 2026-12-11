# v0.3.4

## managym

- More than 4,380 cards are playable across 155 set files. Coverage completes Aetherdrift (`DFT`), Edge of Eternities (`EOE`, including Stellar Sights and Special Guests), Tarkir: Dragonstorm (`TDM`), and the Lorwyn Eclipsed (`ECL`, 268/268) and Secrets of Strixhaven (`SOS`, 266/266) main sets. Star Trek (`TRK`) reaches 251/306. `TDM` and `SOS` gain Play Booster collation, and the `MSH` and `SPM` collations are validated against 17Lands.
- New rules support includes suspend, harmonize, endure, mobilize, behold, renew, conspire, embalm, miracle reveals, dilemma choices, and chosen-source damage prevention.
- The built-in heuristic and Academy read legal decisions directly from a viewer-safe `DecisionView`. Frequently used engine structs are smaller, and the card catalog has its own allocator heap.
- Academy replays MTG Arena logs (`mtg_arena_log`) even when cards are missing from the engine catalog. The board displays granted abilities and player protections as card text.
- Academy search accepts v11 `ObservationLayout` or Scene `DecisionFormat` with `DecisionRows`.

## manabot

- The hosted default on `policies.manabot.gg` is the 19.0M SwiGLU Scene policy `w256l12-p6.2026-12-10@u1500-ema` (75.31% ± 1.60% vs. `native-v4` on 160 held-out TLA deals). `managym play` loads it on MLX or Torch with `manabot>=0.3.3`.
- On `0.3.0`–`0.3.2`, the first default launch downloads the 73 MiB checkpoint and exits with a compatibility error. Subsequent launches with that cache play against Heuristic. On any `0.3.x` release, select the previous policy with `managym play --opponent tla-trophies-tau-x2-1000`.
- Scene search works on Torch and MLX in Academy Play, Watch, and Analysis, in `flat_mirror`, `mirror_tree`, and PUCT evaluation, in Forge search, and in pure and hybrid Expert Iteration. With `manabot>=0.3.4`, search the hosted policy with `managym play --opponent manabot --decklists open --search '{"rollouts":64,"depth":12}'`.
- `tla_trophy.settings` defaults to the Scene `W384L12_P6` (`tla-v4`) recipe with EMA export and memory-capped micro-batching. Published v11 flat observation and model APIs emit `DeprecationWarning` ahead of removal in `0.4.0`. Pass `scene=None` on `0.3.4` to keep running v11 recipes. Historical v11 checkpoints rebind renamed crew/saddle and web-slinging tokens.
- A single registry covers nine Limited 17Lands trophy pools (`FDN`, `VOW`, `FRA`, `TLA`, `FIN`, `TMT`, `MSH`, `HOB`, `SPM`). Curriculum training reports progress by cohort, adds an observe-only paired-deal probe, and supports warmup-stable-decay learning rates (`WsdSchedule`).

`manabot==0.3.4` installs the matching `managym==0.3.4` engine.
