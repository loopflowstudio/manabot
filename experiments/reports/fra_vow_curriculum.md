# FRA+VOW bug-hunt and 4-set expanding curriculum probe (400 updates)

**Exploratory.** This 400-update `tla-v3` (`w384l8`, seed `40902`) trial stress-tests all newly playable Reality Fracture (`FRA`) and Innistrad: Crimson Vow (`VOW`) cards in self-play and held-out evaluation to surface engine, rules, or observation-capacity bugs, and gathers initial cross-set signal to design a follow-up 4-set curriculum study across `FRA`, `VOW`, `TLA`, and `FDN`.

## Design and assumptions

- **Recipe:** Standing `tla-v3` from scratch (`w384l8`, `6×64` heads, `ffn=1536`, QK-RMSNorm, `logit_z_loss=1e-4`, `epochs=1`, `minibatch_rows=256`, `bf16` on CUDA, `IterationSchedule(steps=4000, reference_steps=10_000)`, `max_facts=2048`, `streams=256`, `transitions=64`, `rows=512`, `workers=4`, `threads=2`, closed decklists, raw checkpoints every `100` updates, `GameErrorPolicy(threshold=0.25, window=100, warmup=100, max_game_actions=40_000, recover_capacity=True)`).
- **Arm 1 (`fra-vow`, 400 updates):** 50% FRA / 50% VOW per seat via `UniformDecks.group_sizes`.
- **Arm 2 (`curriculum`, 4 × 100 updates via warm-Adam learner milestones):**
  1. `curriculum-s1-fdn` (`u0–100`): 100% FDN
  2. `curriculum-s2-vow` (`u100–200`): 50% FDN / 50% VOW (warm-Adam fork from `s1` `00000100-learner.safetensors`, holding `tla-v3` `u101` rates)
  3. `curriculum-s3-fra` (`u200–300`): 33% FDN / 33% VOW / 33% FRA (warm-Adam fork from `s2`, holding `u201` rates)
  4. `curriculum-s4-tla` (`u300–400`): 25% FDN / 25% VOW / 25% FRA / 25% TLA (warm-Adam fork from `s3`, holding `u301` rates)
- **Evaluations:** Every checkpoint against `native-v4` heuristic (`max_actions=64`, `first-legal`) on all four held-out sets (`FRA`, `VOW`, `TLA`, `FDN`) over 32 paired crossed deals (`128` games/set), plus 128 extra deals (`160` deals / `640` games total) at each arm's `u400` endpoint, and 32 crossed deals head-to-head (`fra-vow` vs `curriculum-s4-tla`) per set at `u400`.
- **Frozen 90/10 pool corpora (`SPLIT_RULE = "mtg-282-held-out-v1"`, 100% playable across all four sets):**
  - `FRA` (`experiments/data/fra/pools-v1/corpus.json`): `5,158` train / `573` held-out (`5,731` PremierDraft trophies, 0 unsupported).
  - `VOW` (`experiments/data/vow/pools-v1/corpus.json`): `9,633` train / `1,070` held-out (`10,703` PremierDraft trophies, 0 unsupported).
  - `TLA` (`experiments/data/mtg409/pools-v2/corpus.json`): `7,859` train / `873` held-out (`8,732` PremierDraft trophies, 0 unsupported).
  - `FDN` (`experiments/data/mtg540/pools-v1/corpus.json`): `14,899` train / `1,655` held-out (`16,554` PremierDraft trophies, 0 unsupported).

## Runs

_Pending launch._
