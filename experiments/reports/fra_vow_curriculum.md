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

- **2026-12-04 (`0ee614d7ffec`):** Initial launch of `fra-vow@40902` and `curriculum-s1-fdn@40902` on `rp-pro6000-s8-5c12f36fe9e7`. `curriculum-s1-fdn@40902` succeeded at `u100` (`~$0.38`, 2/4 attempts). `fra-vow@40902` failed at `u1` (`~$0.09`, 1/6 attempts) with missing v11 runtime program tokens `(1, 0x6317e6a4)` (`Structure("/EntryChoice::Number")`) and `(3, 0x08c00736)` (`Variant("EntryChoice::Number")`) from `By Invitation Only` / `ChooseValue` suspension; filed and ran [MTG-736](loopflow://manabot/task/MTG-736) (`code`, `auto: on`).
- **2026-12-04 (synced `MTG-736` `d24af85f29`):** Attempt 2 of `fra-vow@40902` (`--resume` at `602261732ea9`) failed before update 1 because `MTG-736` expanded the v11 runtime program-token lookup buffer (`2,939 → 3,195` keys) and `resume_buffers` refuses in-place resume across a changed lookup table. Restarted `fra-vow` cleanly on seed `40903` (`fra-vow@40903`) and queued `curriculum-s2-vow@40902` (warm-Adam fork from `curriculum-s1-fdn@40902`'s `00000100-learner.safetensors`, verified locally via `read_pretrained_learner`) into idle `colab-l4-4x-s2` slots, plus `mini-r2` held-out evals (`evals-fca9ea7ad9f3`) for `curriculum-s1-fdn@40902`.
- **2026-12-04 (`5108235bee`, bug #2 caught):** Both `fra-vow@40903` (`u31`, 7,952 completed games, `~$0.12`) and `curriculum-s2-vow@40902` (`u3`, 593 completed games, `~$0.12`) failed with the same new vocabulary error: `missing keys: (7, 0x000005e6)` (`(TokenKind::DefinitionRef, 1510)` = `vow.stitched_assistant`). Reproduced deterministically: `Mirrorhall Mimic` (transforming DFC) copying `Stitched Assistant` (`copy_overrides_faces == true`) and self-exploiting into LKI during the `Scry 1` trigger causes `ContentPack::object_row` to set `back_face: Some("Stitched Assistant")`, missing `catalog_copiable_row`, falling back to `append_definition`, and emitting an unregistered `DefinitionRef`. Filed and started auto-mode Task [MTG-746](loopflow://manabot/task/MTG-746) (`engine` Wave, `code` Graph) + wrote `/5whys` note.
- **2026-12-04 (cherry-picked `MTG-746` fix `3f101bcb65` + `1206a12153`):** Verified 100% identical lookup buffers and `card_digest` plus passing `test_copy_override_vocabulary.py` and `test_effect_vocabulary.py`; resuming `fra-vow@40903` (from `u31`) and `curriculum-s2-vow@40902` (from `u3`) in place on `colab-l4-4x-s2`.
