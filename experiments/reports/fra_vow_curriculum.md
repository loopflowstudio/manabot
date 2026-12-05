# FRA+VOW bug-hunt and 4-set expanding curriculum probe (400 updates)

**Exploratory.** This 400-update `tla-v3` (`w384l8`, seed `40902` / `40903`) trial stress-tests all newly playable Reality Fracture (`FRA`) and Innistrad: Crimson Vow (`VOW`) cards in self-play and held-out evaluation to surface engine, rules, or observation-capacity bugs, and gathers initial cross-set signal to design a follow-up 4-set curriculum study across `FRA`, `VOW`, `TLA`, and `FDN`.

## Summary

- **Bug hunt succeeded and hardened `FRA` + `VOW`:** Self-play surfaced two real v11 runtime-vocabulary crashes early (`MTG-736` / PR #763 on `EntryChoice::Number` at `u1`, and `MTG-746` / PR #764 on `Mirrorhall Mimic` `copy_overrides_faces` emitting an unregistered `DefinitionRef` at `u31`/`u3`). After both fixes landed, all five completed runs played **216,555 self-play games** (`107,623` in pure `FRA+VOW`) and **8,336 held-out evaluation games** (`2,084` matches) with **zero rules, engine, or vocabulary errors**. Only **25 / 216,555 (`0.012%`)** self-play games hit `ObservationCapacity` (all 25 involved `FDN` decks and recovered cleanly under `recover_capacity=True`), and **8,335 / 8,336 (`99.988%`)** eval games completed validly (`1` truncated `FDN` game).
- **Strong positive transfer, no catastrophic forgetting, and clear `TLA` isolation:**
  - At `u400` (`32 + 128` held-out deals vs `native-v4`), `curriculum` (`FDN → +VOW → +FRA → +TLA`) scored **46.3% FDN / 44.4% VOW / 44.8% FRA / 36.1% TLA** (`42.9%` 4-set mean), improving or holding every earlier set as each new set entered.
  - `fra-vow` (`50% FRA / 50% VOW`, `u400`) scored **49.0% FRA / 48.4% VOW / 40.6% FDN (zero-shot) / 16.9% TLA (zero-shot)** (`38.7%` 4-set mean).
  - Direct `u400` head-to-head (`fra-vow` vs `curriculum-s4-tla`): `fra-vow` won **FRA** (`61.8% ± 10.9%`), virtually tied **VOW** (`51.3% ± 11.2%`), trailed on **FDN** (`44.6% ± 13.0%`), and lost decisively on **TLA** (`29.4% ± 10.8%`, `curriculum` **70.6%** after only 25 effective `TLA` updates).
- **Budget:** Total launcher spend was **`~$4.73`** (`$2.89` RunPod + `~18.43 CU (~$1.84)` Colab + `$0.00` owned `mini-r2` evals) against the `$25.00` cap.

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

- **2026-12-04 (`0ee614d7ffec`):** Initial launch of `fra-vow@40902` and `curriculum-s1-fdn@40902` on `rp-pro6000-s8-5c12f36fe9e7`. `curriculum-s1-fdn@40902` succeeded at `u100` (`$0.46`, 2/4 attempts). `fra-vow@40902` failed at `u1` with missing v11 runtime program tokens `(1, 0x6317e6a4)` (`Structure("/EntryChoice::Number")`) and `(3, 0x08c00736)` (`Variant("EntryChoice::Number")`) from `By Invitation Only` / `ChooseValue` suspension; fixed in `MTG-736` (PR #763).
- **2026-12-04 (synced `MTG-736` `d24af85f29`):** Attempt 2 of `fra-vow@40902` (`--resume` at `602261732ea9`, `$1.48` total across 2/6 attempts) failed before `u1` because `MTG-736` expanded the v11 runtime program-token lookup buffer (`2,939 → 3,195` keys) and `resume_buffers` refuses in-place resume across a changed lookup table. Restarted `fra-vow` cleanly on seed `40903` (`fra-vow@40903`) and launched `curriculum-s2-vow@40902` (warm-Adam fork from `s1` via `read_pretrained_learner`) on `colab-l4-4x-s2`, plus `mini-r2` evals (`evals-fca9ea7ad9f3`, `256/256` matches, `$0.00`) for `s1`.
- **2026-12-04 (`5108235bee`, bug #2 caught):** Both `fra-vow@40903` (`u31`, 7,952 games) and `curriculum-s2-vow@40902` (`u3`, 593 games) failed with `missing keys: (7, 0x000005e6)` (`(TokenKind::DefinitionRef, 1510)` = `vow.stitched_assistant`). Reproduced deterministically: `Mirrorhall Mimic` copying `Stitched Assistant` (`copy_overrides_faces == true`) and self-exploiting into LKI during `Scry 1` caused `ContentPack::object_row` to set `back_face: Some("Stitched Assistant")`, missing `catalog_copiable_row` and emitting an unregistered `DefinitionRef`. Fixed in `MTG-746` (PR #764).
- **2026-12-04 (`0faa5650f558`):** Cherry-picked the 4-file `MTG-746` fix (preserving byte-identical lookup buffers and `card_digest`) and resumed both `fra-vow@40903` (from `u31`) and `curriculum-s2-vow@40902` (from `u3`) in place on `colab-l4-4x-s2`. Both succeeded: `fra-vow@40903` reached `u400` (`~8.62 CU / ~$0.86`, 2/6 attempts) and `curriculum-s2-vow@40902` reached `u100` (`~9.81 CU / ~$0.98`, 2/4 attempts).
- **2026-12-05 (`285dfe3fb1a9`):** Versioned post-`MTG-746` eval tournaments to `fvc2-*` (avoiding `Environment.files` hash conflict with pre-fix `fvc-*` runs) and moved `s3`/`s4` from saturated Colab L4 onto RunPod `rp-l4-s2`. `curriculum-s3-fra@40902` (`$0.55`, 1/4 attempts) and `curriculum-s4-tla@40902` (`$0.40`, 1/4 attempts) both succeeded at `u100`. Owned `mini-r2` completed `evals-c57d06bf84a6` (`991/991` matches, `$0.00`) and `evals-912460c206de` (`837/837` matches, `$0.00`).
- **2026-12-05 (follow-up control):** Added `uniform-4set@40902` (`25%` FDN / `25%` VOW / `25%` FRA / `25%` TLA from `u0` to `u400`, same `tla-v3` `w384l8` recipe) and queued onto `colab-l4-4x-s2` as the simultaneous 4-set control against `curriculum` and `fra-vow`.

## Results

All scores below are from the post-`MTG-746` `fvc2-*` tournaments against `native-v4` (`max_actions=64`, `first-legal`) with 95% normal-approximation half-widths (`± 1.96 × SE`).

> **Deal-count note on `fra-vow@40903`:** Because failed `fra-vow@40902` (`u0` only) and succeeded `fra-vow@40903` (`u0–u400`) shared job name `fra-vow` under `Seating(seeds="one")`, Etude hashed roughly half of the declared deals to each line (`14–19` of 32 base deals, `58–76` of 128 extra deals, and `14–19` of 32 H2H deals per set — `300–372` combined games/set against heuristic). All `curriculum` stages ran on single line `@40902` and played all `32` base / `160` combined deals (`640` games/set).

### Arm 1: `fra-vow@40903` (50% FRA / 50% VOW) vs `native-v4`

| Checkpoint | FRA (in-dist) | VOW (in-dist) | FDN (zero-shot) | TLA (zero-shot) |
|---|---:|---:|---:|---:|
| `u0` | 1.5% (`1/68`) | 2.9% (`2/68`) | 2.6% (`2/76`) | 1.8% (`1/56`) |
| `u100` | 35.3% (`24/68`) | 32.4% (`22/68`) | 31.6% (`24/76`) | 17.9% (`10/56`) |
| `u200` | 38.2% (`26/68`) | 47.1% (`32/68`) | 35.5% (`27/76`) | 19.6% (`11/56`) |
| `u300` | 44.1% (`30/68`) | 48.5% (`33/68`) | 38.2% (`29/76`) | 19.6% (`11/56`) |
| `u400` (base) | 47.1% (`32/68`) | 45.6% (`31/68`) | 39.5% (`30/76`) | 16.1% (`9/56`) |
| `u400` (extra) | 49.6% (`115/232`) | 49.0% (`149/304`) | 40.9% (`113/276`) | 17.0% (`47/276`) |
| **`u400` (combined)** | **49.0% ± 5.7%** (`147/300`) | **48.4% ± 5.1%** (`180/372`) | **40.6% ± 5.1%** (`143/352`) | **16.9% ± 4.0%** (`56/332`) |

### Arm 2: `curriculum` (`@40902`, 4 × 100u warm-Adam stages) vs `native-v4`

| Stage (cumulative u) | Active training mix | FDN | VOW | FRA | TLA |
|---|---|---:|---:|---:|---:|
| `u0` | — | 3.9% (`5/128`) | 3.9% (`5/128`) | 0.0% (`0/128`) | 2.3% (`3/128`) |
| `S1` (`u100`) | 100% FDN | **28.1%** (`36/128`) | 28.9% (`37/128`) | 12.5% (`16/128`) | 11.7% (`15/128`) |
| `S2` (`u200`) | 50% FDN / 50% VOW | **42.2%** (`54/128`) | **35.9%** (`46/128`) | 23.4% (`30/128`) | 19.5% (`25/128`) |
| `S3` (`u300`) | 33% FDN / 33% VOW / 33% FRA | **45.3%** (`58/128`) | **42.2%** (`54/128`) | **39.1%** (`50/128`) | 18.0% (`23/128`) |
| `S4` (`u400`, base) | 25% each (all 4) | **47.7%** (`61/128`) | **39.1%** (`50/128`) | **44.5%** (`57/128`) | **34.4%** (`44/128`) |
| `S4` (`u400`, extra) | 25% each (all 4) | **46.0%** (`235/511`) | **45.7%** (`234/512`) | **44.9%** (`230/512`) | **36.5%** (`187/512`) |
| **`S4` (`u400`, combined)** | **25% each (all 4)** | **46.3% ± 3.9%** (`296/639`) | **44.4% ± 3.8%** (`284/640`) | **44.8% ± 3.9%** (`287/640`) | **36.1% ± 3.7%** (`231/640`) |

*(Bold cells mark sets already in the training mix at that stage.)*

### Endpoint comparison at `u400`

#### Combined held-out score vs `native-v4` (`base + extra`)

| Set | `fra-vow` (`u400`) | `curriculum-s4-tla` (`u400`) | Delta (`curriculum − fra-vow`) | Effective set updates (`fra-vow` / `curriculum`) |
|---|---:|---:|---:|---:|
| **FRA** | **49.0% ± 5.7%** (`300g`) | 44.8% ± 3.9% (`640g`) | −4.2 pp | `200` / `~58` |
| **VOW** | **48.4% ± 5.1%** (`372g`) | 44.4% ± 3.8% (`640g`) | −4.0 pp | `200` / `~108` |
| **FDN** | 40.6% ± 5.1% (`352g`) | **46.3% ± 3.9%** (`639g`) | +5.7 pp | `0` / `~208` |
| **TLA** | 16.9% ± 4.0% (`332g`) | **36.1% ± 3.7%** (`640g`) | +19.2 pp | `0` / `25` |
| **4-set macro mean** | 38.7% | **42.9%** | **+4.2 pp** | `400` / `400` |

#### Direct head-to-head at `u400` (`fra-vow@40903 u400` vs `curriculum-s4-tla@40902 u100`)

| Set | Deals (Games) | `fra-vow` score | `curriculum-s4-tla` score | `fra-vow` W–D–L | 95% CI |
|---|---:|---:|---:|---:|---:|
| **FRA** | 19 (76) | **61.8%** | 38.2% | 47–0–29 | ±10.9 pp |
| **VOW** | 19 (76) | **51.3%** | 48.7% | 39–0–37 | ±11.2 pp |
| **FDN** | 14 (56) | 44.6% | **55.4%** | 25–0–31 | ±13.0 pp |
| **TLA** | 17 (68) | 29.4% | **70.6%** | 20–0–48 | ±10.8 pp |
| **4-set macro mean** | 69 (276) | 46.8% | **53.2%** | 131–0–145 | — |

### Behavioural divergence (`u400` endpoints vs `native-v4`)

| Set | Arm | Avg turns | Land rate | Cast rate | Attack rate | Block rate | Chump atk | Chump blk |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **FDN** | `curriculum` | 18.6 | 95.9% | 94.7% | 77.1% | 53.9% | 9.0% | 33.1% |
| **FDN** | `fra-vow` | 20.7 | 93.5% | 98.5% | 53.0% | 76.2% | 9.1% | 33.1% |
| **FRA** | `curriculum` | 20.3 | 96.0% | 95.1% | 70.9% | 66.1% | 9.4% | 26.5% |
| **FRA** | `fra-vow` | 21.9 | 93.8% | 98.1% | 54.0% | 83.3% | 7.0% | 25.9% |
| **TLA** | `curriculum` | 19.0 | 95.7% | 94.4% | 69.3% | 60.9% | 11.4% | 38.1% |
| **TLA** | `fra-vow` | 19.6 | 95.2% | 97.3% | 43.6% | 84.6% | 13.2% | 35.9% |
| **VOW** | `curriculum` | 19.9 | 93.3% | 96.2% | 70.4% | 65.2% | 10.1% | 30.3% |
| **VOW** | `fra-vow` | 22.0 | 90.8% | 98.6% | 43.7% | 78.7% | 8.6% | 25.1% |

`curriculum` (initialized on core-set `FDN`) developed a consistently faster, more aggressive posture across all four sets (`69–77%` attack rate, `54–66%` block rate, `18.6–20.3` turns), whereas `fra-vow` converged to a slower, block-heavy, cast-everything posture (`44–54%` attack rate, `76–85%` block rate, `19.6–22.0` turns).

## Bug and stability ledger

### Engine / vocabulary bugs found and shipped

1. **`MTG-736` (PR #763, merged):** Missing v11 runtime program tokens `Structure("/EntryChoice::Number")` and `Variant("EntryChoice::Number")` hit on `fra-vow@40902` `u1` (`By Invitation Only` / `ChooseValue` suspension). Derived v11 runtime vocabulary from exhaustive Rust witnesses (`2,939 → 3,195` keys).
2. **`MTG-746` (PR #764, merged):** Unregistered `TokenKind::DefinitionRef` (`vow.stitched_assistant`) hit on both `fra-vow@40903` (`u31`) and `curriculum-s2-vow@40902` (`u3`) when `Mirrorhall Mimic` copied `Stitched Assistant` (`copy_overrides_faces == true`) and self-exploited into LKI during `Scry 1`. Fixed `ContentPack::object_row` / copy face handling so overridden back faces are omitted instead of falling back to `append_definition`.
3. **`MTG-741` (PR #758, merged):** Added `FRA` Play Booster sheets to `boosters.tsv` so `Limited.of_boosters(["fra"])` works alongside `FDN`, `TLA`, and `VOW`.

### Post-fix game-attempt audit (`out/game-attempts/*.jsonl` + `statsdb`)

| Run | Games | Completed | `ObservationCapacity` | Rules / engine / vocab errors |
|---|---:|---:|---:|---:|
| `fra-vow@40903` (`u0–u400`) | 107,623 | 107,623 (100.00%) | 0 | 0 |
| `curriculum-s1-fdn@40902` (`u0–u100`) | 27,513 | 27,493 (99.93%) | 20 | 0 |
| `curriculum-s2-vow@40902` (`u0–u100`) | 27,604 | 27,600 (99.99%) | 4 | 0 |
| `curriculum-s3-fra@40902` (`u0–u100`) | 27,018 | 27,018 (100.00%) | 0 | 0 |
| `curriculum-s4-tla@40902` (`u0–u100`) | 26,797 | 26,796 (99.996%) | 1 | 0 |
| **Total self-play** | **216,555** | **216,530 (99.988%)** | **25 (0.012%)** | **0** |
| **Total held-out evals** (`2,084` matches) | **8,336** | **8,335 (99.988%)** | **1 truncated (`FDN`)** | **0** |

Every one of the `25` self-play `ObservationCapacity` recoveries (`24 × permanents > 96`, `1 × stack 33 > 32`) and the single truncated eval game (`fvc2-fdn-heur-extra-128-curriculum-s4-tla`) occurred in a game containing an `FDN` deck; pure `FRA+VOW` (`107,623` games) and `FDN+VOW+FRA` (`27,018` games) recorded zero recoveries and zero errors.

## Cost ledger

Launcher-reported costs (`etude runs --experiment fra_vow_curriculum`), against the `$25.00` cap:

| Run | Machine | Outcome | Launcher cost |
|---|---|---|---:|
| `fra-vow@40902` | `rp-pro6000-s8-5c12f36fe9e7` | failed (`MTG-736` + vocab resume) | `$1.48` |
| `curriculum-s1-fdn@40902` | `rp-pro6000-s8-5c12f36fe9e7` | succeeded (`u100`) | `$0.46` |
| `fra-vow@40903` | `colab-l4-4x-s2-04298059f100` | succeeded (`u400`) | `~8.62 CU (~$0.86)` |
| `curriculum-s2-vow@40902` | `colab-l4-4x-s2-30219489a35d` | succeeded (`u100`) | `~9.81 CU (~$0.98)` |
| `curriculum-s3-fra@40902` | `rp-l4-s2-b95bf264d82a` | succeeded (`u100`) | `$0.55` |
| `curriculum-s4-tla@40902` | `rp-l4-s2-b3b9cb1fda1b` | succeeded (`u100`) | `$0.40` |
| `evals-fca9ea7ad9f3`, `evals-c57d06bf84a6`, `evals-912460c206de` | `mini-r2` (`2,084` matches) | succeeded | `$0.00` |
| **Total** | | | **`~$4.73`** |

## Takeaways for the follow-up 4-set curriculum study

1. **Cross-set transfer is real and asymmetric:**
   - `FDN`, `VOW`, and `FRA` transfer strongly into one another: `fra-vow` reached `40.6%` zero-shot on `FDN`, `S1 (FDN)` reached `28.9%` zero-shot on `VOW`, and `S2 (FDN+VOW)` reached `23.4%` zero-shot on `FRA`.
   - **`TLA` is the outlier:** Without direct `TLA` training, both `fra-vow` (`16.9%` at `u400`) and `curriculum S1–S3` (`11.7% → 19.5% → 18.0%`) plateaued below `20%` vs `native-v4`. Yet **just 25 effective `TLA` updates** in `S4` lifted `TLA` to `36.1%` vs `native-v4` and `70.6%` H2H over `fra-vow` while `FDN`, `VOW`, and `FRA` continued to hold or improve.
2. **What this exploratory run leaves open (do not over-interpret):**
   - Single seed per arm, early `u400` regime (`~45–49%` vs `native-v4`), and **no simultaneous 4-set control** (`25%` each from `u0`).
   - Chained curriculum stages held `lr`/`tau` constant at each stage's start (`u101`/`u201`/`u301`) rather than annealing smoothly with `IterationSchedule`, which may have contributed to the combat-posture divergence alongside the `FDN` starting distribution.
3. **Recommended next experiment (`four_set_curriculum`, confirmatory):**
   - **Arms (matched `tla-v3` schedule, `u800–u1200`, 2–3 seeds each):**
     1. `joint-4set`: 25% `FDN` / 25% `VOW` / 25% `FRA` / 25% `TLA` from `u0` (control).
     2. `curriculum-fdn-first`: `FDN → +VOW → +FRA → +TLA` (or `FDN → +TLA → +VOW → +FRA` to test whether introducing isolated `TLA` earlier closes the `TLA` gap faster without hurting `FDN`/`VOW`/`FRA`).
     3. Single-set specialist reference(s) (`tla-only` and/or `fdn-only`) to measure generalist tax vs positive transfer above `65%` vs `native-v4`.
   - **Schedule & eval hygiene:** Support native multi-stage deck schedules inside a single continuous run (so Adam state and `IterationSchedule` `lr`/`tau` anneal identically across arms without stage restarts). When restarting a failed `u0` line on a new seed, use a distinct job name or `seeds="every"` so `Seating(seeds="one")` does not halve the surviving line's eval deals. Keep `recover_capacity=True` whenever `FDN` is in the pool.
