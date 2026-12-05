# MTG-737: Modernize Scene program Transformer and run 2×2 encoder × card_frames comparison on Blackwell

## Outcome ("Done when")

1. **Modernized Scene program Transformer in `manabot/backends/torch/scene_policy.py`:**
   - Every `ScenePolicy(..., encoder="transformer")` encodes variable-length card and runtime programs (`len > 2`) with a 2-layer `ProgramBlock` stack using varlen jagged FlashAttention (`attend_jagged`), FP32 per-head `qk_rms_norm`, split-half FP32 RoPE (`theta=10000`), aligned head count matching `SceneConfig.heads`, and a final pre-pool `LayerNorm` (`program_norm`) before `pool_programs`.
   - Padded length buckets (`ProgramBucket`, `ProgramTable.buckets`), stock `nn.TransformerEncoderLayer`, and additive sinusoidal PE (`ScenePolicy.frequencies`) are deleted.
   - Existing GRU Scene checkpoints (`encoder="gru"`, including MTG-698 `card_frames=False/True` checkpoints) reopen and produce bit-identical scores; pre-modernization `encoder="transformer"` checkpoints are refused cleanly as `UnsupportedPolicy`.
   - Collection-vs-learner parity passes before and after fused Adam for both `encoder in ("gru", "transformer")` × `card_frames in (False, True)` on CPU float32 (`atol=2e-6`) and CUDA BF16 (`atol=2e-3`), with zero nonfinite gradients or rejected steps.
2. **Controlled 2×2 training on one shared Blackwell (`rp-pro6000-s8`, USD 20 cap):**
   - All 8 runs — `{gru, transformer} × {card_frames=False, card_frames=True} × 2 seeds` — complete on the shared `rp-pro6000-s8` template under USD 20 total paid spend, with verified training health guards (`rejected_steps == 0`, `nonfinite_count == 0`, `behavior_log_ratio_selected_abs_max < 0.2`, `unreadable` rate `< 0.01`). The USD 20 limit covers the paid smoke too. Cleanup means this study's slots are released and the launcher's settled spend is recorded; the shared machine's deletion is checked only once its last tenant (possibly another Task) leaves.
3. **Replay-verified TLA + FDN zero-shot scoring (local CPU / `mini-r2`, USD 0):**
   - All 4 arms (both seeds) are scored with zero failed Command replays across 64 deck-disjoint held-out TLA deals (`u200` early + endpoint equal-update & equal-time, H2H and vs `native-v4`, plus own `u50` sanity) and 64 held-out FDN zero-shot deals (`experiments/data/mtg540/pools-v1/corpus.json`).
4. **Report, ledger, and architecture recommendation:**
   - `experiments/reports/tla_scene_encoder_2x2.md` commits its pre-scoring hypothesis before any scored run and records full throughput (`s/upd`, `ms/row`, phase medians), 95% whole-deal bootstrap CIs, per-seed and pooled tables, and a clear architecture recommendation for `SceneConfig.encoder` and `SceneConfig.card_frames`.
   - `experiments/ledger.tsv` records the resulting verdicts for the modernized program Transformer and `card_frames` interaction at scale. The default follows the promotion rule frozen in the pre-scoring report (see *Default decision rule*); a win under that rule updates both `SceneConfig` and direct `ScenePolicy()` defaults in the same PR, otherwise the GRU/frames-off incumbent stays and the verdict is recorded.

## Acceptance check

**Local code + parity check (Pass 1):**
```sh
uv run --extra dev --extra artifacts --extra evaluation python -m pytest \
  tests/model/test_scene_programs.py \
  tests/model/test_scene_checkpoint.py \
  tests/model/test_scene_multiplicity.py \
  tests/model/test_scene_modes.py \
  tests/training/test_scene_self_play.py \
  tests/eval/test_tla_scene_object_stats.py -q
```
Expected results include CPU float32 parity within `2e-6` before and after fused Adam for all four arms, rotary order sensitivity, jagged and single-program equivalence, and checkpoint compatibility.

**CUDA BF16 gate (Pass 2, run inside smoke setup on Blackwell):**
```sh
uv run --no-sync --with pytest==9.0.2 python -m pytest -qs \
  tests/training/test_scene_self_play.py \
  -k 'train_mode_collection_and_learner_agree and cuda'
```
Expected: all 4 parametrized cases (`{gru, transformer} × {card_frames=False, True}`) pass before and after fused Adam at `atol=2e-3`, with zero nonfinite values.

**Demo:**
```sh
uv run etude check experiments/tla_scene_encoder_2x2.py
uv run etude report experiments/tla_scene_encoder_2x2.py --source r2://manabot/jobs --open
```
Expected: a fresh check validates the two timing smokes. With the reviewed
receipts pinned, Etude also declares the eight training runs. The report
displays the 2×2 training curves (`PERF`, `ML`, Scene module norms), TLA
held-out scores (`u200`, equal-update, equal-time), and FDN zero-shot scores,
matching `experiments/reports/tla_scene_encoder_2x2.md`.

## Source of truth

- **Program token layout:** `JaggedPrograms` and `ProgramTable` in `manabot/scene/input.py`.
- **Program encoder & attention dispatch:** `ProgramBlock`, `apply_rope`, `attend_packed`, and `ScenePolicy` in `manabot/backends/torch/scene_policy.py` (reusing `qk_rms_norm` from `manabot/backends/torch/object_attention.py` and `attend_jagged` from `manabot/backends/torch/live_tokens.py`).
- **Config & checkpoint contract:** `SceneConfig` (`manabot/scene/config.py`) and `scene_architecture` / `read_scene_checkpoint` (`manabot/scene/checkpoint.py`).
- **2×2 experiment & evidence:** `experiments/tla_scene_encoder_2x2.py`, `experiments/reports/tla_scene_encoder_2x2.md`, and `experiments/ledger.tsv`.

## Architecture design (verified against codebase)

### 1. Jagged program preparation (`manabot/scene/input.py`)

Replace `ProgramBucket` and `ProgramTable.buckets` with:

```python
class JaggedPrograms[A](NamedTuple):
    # Packed long programs (len > 2) in program order for varlen SDPA + RoPE.
    gather: A              # int64[N]: indices into flat token table
    offsets: A             # int64[K + 1]: cumulative token counts [0, L_0, ..., N]
    positions: A           # int64[N]: per-program token positions [0..L_i-1, ...]
    lengths: tuple[int, ...]  # host metadata (L_0, ..., L_{K-1}); never on device
```

- `ProgramTable.jagged: JaggedPrograms[A] | None` is populated when `encoder == "transformer"` and at least one program has `len(text) > 2`; otherwise `None`.
- Every long program has `len(text) >= 3 >= 1`, satisfying `attend_jagged`'s `min_seqlen=1` invariant strictly.
- `max(lengths)` supplies `attend_jagged`'s static `max_length` from host metadata with zero CUDA scalar syncs (matching `manabot/AGENTS.md` jagged attention rule).
- Verified `manabot/backends/torch/arrays.py` (`array_fields`, `_replace_arrays`, `_transfer_fields`): because `JaggedPrograms` is a `NamedTuple`, `gather`, `offsets`, and `positions` are automatically batched into the single pinned `int64` H2D copy, while `lengths: tuple[int, ...]` remains untouched on host.
- `ProgramBucket` and `ProgramTable.buckets` are removed completely.

### 2. Shared packed attention, RoPE, and `ProgramBlock` (`manabot/backends/torch/scene_policy.py`)

- **`attend_packed(q, k, v, offsets, lengths) -> Tensor`**: extracted from `SceneBlock.forward` and shared by `SceneBlock` and `ProgramBlock`:
  - `len(lengths) == 1`: single-sequence `F.scaled_dot_product_attention` (avoids nested tensor overhead).
  - `q.device.type == "mps"`: split by `lengths` and concatenate per-sequence `F.scaled_dot_product_attention` (jagged SDPA unavailable on MPS).
  - Otherwise (CUDA / CPU, `len(lengths) > 1`): `attend_jagged(q, k, v, offsets, max(lengths))`.
- **FP32 RoPE (`apply_rope(q, k, cos, sin)`)**:
  - `ScenePolicy` registers non-persistent `rope_frequencies` (`10000.0 ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)`) when `encoder == "transformer"` (head_dim = `width // heads`).
  - Once per `encode_program_tokens` call: `angles = jagged.positions[:, None].float() * self.rope_frequencies`, `cos, sin = angles.cos()[:, None, :], angles.sin()[:, None, :]` (shape `[N, 1, head_dim // 2]`, float32).
  - `apply_rope` rotates split-half pairs (`q.float().chunk(2, dim=-1)`) in FP32 and casts back to `q.dtype` (`bfloat16` under BF16 autocast, matching `v.dtype` for fused FlashAttention).
- **`ProgramBlock(width, heads)`** (2 layers in `self.transformer`):
  - `self.heads = heads` (aligned to `SceneConfig.heads`, replacing hardcoded `4`).
  - Pre-norm attention: `self.attention_norm = nn.LayerNorm(width)`, `self.qkv = nn.Linear(width, 3 * width)` (`xavier_uniform_` weight, zero bias), `self.output = nn.Linear(width, width)` (zero bias).
  - Forward: `q, k, v` -> `qk_rms_norm(q, k, 1.3)` (FP32 RMSNorm from `object_attention.py`) -> `apply_rope(q, k, cos, sin)` -> `attend_packed(q, k, v, offsets, lengths)` -> `x = x + self.output(attn.reshape_as(x))`.
  - Pre-norm FFN: `self.mlp_norm = nn.LayerNorm(width)`, `self.mlp = nn.Sequential(layer_init(nn.Linear(width, 2 * width)), nn.ReLU(), layer_init(nn.Linear(2 * width, width)))` -> `x = x + self.mlp(self.mlp_norm(x))`.
  - **Choice made for review:** FFN width `2 * width` (matching prior program Transformer ratio and keeping card-bank encoding latency and parameter count close to GRU; passed over `4 * width` / `heads * width`).
- **Final pre-pool LayerNorm & BF16 residual stream**:
  - `self.program_norm = nn.LayerNorm(width) if encoder == "transformer" else None`.
  - Under BF16 autocast, `tokens = self.words(...) + self.number(...)` is float32, residual stream stays float32 (matching `SceneBlock`), matmuls and `attend_jagged` run in bfloat16, and `states = tokens.index_copy(0, jagged.gather, hidden.to(tokens.dtype))` writes normalized states back before `pool_programs`.
  - When `encoder == "gru"`, `self.transformer` is empty and `self.program_norm` is `None`, so GRU `state_dict` keys and parameters are unchanged.

### 3. Config validation & checkpoint contract (`manabot/scene/config.py`, `manabot/scene/checkpoint.py`)

- `SceneConfig.__post_init__`: drop the `width % 4` rule (it existed only for the hardcoded four program heads). Require `width % heads == 0`, and when `encoder == "transformer"` an even head width for RoPE (width 30 / 5 heads is valid on CPU). CUDA BF16 training additionally needs `head_width % 8 == 0`; `validate_training_model` takes the v11 `ModelConfig`, so derive both configs from the same validated dimensions rather than checking one.
- **Order matters for legacy receipts:** `read_scene_checkpoint` must recognize a pre-modernization transformer receipt (no `program_encoder`) and raise `UnsupportedPolicy` with its writer revision *before* constructing `SceneConfig`; otherwise an old legal width-12/4-head transformer (head width 3) fails as `ValueError` instead.
- `scene_architecture(model)`:
  - When `model.encoder != "transformer"`: unchanged dict (guarantees zero breakage for existing MTG-698 / MTG-609 GRU checkpoints).
  - When `model.encoder == "transformer"`: adds `"program_encoder": "rope_qk_norm"`.
- `read_scene_checkpoint`: if `model.encoder == "transformer"` and `architecture.get("program_encoder") != "rope_qk_norm"`, raise `UnsupportedPolicy` with `written_at(record)` before parameter loading.

## 2×2 Experiment design (`experiments/tla_scene_encoder_2x2.py`)

### Scale and training recipe (choices made for review)

- **Architecture size:** `w160l8` (`width=160, heads=5 (5×32), depth=8`, matching `tla-v2` and `ScenePolicy`'s default width/depth) — exercises non-4 aligned heads (`5×32`, impossible at `w64l2` where `heads=4`) and tests `encoder × card_frames` at real scale. *(Passed over: `w64l2`, which does not exercise non-4 heads and plateaued at ~17% vs `native-v4` in MTG-698.)*
- **Training population:** `tla_trophy.playable("train")` (7,859 closed-decklist `pools-v2` train pools, matching standing `tla-v3`, staged via `corpus_input()`), strictly disjoint from `pools-v2` `"held_out"`. *(Passed over: 134-deck `frontier.corpus()`, which risks deck memorization at `w160l8`.)*
- **One resolved setting.** Derive all 8 jobs (and the smoke) from one resolved training setting plus `encoder`, `card_frames` and seed; before queueing, assert the 8 resolved configs differ only there (corpus, precision, action capacity, optimizer, raw checkpoint grid, batch closure, learning settings). Pin the schedule explicitly: `origin/main` (4c92fda1b4) binds `tla_trophy.settings` to `LARGE.updates` = 4,000, this checkout to 2,000; this study keeps `IterationSchedule(steps=2000, reference_steps=10_000)` through any sync and records the resolved horizon beside each checkpoint grid. Scene stays eager in every arm (main's new Inductor default is on `ActorCritic` only).
- **Learning & rollout settings (identical across all 4 arms):**
  - `DampedPolicyLearning` with `tla-v3` proven stabilizers: `logit_z_loss=1e-4`, `tau_scale=0.1`, `advantage_quantile=0.75`, `min_advantage=0.01`, `epochs=1`, `IterationSchedule(steps=2000, reference_steps=10_000)`, `ema=0.999`.
  - Precision: `bf16` on CUDA (`float32` on CPU smoke), fused Adam.
  - Rollout & chunking: `streams=32`, `transitions=64`, `batch_closure="complete-games"`, `collection_rows=32`, `learner_rows=64`, `minibatch_rows=64`, `workers=2`, `threads=1` (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` — matches `rp-pro6000-s8`'s 16 vCPUs / 8 slots with zero CPU oversubscription), `unreadable_threshold=0.01`, `combat_probe_every=0`.
  - Target: `updates=300` after the packed-cost gate, `checkpoint_every=50`, `checkpoint_weights="raw"`, seeds `(73701, 73702)`.
  - **Smoke-gated budget guard:** the USD 20 limit (`etude limit set tla_scene_encoder_2x2 --max-usd 20`) is set *before* the paid smoke, so the smoke spends from it. At $2.69/h, $15 buys ≈5.58 whole-machine hours ≈ 50.2 s/update for 400 updates on one fully packed machine before overhead; the gpu_packing_bench recipe measured 22.9 s/upd solo but 62.4 s/upd at 8 slots on Blackwell. A lightly occupied smoke therefore cannot certify the packed bill: measure *both* encoder families, record occupancy, RSS, VRAM and billed placement, and project with the packed rate (or a stated contention allowance) plus setup/smoke/partial-packing overhead. If over budget, shorten all arms to the same endpoint (e.g. `updates=300`, keeping `u200`) before touching `minibatch_rows`/`learner_rows`; record the choice in the pre-scoring report. Final ledger uses the launcher's settled spend.

### 4 arms × 2 seeds = 8 runs on `rp-pro6000-s8`

| Job name | `encoder` | `card_frames` | Seeds |
| --- | --- | --- | --- |
| `gru-base` | `"gru"` | `False` | `73701, 73702` |
| `gru-frames` | `"gru"` | `True` | `73701, 73702` |
| `tf-base` | `"transformer"` | `False` | `73701, 73702` |
| `tf-frames` | `"transformer"` | `True` | `73701, 73702` |

- Queued onto the existing shared **`rp-pro6000-s8`** template (verified live via `etude ondemands`: NVIDIA RTX PRO 6000 Blackwell, 16 vCPUs, 64 GB RAM, 95 GiB VRAM, 8 slots, `<$2.75/hr`; never create a bespoke per-Task template).
- Experiment limit set via `uv run etude limit set tla_scene_encoder_2x2 --max-usd 20`.

### Scoring matrix (local CPU / `mini-r2`, USD 0, float32, Command replay-verified)

- **TLA held-out panel:** 64 deck-disjoint `pools-v2` held-out deals (`tla_scene_object_stats.PANEL`, verified against `corpus_input().sha256`; the existing `held_out_panel()` certifies disjointness against `frontier.corpus()`, the wrong population here — the new experiment passes the resolved `tla_trophy.playable("train")` identities to the disjointness check and keeps the native held-out indices. Review checked pinned bytes: 7,859 distinct train identities, all 128 panel seats playable, zero overlap; 4 crossed legs/deal = 256 games/seed, 512 pooled).
  - **Early (`u200`):** 4 arms vs `native-v4` + 4 primary 2×2 H2H edges (`tf-base vs gru-base`, `tf-frames vs gru-frames`, `gru-frames vs gru-base`, `tf-frames vs tf-base`).
  - **Endpoint — equal-update:** 4 arms vs `native-v4` + all 6 pairwise H2H matchups among the 4 arms + each arm endpoint vs own `u50` (first 16 deals).
  - **Endpoint — equal-time (primary):** per seed, one common active-time budget `T_seed = min` of the four arms' endpoint `training_seconds`; each arm contributes one checkpoint `checkpoint_at_time(checkpoints, T_seed)` to every comparison in the panel (update, seconds and unused budget recorded per arm). Score all six H2H pairs and each arm against `native-v4`. The three duels against incumbent `gru-base` determine promotion.
- **FDN zero-shot panel:** 64 deals from the first 128 playable held-out pools in `experiments/data/mtg540/pools-v1/corpus.json` (`FDN_CORPUS_SHA256 = e82e522f...`), 4 crossed legs/deal = 256 games/seed, 512 pooled.
  - **Endpoint:** 4 arms vs `native-v4` + 4 primary 2×2 H2H edges + diagonal `tf-frames vs gru-base`, with its own input and environment identity (existing FDN filtered-pool pairing).
  - **Vocabulary coverage, counted two ways:** `scene/input.py` builds a whole-world vocabulary and `scene/checkpoint.py` zero-fills only keys absent from the writer, so a word unseen in training *games* can still have a (barely trained) embedding. Report (a) words absent from TLA training decks (review: 257 of 262 FDN main-deck names in the first 128 held-out pools are absent from TLA training mains) and (b) keys rebound to zero at scoring. MTG-698's nine rebound keys do not carry over.
  - *(Note: `experiments/data/mtg409/pools-v2/corpus.json` and `experiments/data/mtg540/pools-v1/corpus.json` are absent in this fresh worktree and verified in `experiments/data.manifest.json`; fetch locally with `manabot.data` before local eval.)*
- **Statistics:** 95% CIs via 2,000 whole-deal bootstrap resamples (`seed=73792001`, shared deal indices across seeds and cells), draws = 0.5. Average the 4 legs per deal, then paired seeds; show per-seed contrasts; the pooled interval is conditional on the two trained seeds. Missing legs, invalid games and failed replays are counted with identities and withhold the affected primary verdict until the panel is complete (a replay checks recorded commands, not panel admission or seed generalization). Own-`u50` (16 deals) is preliminary.
- **Interaction:** at the common `native-v4` opponent and equal update, per deal `(tf frames−base) − (gru frames−base)` in score points, bootstrapped as above.
- **Training health report (`report()`):** Uses `PERF` + `ML` (putting stability counters, losses, gradient norm, relative parameter change, and behavior log-ratio in the overview) followed by a compact Scene module-norm group (`gru`, `transformer`, `program_norm`, `blocks`, `words`, `score`, `value`) after the core panels so readers can trace any instability to program encoder vs board trunk.

### Pre-scoring hypothesis (committed before scoring in `experiments/reports/tla_scene_encoder_2x2.md`)

- **Question:** At `w160l8` on Blackwell BF16, how do the modernized program Transformer (`attend_jagged`, `qk_rms_norm`, aligned `5×32` heads, RoPE, final `LayerNorm`) and `card_frames` affect playing strength on held-out TLA (`u200` and endpoint, equal-update and equal-time), zero-shot FDN transfer, and training throughput?
- **Expectations:** (1) Modernized Transformer matches or approaches GRU throughput (~1.0–1.2× `s/upd` and `ms/row`), removing the stock padded Transformer's ~1.3–1.5× penalty; (2) Modernized Transformer outperforms GRU on held-out TLA and zero-shot FDN via bidirectional RoPE attention over card ASTs; (3) `card_frames=True` accelerates early TLA learning (`u200`), with possible interaction with encoder capacity by endpoint.
- **Strongest confounds:** Two training seeds per arm (±3–5 pp seed variance); shared 8-slot co-tenancy can vary `training_seconds` if sibling runs finish earlier (mitigated by reporting equal-update, equal-time with unused seconds, and warm per-row phase medians); FDN binds a few unseen normalized word keys to zero embeddings identically across arms.
- **Package, not RoPE:** one GRU (154,560 params at width 160) vs two attention blocks + final LayerNorm (~413,440 by review's count) changes capacity, receptive field, init, positions and normalization together. Report measured counts; attribute any effect to the package. Neither RoPE's isolated effect nor a speedup over the old padded Transformer is estimable from these arms.
- **Numeric predictions and refutations** are written with the hypothesis before scoring (e.g. predicted TLA equal-time H2H vs `gru-base` and what result refutes it).
- **Default decision rule (frozen before scoring — choice taken for review):** incumbent `gru-base`. Primary basis: endpoint TLA H2H at the common per-seed active-time budget. A challenger is promoted only if it beats the incumbent in both seeds, its paired whole-deal lower bound is above 50% after accounting for the 3 challengers (Bonferroni, 98.33% intervals), training and replay guards are clean, and its FDN endpoint score vs `native-v4` is no more than 3 pp below the incumbent's. Several winners → the highest pooled primary score; tie (overlapping intervals between winners) → the cheaper per-row arm. Neutral → keep incumbent. Early `u200`, equal-update and own-`u50` are supporting evidence only. *(Alternative passed over: deciding from "any clear, guard-clean win" after scores are visible — two readers could choose different defaults from the same data. The 3 pp FDN tolerance is this run's choice; ship-review should confirm it.)*
- **Cost cap:** USD 20 paid total, including the paid smoke.

## Affected surfaces and consumers

- `manabot/scene/input.py` — `ProgramBucket` removed; `JaggedPrograms` added; `ProgramTable` updated.
- `manabot/scene/config.py` — even head-width validation for `encoder == "transformer"`.
- `manabot/scene/checkpoint.py` — `scene_architecture` adds `"program_encoder": "rope_qk_norm"` only for `encoder == "transformer"`; `read_scene_checkpoint` rejects pre-modernization transformer checkpoints with `UnsupportedPolicy`.
- `manabot/backends/torch/scene_policy.py` — `attend_packed`, `apply_rope`, `ProgramBlock`, `program_norm`, `rope_frequencies`; removes `nn.TransformerEncoderLayer`, sinusoidal `frequencies`, and bucket loop.
- `experiments/scene_mode_binding.py` — consumer of `ScenePolicy(encoder="transformer")`; continues working without API changes (verify with `--fixture`).
- `experiments/tla_scene_encoder_2x2.py` & `experiments/reports/tla_scene_encoder_2x2.md` — new 2×2 experiment module and report.
- `experiments/ledger.tsv` — append verdicts after scoring.
- Docs (updated in `write-docs`): `manabot/README.md` (Scene policy configuration, program encoder choices, dimension constraints, and checkpoint contract), `docs/engine.md` (`Experimental Scene graph` program encoder and transformer checkpoint receipt). If Pass 4 promotes a challenger default, update the default wording in both docs alongside `SceneConfig` and `ScenePolicy()`.
- Tests: `tests/model/test_scene_programs.py`, `tests/model/test_scene_checkpoint.py`, `tests/training/test_scene_self_play.py`, plus new `tests/eval/test_tla_scene_encoder_2x2.py`.

## Absent and error states

- **No long programs (`len(text) <= 2` for all programs in batch):** `table.jagged` is `None`; `encode_program_tokens` returns raw `tokens` unchanged (matching `table.gru_gather is None`).
- **Single long program (`len(jagged.lengths) == 1`):** `attend_packed` uses standard SDPA without jagged nested tensor construction; verified numerically equal to multi-program jagged batch.
- **MPS device:** `attend_packed` uses per-program split SDPA (since nested jagged SDPA is unavailable on MPS).
- **Odd head width with `encoder="transformer"`:** `SceneConfig.__post_init__` raises `ValueError`.
- **Pre-modernization transformer checkpoint:** `read_scene_checkpoint` raises `UnsupportedPolicy` citing the writing revision.
- **Unadmitted program words on FDN zero-shot:** existing `rebind_embeddings` binds unseen normalized word keys to zero vectors identically across all 4 arms; report counts affected printings and keys.
- **Incomplete or replay-failed deal:** withheld from primary score and reported separately.

## Operational boundary

- **Blackwell (`rp-pro6000-s8`, 16 vCPU, 64 GB RAM, 95 GiB VRAM, 8 slots):** per-slot ceiling ≤ 8 GB host RAM, ≤ 11 GiB VRAM, `workers=2, threads=1`.
- **Paid budget:** strict USD 20 cap across smoke + 8 runs (`etude limit set tla_scene_encoder_2x2 --max-usd 20`).
- **Local M4 Max / `mini-r2` scoring:** CPU float32 only (`USD 0`), peak RSS bounded well below 1/8 RAM free (~2–4 GiB across 4 eval workers); never run full-size training locally.
- **Numerical parity:** CPU float32 `atol=2e-6`, CUDA BF16 `atol=2e-3` (accommodating standard BF16 rounding; zero NaN/Inf/rejected steps).

## Security and privacy

- No auth, credential, telemetry, untrusted-input, or deployment surface changes. RunPod/R2 credentials stay in Etude's server environment; no secrets in code, configs, or reports. `lf security-review` is not required.

## Exclusions

- No changes to v11 `ActorCritic`, `decision_memory.py` transformer, `separate-gru`, or `torch.compile`. Rust changes cover the Scene cast projection.
- No bespoke per-Task Etude on-demand template (uses existing shared `rp-pro6000-s8`).
- No Scene-vs-v11 recipe promotion in this Task (only Scene's own `encoder` / `card_frames` defaults if clearly warranted).

## What goes

- `ProgramBucket` and `ProgramTable.buckets` in `manabot/scene/input.py`, plus the power-of-2 bucketing loop in `ProgramRanges.table`.
- Stock `nn.TransformerEncoderLayer`, additive sinusoidal `ScenePolicy.frequencies`, and the bucket loop in `manabot/backends/torch/scene_policy.py`.
- Direct `.linear1` / `.linear2` and `table.buckets` assertions in `tests/model/test_scene_programs.py` (replaced by `ProgramBlock` MLP and `table.jagged` checks).
- Old MTG-671 scratch plan content replaced by this MTG-737 plan.
- **Must survive:** all existing GRU checkpoints and tests (`card_frames=False/True`), `SceneInference` printing cache contract, `experiments/tla_scene_object_stats.py` and its tests, `experiments/scene_mode_binding.py`, and all public API snapshots (`scripts/public_api.py check`).

## Review targets (concept review at 35931e9b41, covering 145eab78b0..c0005f8b52)

Prior targets 1–6 (grid admission, depth-2 four-arm CUDA gate, both-encoder timing, scoring concurrency, one stage selector, local scoring command) are met; launch `d750269f1bf1` used them. That launch produced throughput and two failures, no strength. The next review passes when:

1. **Granted/alternative casts project on the synced engine.** After syncing `origin/main` (467329fd19+ edits `managym/src/scene/choices.rs`; 5660c4d58a / MTG-697 reworked Scene learner preparation), the Scene offer for a priority cast carries the engine-selected cast's actual mana, additional costs and leave-stack terms (reuse `route_mana_value` / `priority_cast_choices` in `managym/src/flow/play.rs`), attached to the existing card focus, for every route the engine offers (SelfCard, Static, keyed grants — not only exile grants at `choices.rs:2041–2059`). Adapt MTG-699's repair (`0bd3912a76`, not on main) to the current route model; no card-specific offer kind. Checks: game seeds 87460 (`gru-frames@73701`, ledger line 3700) and 85879 (`tf-base@73701`, line 2222) reach the retained frame, project every legal offer in native order, and take the matching native and Command branches in both frame layouts; the Iroh oracle at `managym/cards/tests/cards/tla.rs:18424` extends through Scene (Inspiration from Beyond: two distinct priced offers; Revenge of the Rats: one). Every unreadable across all eight ledgers is classified before claiming coverage. Original failure receipts stay in their records.
2. **Parity at the bought shape.** On Blackwell, at 160/5/depth 8 in both layouts and both encoders, the same decisions under cold, partial and warm printing caches, including the five-row regrouping after fused Adam, agree within `2e-3`, legal log-probs and critic values logged separately. Use MTG-744's verified precision repair if it has landed (its `dfb732b853` receipt: frames-on GRU 0.00390625 with TF32 off alone); otherwise diagnose on the combined revision. One owner of the cuDNN TF32 switch; depth-2 fixture stays as the quick regression test.
3. **A quote that buys the endpoint.** One packed submission through Etude's group placement path; the actual quote and every assigned worker deadline cover measured training (≥4,155 s for 300 updates at the fastest warm median) plus setup and delivery, inside USD 20 minus settled prior spend (launch USD 3.42 committed + smokes ≈USD 0.56 + diagnostic USD 0.05; read `etude limits` / `etude machines --all` for the settled figure). If placement still assigns solo deadlines, hold the grid and fix Etude's scheduler (Etude is ours) — never raise per-arm caps or create a private template.
4. **One fresh, identifiable cohort.** Same seeds `(73701, 73702)`, all four arms, fresh weights, one repaired revision, a new cohort identity that scoring selects explicitly (`seed_checkpoints` must not see two runs per arm×seed; the new cohort carries its own timing receipts). Old raw weights, saves, timing and failed attempts stay addressable. Derive the run from `SceneConfig` directly if MTG-699's one-architecture contract lands first. The fixture shows the corrected writer's eight declarations differ only in encoder, frames and seed.

Then run the corrected cohort to u300 and do Pass 4 scoring.

## Deferred findings

- **Rust exclusion revisited (for ship-review):** the Exclusions bar on `managym` changes is lifted for the Scene cast projection only, because two real arms stopped inside it. Alternative passed over: File Task and wait on MTG-699 — it would leave this study unable to run.

- **Per-array `from_numpy` on collection cache misses** (`scene_policy.py:335–349`): the learner's grouped-copy count doesn't describe collection traffic. Drop unless the smoke shows collection-side H2D cost matters; then File Task. Concept review at 72eced6a55: collection spent 10.69 s/update in inference+selection, which does not isolate cache-miss H2D; still Drop pending a profile.
- **Pairwise equal-time duels** (`min(t_a, t_b)`): Drop; the common per-seed budget replaces them. Re-add only as separately labelled duels if wanted.

## Pass 1 verification

- The pass started at `b36ba3779c` with the documented contract and no implementation results. All four CPU collection and learner cases passed before and after fused Adam at explicit `30/5` width and heads, with a maximum error of `1.79e-7` (58.90 s). All four update, checkpoint publication and resume cases passed (668.78 s).
- Checkpoints produced with the pre-change writer's code at `b36ba3779c` reopened with bit-identical GRU logits and values in both frame layouts. The old width-12, four-head Transformer raised `UnsupportedPolicy` naming its writer (60.32 s across writer and reader commands).
- The Scene program, checkpoint, stacking and mode checks passed (42 cases, 106.55 s), followed by five additional Transformer mode cases covering permutation, blanked spans and viewer disclosure (268.93 s). The public API check passed (35.00 s). The package and existing scorer run passed 54 cases and skipped MLX. Its scalar and vector parity case passed on a directed rerun (290.62 s) using the production scorer's 120-second limit after the 30-second fixture limit expired.
- `experiments.scene_mode_binding --arm baseline --seed 609 --fixture` passed (22.27 s fixture time, 585 MiB peak). A `w30l1` TLA training deal completed four replay-checked legs in 94.31 s at 0.83 GiB peak RSS. The untrained `w160l8` Transformer completed the same deal on CPU in 126.94 s at 0.89 GiB peak RSS, replaying 160 decisions across four valid legs. Its first attempt replayed cleanly with two wall-clock expirations at the standard 120-second limit on the shared host. The timing retry used a 240-second limit. Those elapsed times include host contention.
- The diff verifier ran against pass base `b36ba3779c9aaacf6df074906aa0149bd1d82d7b` and was stopped during the native dev rebuild after the shared host had spent over 40 minutes building the unchanged engine across both attempts. The focused Python checks used the existing CPython 3.13 extension from the identical engine tree. CI covers the integration selection. The CUDA BF16 cases require the Pass 2 Blackwell smoke, which runs them with FlashAttention as the only enabled SDPA backend.

## Passes

- **Pass 1 complete** in `3e5f67e298` and `9b0b37d17f`. Scene uses packed rotary program attention with a versioned checkpoint receipt and verified CPU training and replay.

### Pass 2: Experiment declaration and Blackwell gate
- Implemented the experiment and froze the pre-scoring report in `7bc2ef9776`, `63a8799333` and `dfe93abc1f`. Etude expands eight full runs and two frames-on timing smokes. The paired TLA and FDN schedules and the common per-seed time budget have directed coverage. The CPU smoke published raw update 1 and replayed 175 decisions in four valid legs.
- The pass started at `b398325b49be75763d4ff918b35d594ab76ab1c3`. The scoped diff verifier rebuilt the dev extension and passed all 227 selected tests in 121.845 seconds. The public API and package boundaries checks passed, with MLX skipped. Etude validated the declarations and built a report from the CPU smoke.
- **Counterexample on Blackwell.** The forced FlashAttention gate passed both Transformer layouts exactly before and after Adam and passed GRU with frames on. GRU with frames off exceeded the BF16 value tolerance before Adam (0.0026245117 vs 0.002). The Transformer smoke ended in setup. The GRU/frames-on timing smoke finished ten updates. Both slots are released and the launcher estimates USD 0.53 while the shared rental settles. The report contains the measured timing, memory, guards and the GRU-only packed estimate.

- **Concept review at 72eced6a55** confirmed the counterexample is the only gate failure: frames-off GRU max legal log-prob discrepancy 2.04e-5 but value 2.62e-3; frames-on GRU value 1.95e-3 (passed). Hypotheses (unproven): cache composition, cuDNN TF32 inherited by BF16 stage setup (`learner.py:180–187`; `packed_gru.py:54–62` disables autocast only), kernel selection, reduction order. Smoke frames-on GRU: 17.29 warm s/update, 2.72 ms/learner row, six co-tenants, zero rejections/nonfinite. The USD 7.85 projection assumed GRU cost for every arm and is not a launch basis.

### Pass 2b scoring contract on the stacked checkout
- Done in `2e30ffbf11`/`243769f935`: standing arena, equal-time heuristic pairs, shared FDN pools, Torch CPU scoring; w160l8 Transformer replayed 4 legs/174 decisions in 25.47 s at 120 s/leg; CPU parity at `2e-6` on the stacked base; Etude checked all ten declarations. Direct sync to `origin/main` conflicted with the open MTG-698 stack (PR #742, still open at 2026-12-04) and was aborted.

- **Pass 2c complete on the stack** in `4a24061d51`, `021d2f1638`, and `8e138b1204`. The CUDA investigation reproduced the GRU failure on both revisions, and disabling cuDNN TF32 cleared the four-arm width-160 gate with a maximum value error of zero. Both timing smokes completed. The eight-run projection moved the endpoint to 300 updates at USD 11.90. The report has both checkpoint digests and the width-64 control observation.

- **Pass 2c verification.** From `3c4fe97d8f`, the scoped verifier passed 240 tests with four CUDA skips in 645.002 seconds before the endpoint edit. All four CPU parity cases passed in 82.69 seconds. Package boundaries passed 51 tests with one skip in 303.36 seconds, and the public API matched its snapshot. The Blackwell setup passed the four CUDA cases in 8.19 seconds on `021d2f1638`. The 300-update admission and scoring checks passed in 69.92 seconds. Etude's fresh check listed only the two smokes, and a read-only check with both archived checkpoint digests pinned in memory resolved all eight 300-update jobs.

- **Pass 3 admission and launch complete** in `67a7280ce8`. The combined tree passed the four-arm CUDA gate, the two timing receipts are pinned, and Etude launch `d750269f1bf1` placed all eight 300-update runs on `rp-pro6000-s8-d114a49fa368` at USD 17.16 committed against USD 20. The report records the parity and placement receipts.
- On synced `63774dfb3c`, the public API matched its snapshot, 52 package-boundary tests passed in 33.07 seconds, 16 precision and experiment tests passed in 25.00 seconds, and the four CPU parity cases passed in 8.48 seconds. With the pins committed, the admission fixture passed in 18.71 seconds and `verify_plan.py run --base 63774dfb3c4d46e24064849ac701bb290971343a` passed 234 tests in 179.617 seconds including the dev engine build.

### Pass 3 results

- Launch `d750269f1bf1` ended after 67–145 completed updates. All eight arms
  retained update 50 and rolling saves. Seven retained update 100. The report
  records the checkpoints, state manifests, health and throughput. Etude
  confirmed deletion of `rp-pro6000-s8-d114a49fa368` at 05:42 UTC and listed
  USD 3.42 committed. Recheck `etude limits` and `etude machines --all` for
  the settled bill after the RunPod ledger lag (six hours in Etude 0.5.3).
- **Placement counterexample.** Queue admission applied each USD 1.95 ceiling
  at the full USD 2.69/hour machine rate, giving all eight arms 2,609 seconds
  including setup. Six stopped at the worker deadline. The offline group
  planner gives the same eight declarations five hours at USD 1.77 per arm
  with 15 minutes of setup. Verify the actual worker deadlines at placement
  if the study runs again.
- **Projection counterexample.** Two runs hit 2 unreadable games in their
  latest 100 attempts. Their terminal receipts replayed the same granted
  flashback `PriorityCastSpell` rejection on the later local engine. The
  retained ledgers will feed the guard on resume. Review and realign must
  resolve the Scene projection and recovery contract before paid work resumes.
  Preserve paired settings and the USD 20 cap.
- From `3dea3bf816`, the scoped verifier built the dev extension and passed
  234 tests in 15.282 seconds. The guided replays matched both retained
  frames and errors in 0.37 and 0.41 seconds of replay time.

**Pass 5 complete** in `4a110290c2`. The cast repair and depth-8 Blackwell gate passed, and launch `f7dfdce6a9a8` placed all eight `cast-pricing` jobs on one Blackwell with 18,000 seconds per worker. The report records the replay limits, smoke receipts, and placement.

### Pass 6: Local CPU / `mini-r2` scoring, report, ledger, default decision
- **Scoring preflight and readout complete** in `e96655c514` and `cab64ef478`. Both frozen panels passed preflight, all eight corrected workers delivered u100, and one timing-artifact deal per format passed four Command replays on CPU. The readout consumes the sealed local score track and the corrected R2 training deliveries.
- `8f854666be` pairs early frames and endpoint FDN score differences by deal seed before bootstrapping. The three directed readout tests passed in 5.85 seconds. The diff verifier selected no local checks for the two scratch scripts from pass start `837d7238b0`.
- **Corrected training endpoint complete** in `a8fa5f199c`. The terminal readout verified all eight u300 runs, 80,360 readable games, both sets of checkpoint digests and the equal-time choices. The eight guard receipts passed. Etude deleted the Blackwell at 08:19 UTC. The 08:20 UTC estimate was USD 5.35 against USD 20. From `837d7238b0`, the scoped verifier passed 234 tests in 128.244 seconds. The terminal readout ran in 115.45 seconds.
- **Update-200 TLA scoring complete** in `9c90af7133`. Both Etude deliveries together contain 1,024 deals and 4,096 valid Command-replayed legs. The paired frames effects against `native-v4` were −0.20 points for GRU and +0.98 for Transformer. The early readout ran in 62.77 seconds.
- From `bb99c3cf52`, the scoped verifier passed 234 tests in 46.624 seconds,
  including the dev extension build. Two readout tests passed in 6.95 seconds.
  The live R2 readout took 36.20 seconds and saw metrics through updates
  106–130. The two CPU scorer smoke deals took 66.36 seconds and replayed
  757 decisions. Both CUDA and broad branch checks remain covered by the
  previous receipts and CI.
- Etude settled the study at USD 5.31 against USD 20, with no spend left
  reserved. The terminal Blackwell rental was deleted and billed USD 2.7570.
- From `ad73b17d23`, the endpoint recovery passed four directed readout
  tests in 2.75 seconds and 234 diff-verifier checks in 346.100 seconds,
  including the dev extension build.
- **Endpoint counterexample.** The host delivered 1,023 of 1,280 equal-time
  deals. Deal 40939 leg 2 for `gru-frames@73702` against `native-v4` reproduced
  the 120-second wall-clock timeout in two exact retries, the second with
  the bulk workers stopped. All three deliveries replay cleanly and share
  the same action and digest prefix. None can fill the equal-time or
  equal-update cell. Runtime recovery under the unchanged deadline did not
  work, so the frozen all-valid panel could not finish. Review and realign
  the scoring deadline or recovery policy before resuming. Do not silently
  score the truncated leg or change the deadline.
- The live CPU run is stopped. The corpora, complete update-200 panel and
  sealed endpoint evidence remain in the study track and R2. FDN and
  own-u50 endpoint scoring did not start. The readout is
  `.runs/tla-scene-encoder-2x2/readout-endpoint-stop.json`. It took 65.08
  seconds, verified all eight training guards, counted the invalid deal in
  two panels plus 2,689 missing panel entries, and withheld promotion.
- From `06bc4c9f3d`, the endpoint report and ledger passed 239 scoped checks
  in 73.768 seconds. No model defaults changed.

  After scoring is realigned, the following is the path to the existing
  evidence and arena-scoped scorer. Use the engine and catalog from
  `4a110290c2`. The helper holds stages separately so Etude 0.5.1 does not
  deduplicate TLA and FDN matches that share keys.

  ```sh
  study_dir="$PWD/.runs/tla-scene-encoder-2x2"
  doppler run --project manabot --config prd -- env \
    ETUDE_HOME="$study_dir/etude-home" \
    ETUDE_TRACK_DIR="$study_dir/track" \
    ETUDE_OUTPUT_DIR="$study_dir/out" \
    MANABOT_EVAL_DEVICE=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    uv run --no-sync python -u .lf/scratch/mtg-737/score_endpoint.py
  doppler run --project manabot --config prd -- env \
    ETUDE_HOME="$study_dir/etude-home" \
    uv run --no-sync python .lf/scratch/mtg-737/read_comparison.py \
      --track "$study_dir/track" --output "$study_dir/readout.json"
  ```

  Transfer the paired intervals, frames interaction and vocabulary counts
  to the report. Apply the default rule and update `experiments/ledger.tsv`.
  If promoted, change `SceneConfig` and `ScenePolicy()` together and pin
  historical jobs and smoke configs.
- For checkpoints from `67a7280ce8`, use that revision's engine and catalog.
  The archived scorer admitted both 64-deal panels and found 257 of 262 FDN
  main-deck names absent from TLA training mains.
