# MTG-737: Modernize Scene program Transformer and run 2×2 encoder × card_frames comparison on Blackwell

## Outcome ("Done when")

1. **Modernized Scene program Transformer in `manabot/backends/torch/scene_policy.py`:**
   - Every `ScenePolicy(..., encoder="transformer")` encodes variable-length card and runtime programs (`len > 2`) with a 2-layer `ProgramBlock` stack using varlen jagged FlashAttention (`attend_jagged`), FP32 per-head `qk_rms_norm`, split-half FP32 RoPE (`theta=10000`), aligned head count matching `SceneConfig.heads`, and a final pre-pool `LayerNorm` (`program_norm`) before `pool_programs`.
   - Padded length buckets (`ProgramBucket`, `ProgramTable.buckets`), stock `nn.TransformerEncoderLayer`, and additive sinusoidal PE (`ScenePolicy.frequencies`) are deleted.
   - Existing GRU Scene checkpoints (`encoder="gru"`, including MTG-698 `card_frames=False/True` checkpoints) reopen and produce bit-identical scores; pre-modernization `encoder="transformer"` checkpoints are refused cleanly as `UnsupportedPolicy`.
   - Collection-vs-learner parity passes before and after fused Adam for both `encoder in ("gru", "transformer")` × `card_frames in (False, True)` on CPU float32 (`atol=2e-6`) and CUDA BF16 (`atol=2e-3`), with zero nonfinite gradients or rejected steps.
2. **Controlled 2×2 training on one shared Blackwell (`rp-pro6000-s8`, USD 20 cap):**
   - All 8 runs — `{gru, transformer} × {card_frames=False, card_frames=True} × 2 seeds` — complete on the shared `rp-pro6000-s8` template under USD 20 total paid spend, with verified training health guards (`rejected_steps == 0`, `nonfinite_count == 0`, `behavior_log_ratio_selected_abs_max < 0.2`, `unreadable` rate `< 0.01`) and confirmed rental cleanup.
3. **Replay-verified TLA + FDN zero-shot scoring (local CPU / `mini-r2`, USD 0):**
   - All 4 arms (both seeds) are scored with zero failed Command replays across 64 deck-disjoint held-out TLA deals (`u200` early + endpoint equal-update & equal-time, H2H and vs `native-v4`, plus own `u50` sanity) and 64 held-out FDN zero-shot deals (`experiments/data/mtg540/pools-v1/corpus.json`).
4. **Report, ledger, and architecture recommendation:**
   - `experiments/reports/tla_scene_encoder_2x2.md` commits its pre-scoring hypothesis before any scored run and records full throughput (`s/upd`, `ms/row`, phase medians), 95% whole-deal bootstrap CIs, per-seed and pooled tables, and a clear architecture recommendation for `SceneConfig.encoder` and `SceneConfig.card_frames`.
   - `experiments/ledger.tsv` records the resulting verdicts for the modernized program Transformer and `card_frames` interaction at scale. Any clear, guard-clean win updates the Scene default in the same PR; otherwise defaults stay unchanged and the verdict is recorded.

## Acceptance check

**Local code + parity check (Pass 1):**
```sh
uv run --extra dev --extra artifacts --extra evaluation pytest \
  tests/model/test_scene_programs.py \
  tests/model/test_scene_checkpoint.py \
  tests/training/test_scene_self_play.py \
  tests/eval/test_tla_scene_object_stats.py \
  tests/eval/test_tla_scene_encoder_2x2.py -q
```
Expected: all tests pass (including `encoder="transformer"` × `card_frames={False,True}` CPU float32 parity `<= 2e-6`, RoPE position sensitivity, jagged vs single-program equivalence, checkpoint round-trip & legacy GRU compatibility, and offline `etude check experiments/tla_scene_encoder_2x2.py`).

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
Expected: offline check validates the smoke + 4×2 training jobs and evaluation schedule; report displays the 2×2 training curves (`PERF` + `ML` + Scene module norms), TLA held-out scores (`u200`, equal-update, equal-time), and FDN zero-shot scores, matching `experiments/reports/tla_scene_encoder_2x2.md`.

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

- `SceneConfig.__post_init__`: when `self.encoder == "transformer"`, require `(self.width // self.heads) % 2 == 0` (even head width for RoPE). Training jobs additionally call `validate_training_model` to enforce `head_width % 8 == 0` for CUDA BF16 FlashAttention.
- `scene_architecture(model)`:
  - When `model.encoder != "transformer"`: unchanged dict (guarantees zero breakage for existing MTG-698 / MTG-609 GRU checkpoints).
  - When `model.encoder == "transformer"`: adds `"program_encoder": "rope_qk_norm"`.
- `read_scene_checkpoint`: if `model.encoder == "transformer"` and `architecture.get("program_encoder") != "rope_qk_norm"`, raise `UnsupportedPolicy` with `written_at(record)` before parameter loading.

## 2×2 Experiment design (`experiments/tla_scene_encoder_2x2.py`)

### Scale and training recipe (choices made for review)

- **Architecture size:** `w160l8` (`width=160, heads=5 (5×32), depth=8`, matching `tla-v2` and `ScenePolicy`'s default width/depth) — exercises non-4 aligned heads (`5×32`, impossible at `w64l2` where `heads=4`) and tests `encoder × card_frames` at real scale. *(Passed over: `w64l2`, which does not exercise non-4 heads and plateaued at ~17% vs `native-v4` in MTG-698.)*
- **Training population:** `tla_trophy.playable("train")` (7,859 closed-decklist `pools-v2` train pools, matching standing `tla-v3`, staged via `corpus_input()`), strictly disjoint from `pools-v2` `"held_out"`. *(Passed over: 134-deck `frontier.corpus()`, which risks deck memorization at `w160l8`.)*
- **Learning & rollout settings (identical across all 4 arms):**
  - `DampedPolicyLearning` with `tla-v3` proven stabilizers: `logit_z_loss=1e-4`, `tau_scale=0.1`, `advantage_quantile=0.75`, `min_advantage=0.01`, `epochs=1`, `IterationSchedule(steps=2000, reference_steps=10_000)`, `ema=0.999`.
  - Precision: `bf16` on CUDA (`float32` on CPU smoke), fused Adam.
  - Rollout & chunking: `streams=32`, `transitions=64`, `batch_closure="complete-games"`, `collection_rows=32`, `learner_rows=64`, `minibatch_rows=64`, `workers=2`, `threads=1` (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` — matches `rp-pro6000-s8`'s 16 vCPUs / 8 slots with zero CPU oversubscription), `unreadable_threshold=0.01`, `combat_probe_every=0`.
  - Target: `updates=400`, `checkpoint_every=50`, `checkpoint_weights="raw"`, seeds `(73701, 73702)`.
  - **Smoke-gated budget guard:** Pass 2 runs a 10-update Blackwell smoke (`tf-frames-smoke` + `gru-frames-smoke`, or `tf-frames-smoke` + parity pytest) measuring actual `s/upd`, VRAM, and RSS. If projected 8-run total spend on `rp-pro6000-s8` ($2.69/hr all-in) at `u400` exceeds `$15` (leaving `$5` margin under the `$20` cap), widen `minibatch_rows=128, learner_rows=128` or tighten `streams=16` / `updates=300` (keeping `u200` + endpoint) *before* committing the frozen pre-scoring report and launching the 8-run 2×2.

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

- **TLA held-out panel:** 64 deck-disjoint `pools-v2` held-out deals (`tla_scene_object_stats.PANEL`, verified against `corpus_input().sha256`; 4 crossed legs/deal = 256 games/seed, 512 pooled).
  - **Early (`u200`):** 4 arms vs `native-v4` + 4 primary 2×2 H2H edges (`tf-base vs gru-base`, `tf-frames vs gru-frames`, `gru-frames vs gru-base`, `tf-frames vs tf-base`).
  - **Endpoint — equal-update:** 4 arms vs `native-v4` + all 6 pairwise H2H matchups among the 4 arms + each arm endpoint vs own `u50` (first 16 deals).
  - **Endpoint — equal-time:** 4 primary 2×2 H2H edges + diagonal `tf-frames vs gru-base`, pairing checkpoints via `checkpoint_at_time(checkpoints, min(t_a, t_b))` (reusing equal-update matches when both select endpoint; reporting remaining seconds and co-tenancy).
- **FDN zero-shot panel:** 64 deals from the first 128 playable held-out pools in `experiments/data/mtg540/pools-v1/corpus.json` (`FDN_CORPUS_SHA256 = e82e522f...`), 4 crossed legs/deal = 256 games/seed, 512 pooled.
  - **Endpoint:** 4 arms vs `native-v4` + 4 primary 2×2 H2H edges + diagonal `tf-frames vs gru-base`.
  - *(Note: `experiments/data/mtg409/pools-v2/corpus.json` and `experiments/data/mtg540/pools-v1/corpus.json` are absent in this fresh worktree and verified in `experiments/data.manifest.json`; fetch locally with `manabot.data` before local eval.)*
- **Statistics:** 95% CIs via 2,000 whole-deal bootstrap resamples (`seed=73792001`, shared deal indices across seeds), draws = 0.5, invalid/replay-failed games counted separately.
- **Training health report (`report()`):** Uses `PERF` + `ML` (putting stability counters, losses, gradient norm, relative parameter change, and behavior log-ratio in the overview) followed by a compact Scene module-norm group (`gru`, `transformer`, `program_norm`, `blocks`, `words`, `score`, `value`) after the core panels so readers can trace any instability to program encoder vs board trunk.

### Pre-scoring hypothesis (committed before scoring in `experiments/reports/tla_scene_encoder_2x2.md`)

- **Question:** At `w160l8` on Blackwell BF16, how do the modernized program Transformer (`attend_jagged`, `qk_rms_norm`, aligned `5×32` heads, RoPE, final `LayerNorm`) and `card_frames` affect playing strength on held-out TLA (`u200` and endpoint, equal-update and equal-time), zero-shot FDN transfer, and training throughput?
- **Expectations:** (1) Modernized Transformer matches or approaches GRU throughput (~1.0–1.2× `s/upd` and `ms/row`), removing the stock padded Transformer's ~1.3–1.5× penalty; (2) Modernized Transformer outperforms GRU on held-out TLA and zero-shot FDN via bidirectional RoPE attention over card ASTs; (3) `card_frames=True` accelerates early TLA learning (`u200`), with possible interaction with encoder capacity by endpoint.
- **Strongest confounds:** Two training seeds per arm (±3–5 pp seed variance); shared 8-slot co-tenancy can vary `training_seconds` if sibling runs finish earlier (mitigated by reporting equal-update, equal-time with unused seconds, and warm per-row phase medians); FDN binds a few unseen normalized word keys to zero embeddings identically across arms.
- **Cost cap:** USD 20 paid total.

## Affected surfaces and consumers

- `manabot/scene/input.py` — `ProgramBucket` removed; `JaggedPrograms` added; `ProgramTable` updated.
- `manabot/scene/config.py` — even head-width validation for `encoder == "transformer"`.
- `manabot/scene/checkpoint.py` — `scene_architecture` adds `"program_encoder": "rope_qk_norm"` only for `encoder == "transformer"`; `read_scene_checkpoint` rejects pre-modernization transformer checkpoints with `UnsupportedPolicy`.
- `manabot/backends/torch/scene_policy.py` — `attend_packed`, `apply_rope`, `ProgramBlock`, `program_norm`, `rope_frequencies`; removes `nn.TransformerEncoderLayer`, sinusoidal `frequencies`, and bucket loop.
- `experiments/scene_mode_binding.py` — consumer of `ScenePolicy(encoder="transformer")`; continues working without API changes (verify with `--fixture`).
- `experiments/tla_scene_encoder_2x2.py` & `experiments/reports/tla_scene_encoder_2x2.md` — new 2×2 experiment module and report.
- `experiments/ledger.tsv` — append verdicts after scoring.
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

- No changes to v11 `ActorCritic`, `decision_memory.py` transformer, `separate-gru`, `torch.compile`, or Rust `managym` engine code.
- No bespoke per-Task Etude on-demand template (uses existing shared `rp-pro6000-s8`).
- No Scene-vs-v11 recipe promotion in this Task (only Scene's own `encoder` / `card_frames` defaults if clearly warranted).

## What goes

- `ProgramBucket` and `ProgramTable.buckets` in `manabot/scene/input.py`, plus the power-of-2 bucketing loop in `ProgramRanges.table`.
- Stock `nn.TransformerEncoderLayer`, additive sinusoidal `ScenePolicy.frequencies`, and the bucket loop in `manabot/backends/torch/scene_policy.py`.
- Direct `.linear1` / `.linear2` and `table.buckets` assertions in `tests/model/test_scene_programs.py` (replaced by `ProgramBlock` MLP and `table.jagged` checks).
- Old MTG-671 scratch plan content replaced by this MTG-737 plan.
- **Must survive:** all existing GRU checkpoints and tests (`card_frames=False/True`), `SceneInference` printing cache contract, `experiments/tla_scene_object_stats.py` and its tests, `experiments/scene_mode_binding.py`, and all public API snapshots (`scripts/public_api.py check`).

## Passes

### Pass 1: Modernized program Transformer, jagged input, checkpoint contract, and local verification
- *Goal (de-risks core mechanism first):* Implement `JaggedPrograms`, `attend_packed`, `apply_rope`, `ProgramBlock`, `program_norm`, `SceneConfig` validation, and `scene_architecture` versioning; delete `ProgramBucket`, sinusoidal PE, and `nn.TransformerEncoderLayer`.
- *Tests & checks:*
  - Update `tests/model/test_scene_programs.py`: verify `table.jagged`, single-program vs multi-program jagged parity, RoPE position sensitivity (swapping token order changes pooled span output even for identical token multisets), `qk_rms_norm` + `program_norm` active gradients, and `SceneInference` cache refresh.
  - Update `tests/model/test_scene_checkpoint.py`: parametrize over `encoder in ("gru", "transformer")` × `card_frames`, verify legacy GRU checkpoint compatibility and `UnsupportedPolicy` on legacy transformer architecture receipt.
  - Update `tests/training/test_scene_self_play.py`: parametrize `test_train_mode_collection_and_learner_agree_before_and_after_update` over `encoder in ("gru", "transformer")` × `card_frames in (False, True)` (CPU float32 `atol=2e-6`, CUDA BF16 `atol=2e-3`).
  - Run `uv run python scripts/public_api.py check`, `experiments/scene_mode_binding.py --arm baseline --seed 609 --fixture`, and measure local CPU `w160l8` 1-deal eval timing to confirm eval wall time on `mini-r2`.
- *What it proves:* Architecture, RoPE, jagged SDPA, gradient flow, checkpoint compatibility, and CPU float32 parity all work cleanly before spending any GPU dollars.

### Pass 2: Experiment declaration, pre-scoring report, and Blackwell CUDA BF16 parity + throughput smoke
- *Goal (de-risks GPU parity, FlashAttention dispatch, and $20 budget):* Write `experiments/tla_scene_encoder_2x2.py`, offline schedule/config unit tests (`tests/eval/test_tla_scene_encoder_2x2.py`), and the pre-scoring opening of `experiments/reports/tla_scene_encoder_2x2.md`.
- Run `uv run etude check experiments/tla_scene_encoder_2x2.py` and local CPU smoke (`etude train` 1 update + 1-deal replay).
- Commit and run a 10-update CUDA BF16 smoke on Blackwell whose setup runs `tests/training/test_scene_self_play.py -k 'train_mode_collection_and_learner_agree and cuda'` (all 4 encoder × card_frames cases) and logs `s/upd`, `ms/row`, VRAM, and RSS for `tf-frames` and `gru-frames` at `w160l8`.
- Verify 1-deal Command replay of the CUDA smoke checkpoints; confirm projected 8-run cost fits safely under USD 20 (adjust `updates`/`minibatch_rows`/`streams` if projected > $15 and commit the final frozen pre-scoring hypothesis before Pass 3).

### Pass 3: Controlled 2×2 training on shared `rp-pro6000-s8`
- Set `etude limit set tla_scene_encoder_2x2 --max-usd 20` and queue all 8 runs (`{gru, transformer} × {False, True} × {73701, 73702}`) onto `rp-pro6000-s8`.
- Monitor via `etude status` / `etude wait` until all 8 runs finish and rentals are confirmed deleted.
- Extract active `training_seconds`, warm phase medians (`ms/row`, `s/upd`), peak VRAM/RSS, unreadable counts, numerical guards, and checkpoint SHA-256 pins (`u50`, `u200`, equal-time, endpoint).

### Pass 4: Local CPU / `mini-r2` TLA + FDN scoring, report, ledger, and default decision
- Fetch `experiments/data/mtg409/pools-v2/corpus.json` and `experiments/data/mtg540/pools-v1/corpus.json` via `manabot.data` if absent locally.
- Run Etude evaluation on local CPU / `mini-r2` (USD 0, float32, Command replay-verified) for TLA (`u200`, equal-update endpoint, equal-time endpoint, own `u50`) and FDN zero-shot (64 deals).
- Compute per-seed and pooled scores with 95% whole-deal bootstrap CIs (`2,000` resamples, seed `73792001`), verify zero failed replays, and complete `experiments/reports/tla_scene_encoder_2x2.md` with throughput, strength, and clear architecture recommendations.
- Update `experiments/ledger.tsv` and, if evidence supports promoting `encoder` or `card_frames` as Scene's default, apply the default change and re-run targeted tests.
