# MTG-737: Modernize Scene program Transformer and run 2×2 encoder × card_frames comparison on Blackwell

## Outcome ("Done when")

1. **Modernized Scene program Transformer in `manabot/backends/torch/scene_policy.py`:**
   - Every `ScenePolicy(..., encoder="transformer")` encodes variable-length card and runtime programs (`len > 2`) with a 2-layer `ProgramBlock` stack using varlen jagged FlashAttention (`attend_jagged`), FP32 per-head `qk_rms_norm`, split-half FP32 RoPE (`theta=10000`), aligned head count matching `SceneConfig.heads`, and a final pre-pool `LayerNorm` (`program_norm`) before `pool_programs`.
   - Padded length buckets (`ProgramBucket`, `ProgramTable.buckets`), stock `nn.TransformerEncoderLayer`, and additive sinusoidal PE (`ScenePolicy.frequencies`) are deleted.
   - Existing GRU Scene checkpoints (`encoder="gru"`, including MTG-698 `card_frames=False/True` checkpoints) reopen and produce bit-identical scores; pre-modernization `encoder="transformer"` checkpoints are refused cleanly as `UnsupportedPolicy`.
   - Collection-vs-learner parity passes before and after fused Adam for both `encoder in ("gru", "transformer")` × `card_frames in (False, True)` on CPU float32 (`atol=2e-6`) and CUDA BF16 (`atol=2e-3`), with zero nonfinite gradients or rejected steps.
2. **Controlled 2×2 training on one shared Blackwell (`rp-pro6000-s8`, USD 20 cap):**
   - All 8 runs — `{gru, transformer} × {card_frames=False, card_frames=True} × 2 seeds` — complete on the shared `rp-pro6000-s8` template under USD 20 total paid spend, with verified training health guards (`rejected_steps == 0`, `nonfinite_count == 0`, `behavior_log_ratio_selected_abs_max < 0.2`, `unreadable` rate `< 0.01`). The USD 20 limit covers the paid smoke too. Cleanup means this study's slots are released and the launcher's settled spend is recorded; the shared machine's deletion is checked only once its last tenant (possibly another Task) leaves.
3. **Replay-verified TLA + FDN zero-shot scoring (CPU, USD 0):**
   - All 4 arms (both seeds) are scored with zero failed Command replays across 64 deck-disjoint held-out TLA deals (`u200` early + endpoint equal-update & equal-time, H2H and vs `native-v4`, plus own `u50` sanity) and 64 held-out FDN zero-shot deals (`experiments/data/mtg540/pools-v1/corpus.json`), apart from the named TLA exception below.
4. **Report, ledger, and architecture recommendation:**
   - `experiments/reports/tla_scene_encoder_2x2.md` commits its pre-scoring hypothesis before any scored run and records full throughput (`s/upd`, `ms/row`, phase medians), 95% whole-deal bootstrap CIs, per-seed and pooled tables, and a clear architecture recommendation for `SceneConfig.encoder` and `SceneConfig.card_frames`.
   - `experiments/ledger.tsv` records the measured Transformer and `card_frames` contrasts and the **directed default (2026-12-05): modernized Transformer, `card_frames=False`** for both `SceneConfig` and direct `ScenePolicy()`, with its supporting evidence and uncertainty. The pre-registered promotion rule is reported only as a historical comparator, as far as its inputs allow; no code selects the default (ml-research direction: no frozen switch rules, bring a best guess for approval).
   - **Deal 40939 exception (recommended, ship-review decides):** `gru-frames@73702` vs `native-v4` deal 40939 leg 2 timed out at 120 s and again at 300 s on the same action prefix. It stays an identified unscored deal; the affected cells (that native-v4 cell at equal time and equal update, and the pooled equal-update frames interaction) are reported as unavailable, never as a draw or dropped. Alternative passed over: a third, separately declared scoring protocol — nothing in the receipts suggests a longer cap terminates the game.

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
receipts pinned, Etude also declares the eight training runs. The Etude page
displays the 2×2 training curves (`PERF`, `ML`, Scene module norms).
`experiments/reports/tla_scene_encoder_2x2.md` displays the complete-deal
TLA and FDN scores, coverage and supplying environments.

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
  - **Endpoint — equal-time (primary):** per seed, one common active-time budget `T_seed = min` of the four arms' endpoint `training_seconds`; each arm contributes one checkpoint `checkpoint_at_time(checkpoints, T_seed)` to every comparison in the panel (update, seconds and unused budget recorded per arm). Score all six H2H pairs and each arm against `native-v4`. The three duels against incumbent `gru-base` inform the historical comparison.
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
- **Historical decision rule (pre-registered, now a comparator only):** incumbent `gru-base`; a challenger wins both seeds at equal-time H2H with a Bonferroni 98.33% lower bound above 50%, clean guards, and FDN vs `native-v4` within 3 pp. The report states how this rule fared; it does not set the default (see Outcome 4).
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
- **Scoring is sealed.** The four-worker equal-time resume measured 13.88 GiB peak RSS. Use the sealed readout for review. Do not run `score_endpoint.py` or start `etude.eval.worker` processes. Keep remaining checks lightweight and single-worker, with broad suites left to CI.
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

## Review targets (concept review at fd5fd1fa48, covering 64e7b6478a..44168133ee)

Met and closed: fresh defaults Transformer/frames-off with GRU reopen and stock-Transformer refusal (`c2c4c9334e`); shared `CastPrice` in `play.rs` (`c22bf78058`, Iroh + cast oracle passed; Engine Budget comparison left to CI); main integrated through `53d535a912`. The old "finish 40939 at 300 s" target was falsified by the probe and is replaced by the exception above. Review against these checks:

1. **Every scheduled deal except 40939 has a scored four-leg result.** Sealed coverage is u200 1,024/1,024, equal time 1,279/1,280, equal update 1,279/1,280, FDN 1,152/1,152, own-u50 128/128. The readout records the supplying run and environment for each score. Only the two TLA entries for 40939 are unscored (same match, timed-out leg 2), with zero failed Command replays. The independent FDN 40939 scored.
2. **One reading of playing strength.** Closed in `a66880ac14`. Etude shows training curves only, and the study report gives the reader's complete-deal tables, coverage, and source. The test uses a complete deal and the three-leg counterexample that Etude's game-row curve would score at 1/3.
3. **No active winner selection.** Closed in `a66880ac14`. The reader emits paired estimates, coverage, the historical 98.33% interval and FDN delta, and the equal-time common-opponent contrast (frames off: +3.52 pp [−0.20, +7.43]). Original preregistration and earlier readouts are preserved.
4. **The report answers the question.** `experiments/reports/tla_scene_encoder_2x2.md` gives per-seed and pooled (where eligible) equal-time and equal-update H2H for all six pairs, vs `native-v4`, frames interaction, FDN zero-shot endpoint and own-u50, with the 40939 exception and its affected cells named; how the historical rule fared; and the directed Transformer/frames-off default with evidence and uncertainty. `experiments/ledger.tsv` matches.
5. **Synced before publication.** Synced through `53d535a912` in `3779117c0b`, with both the prepared/phased and Iroh Scene tests. Keep the writer archive regardless of later syncs.

## Handoff to ml-review

No implementation pass remains. Review the final tables, interpretation and
receipts in `experiments/reports/tla_scene_encoder_2x2.md` and the standing
choices in `experiments/ledger.tsv` against the sealed `readout-300s.json`
and `tables-300s.md` under `.runs/tla-scene-encoder-2x2/`. The equal-update
frames-off duel favors the Transformer in both seed point estimates
(51.76% [48.44, 54.88] pooled), while the equal-time duel is near-even.
Every arm gained against its own u50 checkpoint on the small panel.
The directed Transformer/frames-off default is in place. Accepting the
explicit TLA exception stays with ship-review.

Closeout checks from `d092a8ed97`: the report tables and receipt counts
match the sealed JSON and Markdown (0.05 s), the public API snapshot matches
(3.45 s), and nine single-worker docs, package-boundary, Scene checkpoint
and Etude display checks passed (3.22 s pytest, 6.89 s elapsed). The
exact-base verifier preview selected a native dev-wheel build for the
report path. No build was needed for the prose-only closeout. Leave that
integration gate and Engine Budget to CI.

## Deferred findings

- **Full-panel demand vs 40939 exception (for ship-review):** every other score is sealed. Recommend closing with the explicit exception rather than changing the declared environments.
- **Why 40939 runs so long** (same 527-action prefix, unequal wall time; receipts cannot tell a long game from a loop): File Task only if another deal reproduces it; an engine/policy investigation needs separate evidence.

- **Rust exclusion revisited (for ship-review):** the Exclusions bar on `managym` changes is lifted for the Scene cast projection only, because two real arms stopped inside it. Alternative passed over: File Task and wait on MTG-699 — it would leave this study unable to run.
- **Single-architecture declaration** (`tla_scene_encoder_2x2.settings` builds a v11 `ModelConfig` beside `SceneConfig`): File Task — owned by MTG-699; adapt the declaration when that lands. The frozen writer stays reproducible.
- **Per-array `from_numpy` on collection cache misses** (`scene_policy.py:335–349`): Drop unless a profile shows collection-side H2D cost matters.
- **Pairwise equal-time duels** (`min(t_a, t_b)`): Drop; the common per-seed budget replaces them.

## Results so far

- **Pass 1** (`3e5f67e298`, `9b0b37d17f`): packed rotary program attention, versioned receipt, CPU parity `1.79e-7`, GRU checkpoints bit-identical, old Transformer → `UnsupportedPolicy`.
- **Pass 2/2b/2c** (`7bc2ef9776`…`8e138b1204`): experiment + frozen pre-scoring report; cuDNN TF32 off (owned by `precision.py`) cleared the four-arm BF16 gate (frames-off GRU had failed at 2.62e-3).
- **Pass 3** (`67a7280ce8`): launch `d750269f1bf1` stopped at 67–145 updates (solo-rate worker deadlines; granted-flashback cast rejection). Evidence retained.
- **Pass 5** (`4a110290c2`): cast repair + depth-8 Blackwell gate; launch `f7dfdce6a9a8`, 18,000 s per worker on one Blackwell.
- **Pass 6** (`e96655c514`…`06bc4c9f3d`): all eight u300 runs healthy (max selected behavior log-ratio 0.039, zero rejected/nonfinite/unreadable); throughput Transformer/GRU 1.045×/1.056× (frames off), 1.075×/1.086× (frames on); u200 TLA complete (1,024 deals, 4,096 legs; frames effect vs native-v4 −0.20 GRU, +0.98 TF); equal-time budgets 3,061.11 s / 2,776.34 s. Endpoint stopped at 1,023/1,280 equal-time deals on the deal-40939 timeout; FDN and own-u50 not started. Study settled USD 5.31; Blackwell deleted.
- **Pass 7** (`7307c8724e`…`fdbea6062d`): synced `64e7b6478a`; shared cast terms; Transformer/frames-off defaults; arena-scoped resumable 300 s readout. 300 s probe on 40939: leg 2 timed out at 309.34 s after 527 decisions matching the 120 s prefix; all four recordings replay (772 decisions). Readout coverage: u200 1,024/1,024, equal-time 1,022/1,280, equal-update 127/1,280, FDN 0/1,152, own-u50 0/128.
- **Pass 8** (`a66880ac14`, `6085c76909`): one complete-deal readout, no automated winner, main synced through `3e8d6020e2` with both native Scene tests; equal-time complete except 40939, with a 49.61% [46.48, 52.54] frames-off duel and +3.52 pp [−0.20, +7.43] against the common opponent. Both comparisons inform the directed default and neither establishes a strength win. FDN sealed 231/1,152 deals (including its separate 40939) and stopped cleanly with 921 still pending. Equal-update and own-u50 remain at 127/1,280 and 0/128.
- **Pass 9 FDN** (`e22cd8898c`): 1,152/1,152, zero failed Command replays. Frames-off Transformer scored 52.54% [49.02, 56.05] in the direct GRU duel and +2.34 pp [−1.56, +6.05] vs native-v4. With frames on, the common-opponent delta reversed to −5.27 pp [−9.18, −1.56].
- **Pass 9 closeout:** sealed equal-update run `ab2c84d7f832` supplied 1,152 entries and own-u50 run `2d3e17d3c2f9` supplied 128. Both used the amended TLA environment. The final readout accounts for 4,862 scored and two invalid scheduled entries.
