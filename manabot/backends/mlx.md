# MLX Metal evaluation (Apple Silicon)

`manabot.backends.mlx` is a forward-only [MLX](https://ml-explore.github.io/mlx/)
inference backend for fast Apple Silicon Metal evaluation. It loads portable
v11 `.safetensors` policy checkpoints
([policy checkpoints](README.md#policy-checkpoints)) and scores host-prepared
[`Prepared`](../policy/README.md) batches. Vector and managed Etude workers
load policies through `manabot.eval.agent_loader` and keep them resident in
`manabot.eval.agents.PolicyCache`. Academy search uses the same inference
backend to read policy logits and critic values.

Training, belief and hand-prediction models, and local scalar CPU evaluation
(`manabot/eval/local.py`) run on PyTorch ([backends](README.md)). Model changes
land in PyTorch (`manabot/backends/torch/policy.py`); changes that should
evaluate on Metal also land in the MLX forward (`manabot/backends/mlx/policy.py`).

## Quickstart

Install the optional `mlx` extra alongside `evaluation` on Apple Silicon:

```sh
uv sync --extra evaluation --extra mlx
```

On Apple Silicon, managed and standalone vector evaluations select MLX for
supported v11 checkpoints and use `bf16` by default at `hidden_dim >= 160`.
Standalone vector evaluation defaults to two workers when there are enough
games to fill both vectors. Fetch the held-out trophy corpus and play two
deals with a seeded `w160l8` checkpoint.

```sh
uv run --extra artifacts python -m manabot.data fetch experiments/data/mtg409/pools-v2/corpus.json
uv run --extra evaluation --extra mlx python -m experiments.eval_throughput \
  --random-width 160 --deals 2 --slots 4 --replay-workers 1 \
  --output-dir .runs/mlx-eval-check
```

Pass `--checkpoint PATH` in place of `--random-width 160` to score a saved
policy. The evaluation guide describes Etude's worker pool and CLI options.
[Etude evaluation](../../docs/evaluation.md#etude-evaluation)

From Python, `manabot.eval.agent_loader.load_with_precision` (or `mlx_logits`)
is the standard evaluation entry point. The same forward is available through
the backend resolver.

```python
from pathlib import Path

from manabot.backends import resolve
from manabot.eval.agent_loader import mlx_logits

# Managed evaluation helper (validates precision, MLX scorability, Metal placement):
score = mlx_logits(Path(".runs/example/self-play-raw.safetensors"), "bf16")
logits = score(prepared)  # float32 NumPy [B, A], -1e8 off legal actions

# Equivalent direct calls through resolve("mlx"):
backend = resolve("mlx", precision="bfloat16")
policy, obs_space = backend.load_policy(Path(".runs/example/self-play-raw.safetensors"))
policy.to("gpu")
policy.prepare_inference()  # casts fixed weights once and caches the encoded catalog
logits = policy.evaluate_logits(prepared)
```

`prepared` is a host-validated `Prepared[np.ndarray]` batch built by
`manabot.eval.agents.prepare_batch(obs_batch, spec)` (or `manabot.policy.prepare.prepare`): every
integer lookup (definition rows, record vocabulary, legal actions, packed GRU
schedules, shared-effect routes, belief rows, recent events, and
decision-memory prefixes) runs on the host in NumPy and Rust, so the Metal
forward runs only gathers, scatters, and arithmetic. `evaluate_logits` skips
critic computation and returns float32 legal-masked logits `[B, A]` on the
host; `load_with_precision` additionally sets illegal entries to `-inf`.

## Install and boundaries

The `mlx` extra installs only on macOS with Apple Silicon:

```sh
uv sync --extra mlx
```

Without it, `resolve("mlx")` raises `ImportError` naming the `mlx` extra, and
`agent_loader.mlx_available()` returns `False` so automatic device selection
falls back to Torch MPS or CPU. `manabot/backends/mlx/` is the only package
that imports `mlx` (`tests/test_package_boundaries.py` enforces this).

## Supported checkpoints and fallback

The MLX forward loads portable `.safetensors` v11 `ActorCritic` checkpoints.
Older PyTorch pickle checkpoints must be converted before use with MLX
([convert an older `.pt` checkpoint](README.md#convert-an-older-pt-checkpoint)):

```sh
uv run python -m manabot.backends.convert .runs/example/checkpoint.pt
```

MLX supports these v11 `ModelConfig` features:

- catalog and hashed record vocabularies (`world="world"` and `world=None`),
  `definition_names`, and saved v11 `input_readings`;
- scalar and `categorical_wdl` critics and every `value_aggregation` mode
  (`masked_mean`, `historical_mean`, `value_token`, `attention_readout`);
- object attention on or off (`attention_on`), QK-RMSNorm (`attention_qk_norm`,
  `attention_qk_norm_scale`), exclusive self-attention (`attention_exclusive`),
  `stream_norm`, `focus_film`, and `policy_film`;
- `recent_events`, belief rows (`belief_count_buckets`,
  `belief_card_vocab_size`, `belief_owner_role_vocab_size`,
  `belief_hidden_zone_vocab_size`), and `decision_memory` (`gru` with serving
  fold and `transformer`, 1 or 4 summaries).

`manabot.backends.inference.MLX_MODEL_FIELDS` declares the set of `ModelConfig`
fields the MLX forward implements. A test in `tests/eval/test_etude_agents.py`
checks that each `ModelConfig` field has a support decision.

- `select_device(checkpoints=(path,))` checks whether MLX can score the
  checkpoint from its header. Scene checkpoints and v11 checkpoints with a
  nondefault unsupported `ModelConfig` field fall back to Torch MPS or CPU on a
  Mac.
- An explicit `--device mlx` request or call to `mlx_logits` refuses an
  unsupported checkpoint with `ValueError` naming Scene or the unsupported
  `ModelConfig` field.

## Surface and layout mapping

`manabot/backends/mlx/` consists of seven forward-only modules (`__init__.py`,
`arrays.py`, `checkpoint.py`, `decision_memory.py`, `gru.py`,
`object_attention.py`, `policy.py`):

- **`MLXBackend`** exposes `name`, `precision`, `gpu_available()`,
  `clear_allocator_cache()` (invoked by `PolicyCache` on eviction), and
  `load_policy(path)`.
- **`MLXActorCritic`** prepares host observations and caches the encoded catalog
  on Metal. `evaluate_logits(prepared)` scores actions. Search calls
  `evaluate(prepared)` for action logits and acting-viewer values.

`checkpoint.py` maps canonical safetensors parameter names to MLX modules and
verifies a strict 1-to-1 match on keys and shapes before installing weights:

- **Attention:** canonical packed in-projections (`mha.qkv_weight` /
  `mha.qkv_bias` on board attention and `self_attn.qkv_weight` /
  `self_attn.qkv_bias` on the decision-memory transformer, `[3·d, d]` / `[3·d]`)
  split into `query_proj`, `key_proj`, and `value_proj` on MLX's
  `MultiHeadAttention`.
- **GRU:** `PackedGRU` holds `Wx`, `Wh`, `input_bias`, and `hidden_bias`
  (reset, update, new gate order) and runs a compiled forward-only recurrence
  step.
- **Containers:** PyTorch `nn.Sequential` indices `N` map to `layers.N`.
- **Value parameters:** `value_token` participates in object self-attention
  and can affect policy logits. The value readout and head run only when a
  caller requests critic values.

`prepare_inference()` switches to evaluation mode, casts fixed weights once to
the selected compute dtype, and caches the encoded card catalog on Metal.

## Compute precision

`manabot.backends.mlx.arrays.default_precision(hidden_dim)` returns `"bfloat16"`
at `hidden_dim >= 160` and `"float32"` below it. The evaluation loader uses the
same cutoff and spells its precision `"bf16"`.

- Passing `precision="float32"` or `precision="bfloat16"` to `resolve("mlx", precision=...)`
  fixes the compute dtype; omitting `precision` follows the loaded policy's
  width.
- The evaluation loader raises `ValueError` with `precision bf16 requires MLX
  with Metal support` when asked for MLX `bf16` without Metal. On MLX, `tf32`
  raises `ValueError` with `precision tf32 requires CUDA`.
- Floating weights and activations run in the selected dtype; attention runs
  eagerly (with `attention_qk_norm` and `attention_exclusive` promoted to
  float32), and final logits are promoted to `float32` before returning to the
  host.

Compare MLX logits with PyTorch on Apple Silicon in `float32` and `bfloat16`.
The cases include hashed records, catalog programs, recent events, belief rows,
GRU memory and transformer memory.

```sh
uv run --extra dev --extra evaluation --extra mlx python -m pytest \
  tests/model/test_mlx_backend.py tests/eval/test_etude_agents.py -q
```
