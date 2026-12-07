# MLX Metal evaluation (Apple Silicon)

`manabot.backends.mlx` is a forward-only [MLX](https://ml-explore.github.io/mlx/)
inference backend for fast Apple Silicon Metal evaluation. It loads portable
v11 and Scene `.safetensors` policy checkpoints
([policy checkpoints](README.md#policy-checkpoints)) and scores host-prepared
[`Prepared`](../policy/README.md) (`PreparedScene` for Scene) batches. Vector
and managed Etude workers load policies through `manabot.eval.agent_loader` and
keep them resident in `manabot.eval.agents.PolicyCache`. Academy sessions use
the same inference backend to read policy logits and critic values (and v11
search).

Training, belief and hand-prediction models run on PyTorch ([backends](README.md)). Model changes
land in PyTorch (`manabot/backends/torch/policy.py`, `manabot/backends/torch/scene_policy.py`);
changes that should evaluate on Metal also land in the MLX forward
(`manabot/backends/mlx/policy.py`, `manabot/backends/mlx/scene_policy.py`).

## Quickstart

Install the optional `mlx` extra on Apple Silicon:

```sh
uv sync --extra mlx
```

On Apple Silicon, managed and standalone vector evaluations select MLX for
supported v11 and Scene checkpoints and use `bf16` by default at width ≥ 160
(v11 `hidden_dim >= 160` or Scene `width >= 160`).
Standalone vector evaluation defaults to two workers when there are enough
games to fill both vectors. Fetch the held-out trophy corpus and play two
deals with a saved Scene checkpoint on MLX `bf16` (or pass `--random-width 160`
in place of `--checkpoint` for a seeded v11 `w160l8` smoke):

```sh
uv run --extra artifacts python -m manabot.data fetch experiments/data/mtg409/pools-v2/corpus.json
uv run --extra mlx python -m experiments.eval_throughput \
  --checkpoint .runs/example/scene-w160l8.safetensors \
  --device mlx --precision bf16 \
  --deals 2 --slots 4 --replay-workers 1 --workers 1 \
  --output-dir .runs/mlx-eval-check
```

`experiments.eval_throughput` writes `.runs/mlx-eval-check/summary.json` with
`"device": "mlx"`, `"precision": "bf16"`, `"layout": null` for Scene,
replay-verified game counts, and throughput (`games_per_hour`,
`play_games_per_hour`, `process_peak_rss_bytes`).
Pass `--profile-inference` to write per-phase forward timings (`prepare`,
`model`, `sync`, `readback`) to `performance.json`. The evaluation guide
describes Etude's worker pool and CLI options.
[Etude evaluation](../../docs/evaluation.md#etude-evaluation)

The fixed-weight evaluators prepare observations on the host with NumPy and
Rust and run the cached MLX policy on Metal:

```python
from pathlib import Path

from manabot.backends.inference import load_evaluator, load_scene_evaluator

# v11 checkpoint
score = load_evaluator(Path(".runs/example/self-play-raw.safetensors"), "bf16", device="mlx")
batch = score.prepare(obs_batch)
logits = score(batch)                        # float32 [B, A], illegal entries -inf
logits, values = score.forward(batch)        # plus critic values float32 [B]

# Scene checkpoint
scene = load_scene_evaluator(Path(".runs/example/scene-w160l8.safetensors"), "bf16", device="mlx")
scene_batch = scene.prepare(scene_rows)
logits = scene(scene_batch)                  # float32 [B, A], illegal entries -inf
logits, values = scene.forward(scene_batch)  # plus signed-outcome values float32 [B]
```

Calling the evaluator directly (`score(batch)` / `scene(scene_batch)`) skips
critic computation and returns float32 logits `[B, A]` with illegal entries set
to `-inf`. `forward(batch)` returns acting-viewer critic values alongside the
logits (used by v11 search and Academy value readouts).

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

The MLX forward loads portable `.safetensors` v11 `ActorCritic` checkpoints and
`.safetensors` `ScenePolicy` checkpoints.
Older PyTorch v11 `.pt` checkpoints must be converted before use with MLX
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

MLX supports these `SceneConfig` checkpoints across standalone vector
evaluation, managed Etude waves, mixed Scene-vs-v11 paired deals,
`head_to_head`, `eval_throughput`, and Academy sessions:

- all three program encoders (`transformer` with `program_encoder="rope_qk_norm"`,
  `gru`, and `separate-gru`);
- both node layouts (`card_frames=False` and `card_frames=True`) and
  learned-word vocabulary rebinding;
- signed-outcome scalar critic (skipped when only logits are requested).

Scene checkpoints do not support search (`supports_search=False`), legacy `.pt`
or pre-`card_content`/pre-`rope_qk_norm` Scene checkpoints are refused with
`UnsupportedPolicy` on both Torch and MLX, and `manabot.tactics` remains v11
Torch CPU.

`manabot.backends.inference.MLX_MODEL_FIELDS` declares the set of v11
`ModelConfig` fields the MLX forward implements. A test in
`tests/eval/test_etude_agents.py` checks that each `ModelConfig` field has a
support decision.

- `select_device(checkpoints=(path,))` checks whether MLX can score every
  checkpoint from its header. Non-safetensors checkpoints and v11 checkpoints
  with a nondefault unsupported `ModelConfig` field fall back to Torch MPS or
  CPU on a Mac.
- An explicit `--device mlx` request refuses an unsupported checkpoint with
  `ValueError` naming the portable-checkpoint requirement or the unsupported
  `ModelConfig` field.

## Surface and layout mapping

`manabot/backends/mlx/` consists of eight forward-only modules (`__init__.py`,
`arrays.py`, `checkpoint.py`, `decision_memory.py`, `gru.py`,
`object_attention.py`, `policy.py`, `scene_policy.py`):

- **`MLXBackend`** exposes `name`, `precision`, `gpu_available()`,
  `clear_allocator_cache()` (invoked by `PolicyCache` on eviction), and
  `load_policy(path)` (dispatching on `scene_family` for Scene vs v11).
- **`MLXActorCritic`** caches the encoded v11 catalog on Metal and scores
  prepared batches through the shared fixed-weight evaluator.
- **`MLXScenePolicy`** caches encoded Scene card rules on Metal in a persistent
  table (encoding cache misses together in length-grouped batches and reading
  hits in one lookup) and scores host-prepared `PreparedScene` batches through
  a compiled board trunk with one host sync per warm forward. Up to four
  games, node and edge capacities round up to powers of two to reuse traces.
  Larger vectors use smaller padding increments to limit board attention
  and edge work.

`checkpoint.py` maps checkpoint parameter names to MLX modules and
verifies a strict 1-to-1 match on keys and shapes before installing weights:

- **v11 attention:** canonical packed in-projections (`mha.qkv_weight` /
  `mha.qkv_bias` on board attention and `self_attn.qkv_weight` /
  `self_attn.qkv_bias` on the decision-memory transformer, `[3·d, d]` / `[3·d]`)
  split into `query_proj`, `key_proj`, and `value_proj` on MLX's
  `MultiHeadAttention`.
- **GRU:** `PackedGRU` holds `Wx`, `Wh`, `input_bias`, and `hidden_bias`
  (reset, update, new gate order) and runs a compiled forward-only recurrence
  step. Scene checkpoints map PyTorch GRU leaves (`weight_ih_l0`,
  `weight_hh_l0`, `bias_ih_l0`, `bias_hh_l0`) to the same attributes.
- **Containers:** PyTorch `nn.Sequential` indices `N` map to `layers.N`
  (including Scene `projection`, `mlp`, `score`, and `value` modules).
- **Scene vocabulary rebinding:** `scene_mlx_parameters` rebinds `words.weight`
  to the active Scene vocabulary via `rebind_embeddings` before shape and key
  verification.
- **Value parameters:** v11 `value_token` participates in object self-attention
  and can affect policy logits. Both v11 and Scene skip their value readout and
  head when a caller requests logits only.

Loading a policy switches it to evaluation mode, casts its weights to the
selected compute dtype, and initializes its Metal card cache (pre-encoded
catalog for v11; persistent on-demand table for Scene).

## Scene profiling on M4 Max

A one-worker, four-slot smoke with MLX 0.32.4 and Torch 2.15.0 replay-verified
all four legs of the first held-out TLA trophy deal per arm. Both Scene
precisions and the v11 comparison used trained `w160l8` checkpoints.
`performance.json` reports cumulative phase seconds. Divide by the number
of policy forwards to compare batch latency across runs.

| Checkpoint and runtime | Games/hour | Model + sync (ms/forward) |
| --- | ---: | ---: |
| Scene MLX bf16, compiled trunk | 5,530–8,190 | 9.8–16.9 |
| Scene MLX float32, compiled trunk | 5,095 | 13.7 |
| Scene Torch CPU float32 | 4,221 | 13.6 |
| Scene Torch MPS float32 | 2,706 | 28.3 |
| v11 MLX bf16 | 3,194 | 7.4 |

Rates on this small panel varied with host activity and game length. The MLX
bf16 Scene arm made 69 policy forwards, Torch Scene made 109, and MLX v11
made 257. Compare the figures as smoke measurements of full games and use
fixed decision batches for kernel comparisons.

Power-of-two padding cut the number of new trunk shapes from 14 to 9 in the
bf16 smoke and shortened the sum of first forwards for those shapes from
0.47–0.54 s to 0.14–0.24 s. The trunk also delivered more games per hour
than compiling each block with the same power-of-two padding in the paired
bf16 and float32 smokes. A fixed 64-row native fixture took 17.2 ms per
warm forward with tighter padding and 23.7 ms with power-of-two padding.
An Academy Watch smoke traced one trunk for its first five policy decisions.
The first choice took 199 ms, including host preparation and cold card
encoding. A separate cold forward that encoded the longest installed card
program (1,339 tokens) peaked at 450 MiB process RSS and 61 MiB Metal memory
on the 128 GiB host.

## Compute precision

`manabot.backends.mlx.arrays.default_precision(hidden_dim)` returns `"bfloat16"`
at width ≥ 160 (`hidden_dim >= 160` for v11, `width >= 160` for Scene) and
`"float32"` below it. The evaluation loader uses the same cutoff and spells its
precision `"bf16"`.

- Passing `precision="float32"` or `precision="bfloat16"` to `resolve("mlx", precision=...)`
  fixes the compute dtype; omitting `precision` follows the loaded policy's
  width.
- The evaluation loader raises `ValueError` with `precision bf16 requires MLX
  with Metal support` when asked for MLX `bf16` without Metal. On MLX, `tf32`
  raises `ValueError` with `precision tf32 requires CUDA`.
- Floating weights and activations run in the selected dtype. For v11, attention
  runs eagerly (with `attention_qk_norm` and `attention_exclusive` promoted to
  float32). Scene uses `float32` for rotary frequencies, pooling program tokens,
  accumulating edge messages, count-weighted node pooling, and the critic
  `value` MLP. Board attention runs batched `mx.fast.scaled_dot_product_attention`
  with additive `log_count` / `-inf` masks inside the bucketed compiled scorer.
  Final logits and values are promoted to `float32` before returning to the host.

Compare MLX logits and values with PyTorch on Apple Silicon in `float32` and
`bfloat16`. The suite covers v11 (hashed records, catalog programs, recent
events, belief rows, GRU and transformer decision memory) and Scene (all three
program encoders, both `card_frames` layouts, vocabulary rebinding, and
bucketed compilation).

```sh
uv run --extra dev --extra evaluation --extra mlx python -m pytest \
  tests/model/test_mlx_backend.py tests/model/test_scene_vector.py \
  tests/eval/test_etude_agents.py -q
```
