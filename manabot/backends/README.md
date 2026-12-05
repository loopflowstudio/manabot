# Framework backends

```python
import managym
from manabot.backends import resolve

backend = resolve("torch")
policy, space = backend.load_policy(".runs/example/self-play-raw.safetensors")
obs_batch = managym.encode_observation_batch([obs], space.layout)
batch = policy.prepare(obs_batch, inference=True)  # admitted and indexed on the host
logits, values = policy.evaluate(batch)            # NumPy out: logits [B,A], values [B]
```

`obs_batch` is a native `managym.ObservationBatch` (or an `ObservationSelection`
over it). `prepare` validates it and runs every integer lookup on the host,
returning a [`Prepared`](../policy/README.md) batch; `evaluate` runs the forward
and returns masked logits (`-1e8` off legal actions) and each row's value `[B]`.
`inference=True` lays the batch out as simulation and managed inference do (on
CPU it drops unused object and fact columns; on Torch MPS it pads used object
columns to a power of two for attention); the default is the learning layout,
whose outputs differ from it by float summation order.

PyTorch (`manabot/backends/torch/`) runs training, belief models, and local
scalar evaluation. Apple Silicon MLX (`manabot/backends/mlx/`) scores supported
v11 `.safetensors` checkpoints for managed evaluation and Academy search over
the same `Prepared` host contract.

| Backend | Role | Guide |
| --- | --- | --- |
| `torch` | training, belief/deck/hand models, evaluation, local scalar eval, CLI and Academy | [below](#the-torch-backend) |
| `mlx` | forward-only Apple Silicon Metal evaluation and Academy search for supported v11 `.safetensors` checkpoints | [mlx.md](mlx.md) |

## Which backend on Apple Silicon

- The local PyTorch recipe defaults to `cpu`. Pass `device="mps"` for
  float32 self-play on Apple Silicon.
  [Training devices](../../docs/training.md#run-training) ·
  [Training precision](../../docs/training.md#reduced-precision)
- **Managed evaluation:** `manabot.eval.agent_loader` selects `cuda`, `mlx`,
  `mps`, or `cpu` in order. On Apple Silicon with `--extra mlx`, supported v11
  checkpoints run on MLX Metal (`bf16` at `hidden_dim >= 160`). The standalone
  vector runner uses up to two MLX workers by default. Scene checkpoints and
  v11 checkpoints with a nondefault unsupported `ModelConfig` field fall back
  to Torch MPS or CPU on a Mac.
  [Etude evaluation](../../docs/evaluation.md#etude-evaluation) ·
  [MLX Metal evaluation](mlx.md)

## Layout

`manabot/backends/torch/` holds the complete training, belief, and inference
backend:

| File | Holds |
| --- | --- |
| `__init__.py` | lazy attribute access so playing a policy does not import training |
| `arrays.py` | host/device transfers (`from_numpy`, `to_numpy`, `on_device`), `float32`, single-readback helpers |
| `runtime.py` | device setup, execution admission (`admit_execution`), fresh policy construction |
| `policy.py` | `ActorCritic`, `PolicyInference`, `ObjectEncoder`, and policy sub-encoders (`semantic_cards.py`, `facts.py`, `shared_effects.py`, `records.py`, `recent_events.py`, `name_candidates.py`, `continuation.py`, `packed_gru.py`, `object_attention.py`, `decision_memory.py`, `scene_policy.py`) |
| `collection.py` | frozen collection forwards (`CollectionSession`) and the collector's private RNG |
| `rl.py` | policy terms, losses, returns, selection, and `NumericalError` over `torch.Tensor` |
| `learner.py` | `Learner`: Adam optimizer, gradient clipping, guarded step, EMA, precision contexts |
| `rollout.py` | `AdmittedRollout`: admitted `Prepared` learner batches and one-ahead prefetch |
| `state.py` | portable continuation tensors (`learner.safetensors`, `sampling.safetensors`) and `IncidentCapture` |
| `capture.py` | record and read the inputs to a Torch update for compiled-vs-eager checks |
| `checkpoint.py` | canonical name mapping, `.safetensors` / legacy `.pt` loading and saving, `TorchBackend` / `BACKEND` |
| `belief.py`, `belief_fit.py` | open-decklist belief sampling (`SamplerCodec` / `BeliefSampling`) and fitting (`BeliefTrainer`) |
| `deck_hypothesis.py`, `deck_hypothesis_fit.py` | closed-decklist `OpponentDeckHypothesizer` inference/checkpointing and `DeckHypothesisTrainer` co-training |
| `hand_prediction.py`, `hand_prediction_fit.py` | closed-decklist `OpponentHandPredictor` inference/checkpointing and `HandPredictionTrainer` co-training |
| `bot.py`, `decision_memory_probe.py`, `verify_decision_memory.py` | single-observation evaluation (`evaluate_observation`) and decision-memory probes |

`manabot/backends/mlx/` holds seven forward-only Metal inference files
(`__init__.py`, `arrays.py`, `checkpoint.py`, `decision_memory.py`, `gru.py`,
`object_attention.py`, `policy.py`). Backends never import each other
(`tests/test_package_boundaries.py` enforces it).

Model changes land in PyTorch (`manabot/backends/torch/policy.py`); if a new
`ModelConfig` field should evaluate on Metal, implement it in
`manabot/backends/mlx/policy.py` as well. A test in
`tests/eval/test_etude_agents.py` requires every `ModelConfig` field to be
classified as either MLX-supported or Torch-only (falling back to MPS on Mac
auto-selection).

The `v3-parity-rerun` job in `experiments/tla_compile.py` compares compiled and
eager CUDA forwards on the same captured Torch update. `torch/capture.py`
records and reloads the minibatches and their loss settings.
[Recorded comparison](../../experiments/reports/tla_compile.md#same-row-v3-numerical-check-tla_compilev3-parity-rerun40901)

## Who chooses a backend

Training code in `manabot/training/` and `manabot/recipes/` uses PyTorch
directly (`torch.Tensor`, `torch.device`, `Learner`, `AdmittedRollout`, and
`manabot.backends.torch.*`); there is no `backend` parameter on updates, loops,
or recipes.

Outside training, library modules in simulation, evaluation, belief, and
verification stay independent of framework imports (receiving a `BackendPolicy`,
`PolicyLoader`, or `CheckpointReader`). Only composition roots choose a backend:

- `experiments/` and `scripts/`;
- CLI and child-process entry points;
- managed evaluation loading (`manabot/eval/agent_loader.py`);
- Academy's policy provider (`manabot/sim/policy_provider.py`);
- the backends' own tests.

They name a backend once, by import or through `manabot.backends.resolve`:

```python
import manabot.backends

backend = manabot.backends.resolve("torch")
policy, space = backend.load_policy(".runs/example/self-play-raw.safetensors")
```

`resolve(name, *, precision=None)` imports the framework on first use:

- `resolve("torch")` returns `TorchBackend` (accepts omitted precision or
  `"float32"`; training precision is configured on `Learner`).
- `resolve("mlx", precision=...)` returns `MLXBackend` for Metal evaluation
  (exposing only `name`, `precision`, `gpu_available()`,
  `clear_allocator_cache()`, and `load_policy(path)`). Omitting `precision`
  follows each loaded policy's width (`bfloat16` at `hidden_dim >= 160`,
  `float32` below).
- Missing optional extras raise `ImportError` naming the extra; unknown names
  raise `ValueError` listing the available backends.

Managed evaluation uses `eval.agent_loader.load_with_precision`, selecting
CUDA, MLX, MPS, or CPU in that order (skipping MLX for checkpoints it cannot
score). Standalone scalar CPU evaluation (`manabot/eval/local.py`) configures
Torch CPU with one thread directly. Code players, replay, and evaluation child
helpers import no array framework.

`tests/test_package_boundaries.py` refuses an import of `manabot.backends.*` in
simulation, evaluation, belief, and verification library modules outside
explicit composition roots and entry-point scopes.

### Fresh collection and portable export

`fresh_iteration(settings, seed=..., out=...)` runs one Torch collection,
learner update, and EMA step in a new directory. It returns the live policies
and counts and writes raw and EMA `.safetensors` checkpoints via
`policy.checkpoint.save_policy_checkpoint`.

The collector receives a `CollectionSession` (`manabot.backends.torch.collection`)
that owns policy inference, precision, and Torch's private generator seeded at
`seed + 1` (shared by learner actions and current-self opponent actions).
Tracked saves record that RNG in `sampling.safetensors` under `torch:<device>`
so same-domain resumes continue the same stream; cross-device resumes reseed
deterministically from `(run.seed, counts.updates)`.

### Continuing a run

Every tracked self-play run writes four files into `out/state/save-NNNNNNNN/`
through Etude's `run.resume(export=, restore=, extra=)` API:

| File | Content |
| --- | --- |
| `state.json` | Etude clocks, seed, commit, file inventory and `Counts` (updates, transitions, optimizer steps, saved model and learning settings, producing run, admitted-setup digest and snapshot-bank state) |
| `continuation.json` | Framework-free `HostContinuation` (schema 2): global-slot stream roots and committed action prefixes, `learned_game_rows`, opponent RNG, minibatch RNG and Python/NumPy RNGs |
| `learner.safetensors` | Canonical float32 `raw/<canonical>`, optional `ema/<canonical>`, `adam/step`, `adam/exp_avg/<canonical>` and `adam/exp_avg_sq/<canonical>` for stepped parameters, plus the `schema="canonical-v1"` manifest (`precision`, `has_ema`, per-parameter `param_steps`, observation config, admitted setup with input readings and lookup-buffer digests, `counts_sha256`, `continuation_sha256`, `sampling_sha256`, `sampling_domain`) |
| `sampling.safetensors` | Torch sampling RNG arrays keyed by `sampling_domain` (`torch:cpu`, `torch:cuda`, `torch:mps`) |

Any Torch device that supports the saved model and precision can continue a
save. For a launched run, supply the new device in `--config` when continuing
from the parent's saved output (Etude queues the child in the parent's worker
pool, so that pool must provide the requested device):

```sh
uv run etude continue --run RUN --until updates=4 --config '{"device":"mps"}'
```

Within the same `sampling_domain`, resume restores the learner, EMA, Adam,
counts, native games, and sampling streams. In bounded CPU float32 self-play,
the next update reproduces the host and sampling files byte for byte, every
learner tensor, and every work counter. Each attempt measures its own elapsed
training time, which contributes to the learner header's `counts_sha256`. Across
Torch devices (`torch:cuda` ↔ `torch:mps` ↔ `torch:cpu`), resume still verifies
`sampling_sha256`, reseeds sampling deterministically from
`(run.seed, counts.updates)`, and logs `run/sampling_reseeded=1` on the first
resumed update.

Because PyTorch `Adam` skips `state[p]["step"]` when a conditional module
receives `grad is None`, `learner.safetensors` records per-parameter
`param_steps` (`0` means unstepped and omits zero moment tensors) and restores
each parameter's moments and update count.

Published policy milestones (`out/policies/NNNNNNNN-{raw,ema}.safetensors`)
stay separate from `out/state/save-NNNNNNNN/`: milestones carry `world_binding`,
`checkpoint_source`, and forward-compatible catalog rebinding, while training
saves are strict exact-match continuation snapshots that validate every header,
buffer digest, parameter, Adam tensor, host state, and sampling digest before
installing weights.

Retired and pre-portable saves are refused before model/reading diffing or
tensor loading, leaving save bytes and live weights untouched:

- Saves with `sampling_domain == "mlx"` raise `ValueError` explaining that MLX
  training was removed and to start a fresh run warm-started from the run's
  published policy checkpoint.
- Legacy Torch saves (`learner.pt`) point to manabot 0.2.5 or warm-starting
  from the published policy.
- Pre-portable MLX `training.safetensors` saves are refused explicitly.

See [training recovery](../../docs/training.md#recovery). Numerical incident
evidence writes `.pt` files under `numerical-incident/`, and
`manabot/training/loops/minimal.py` remains a standalone Torch tutorial loop.

### Inspection and belief

Frozen-choice inspection accepts a `PolicyLoader`. It permutes native
`managym.Observation` offers and objects, encodes them via
`managym.encode_observation_batch`, and evaluates them through
`policy.prepare(..., inference=True)`.

For a v11 belief checkpoint, encode the viewer's observation into an
`ObservationBatch`, then call
`policy.prepare(batch, belief=view.rows(), inference=True)`. The checkpoint's
schema determines the row order and count buckets.
`policy.evaluate_probabilities(prepared)` returns the legal-action probabilities
and value for that belief.

Belief, deck-hypothesis, and hand-prediction models run on PyTorch while their
wrapper and protocol modules (`manabot/belief/`, `manabot/sim/search/`) remain
Torch-free:

- `manabot.backends.torch.belief` (`SamplerCodec` / `BeliefSampling`) and
  `manabot.backends.torch.belief_fit`
  (`BeliefTrainer`) read and write `belief.safetensors`
  (`manabot.belief.checkpoint`); non-safetensors payloads (including legacy
  `.pt` archives) raise `ValueError` naming `"unknown sampler checkpoint format"`.
- `manabot.backends.torch.deck_hypothesis` (`OpponentDeckHypothesizer`,
  `opponent-deck-hypothesizer/v1`) and `manabot.backends.torch.deck_hypothesis_fit`
  (`DeckHypothesisTrainer`) persist `deck_belief.{safetensors,meta.json,optimizer.safetensors,buffer.npz}`.
- `manabot.backends.torch.hand_prediction` (`OpponentHandPredictor`,
  `opponent-hand-predictor/v1`) and `manabot.backends.torch.hand_prediction_fit`
  (`HandPredictionTrainer`) persist `hand_belief.{safetensors,meta.json,optimizer.safetensors,buffer.npz}`.

Health reporting keeps step and rejection counters on the host behind one
`StepRecorder` protocol (`manabot.training.updates.health.StepRecorder`).
`Learner` supplies sampled gradient and parameter measurements on the first
optimizer step of iteration 1 and every 25th iteration, retaining the pre-step
gradient sample if Adam produces a nonfinite parameter.

## The torch backend

| Module | Names |
| --- | --- |
| `manabot.backends.torch.policy` | `ActorCritic`, `PolicyInference` |
| `manabot.backends.torch.rl` | `legal_mask`, `policy_logs`, `check_policy`, `action_logs`, `reference_logs`, `transition_gae`, `standardized_advantages`, `outcome_probabilities`, `expected_outcome`, `categorical_lambda_returns`, `clipped_surrogate`, `reverse_kl`, `forward_kl`, `squared_value_loss`, `categorical_value_loss`, `entropy`, `clip_fraction`, `selected_magnitudes`, `selected_rows`, `selection_mask`, `selected_mean`, `weighted_sum`, `constant`, `require`, `require_finite`, `float64_operand`, `NumericalError` |
| `manabot.backends.torch.learner` | `Learner`, `gradient_step`, `update_ema`, `check_objective` |
| `manabot.backends.torch.precision` | `forward_precision`, `validate_precision`, `apply_matmul_precision` |
| `manabot.backends.torch.rollout` | `AdmittedRollout` |
| `manabot.backends.torch.arrays` | `from_numpy`, `to_numpy`, `all_flags`, `read_scalars`, `float32`, `device_of`, `on_device` |
| `manabot.backends.torch.checkpoint` | `load_checkpoint`, `save_checkpoint`, `assemble`, `BACKEND` |
| `manabot.backends.torch.deck_hypothesis` | `OpponentDeckHypothesizer`, `load_deck_hypothesizer`, `save_deck_hypothesizer` |
| `manabot.backends.torch.deck_hypothesis_fit` | `DeckHypothesisTrainer`, `create_deck_hypothesis_trainer`, `step_from_games`, `train_steps` |
| `manabot.backends.torch.hand_prediction` | `OpponentHandPredictor`, `load_hand_predictor`, `save_hand_predictor` |
| `manabot.backends.torch.hand_prediction_fit` | `HandPredictionTrainer`, `create_hand_prediction_trainer`, `step_from_games`, `train_steps` |

`ActorCritic` is the Torch `BackendPolicy`: `load_checkpoint` returns it, and
`prepare` and `evaluate` are its methods. `evaluate` takes the NumPy batch,
moves it to the model's device and runs without gradients. Training calls the
module itself, which reads a `Prepared` batch whose arrays are already tensors
on the model's device:

```python
from manabot.backends.torch.arrays import on_device
from manabot.backends.torch.checkpoint import load_checkpoint
from manabot.backends.torch.learner import Learner

agent, obs_space = load_checkpoint(".runs/example/self-play-raw.safetensors")
learner = Learner(agent, "cuda", minibatch_rows=64)

batch = on_device(agent.prepare(obs), "cuda")  # one pinned copy per dtype
logits, value = agent(batch)                   # tensors: logits [B,A], value [B]
```

`agent(batch)` and `forward_distribution(batch)` do no raw-observation
validation or index discovery; `prepare` did both. They raise `TypeError` for
anything but a `Prepared` batch of tensors (an observation dictionary, or the
NumPy batch before `on_device`) and `ValueError` for a batch prepared by a
policy with another model or observation configuration. A batch belongs to a
configuration, not to one instance: a restored, target, or averaged copy of the
model reads it.

`prepare` trims a batch's variable axes to bucket sizes when the policy was
built with `bucketed_shapes=True`, and packs live tokens with
`live_tokens=True`. Both are execution options passed to `ActorCritic(...)` or
`load_checkpoint(...)`, not checkpoint fields. Every lookup a batch needs is
measured on the host, so the device forward reads nothing back.

`prepare(obs, inference=True)` prepares inference rows with the complete
catalog program schedule and selects the device's inference layout
([inference column compaction](../../docs/observation-and-model.md#inference-column-compaction)):

- **CPU:** drops unused object columns (`attention="used_columns"`) and, unless
  `bucketed_shapes=True`, unused fact columns (`facts="used_columns"`).
- **MPS:** pads used object columns with empty columns to a power of two
  (`attention="bucketed_columns"`), bounding distinct Metal attention shapes.
- **CUDA:** keeps padded object and fact columns.

When `attention_on` is false, object column compaction is skipped; when
`live_tokens=True` and `attention_on` is true, packed live-token attention takes
precedence over column compaction. Simulation, search, and rollout bootstrapping
prepare with `inference=True`. Column compaction changes floating-point
summation order, so learner rows use the default `inference=False`: they retain
padded object columns (unless `live_tokens=True`) and select only referenced
catalog programs. Bucketed CUDA learners use the full schedule to keep the
catalog encoder's shape fixed across batches. The argument chooses preparation
purpose independently of autograd mode; `no_grad` does not change a default
learner batch into an inference batch. Torch rollout `rows` and `minibatches`
always prepare learner rows; `next_observation` always prepares inference rows
for bootstrapping.

Torch MPS uses `facts="bucketed_live_rows"` for inference and learning. It
packs live facts into one `[1,R]` route and adds unlinked rows so `R` is a power
of two of at least 64. Captured 64-board calls had at most 1.3% of their fact
rows live. CPU and CUDA use `[B,F]` fact routes.

Every packed GRU in the Torch backend (catalog programs, fact programs, record
reducers, and GRU decision memory) goes through `packed_gru`
(`torch/packed_gru.py`); `tests/model/test_packed_gru.py` enforces that no other
module under `manabot/backends/torch/` constructs `PackedSequence`:

```python
from manabot.backends.torch.packed_gru import packed_gru

outputs, final = packed_gru(self.gru, data, sizes, initial)
```

On CPU, MPS, and CUDA, `packed_gru` disables autocast, casts `data` and any
`initial` state to `gru.weight_ih_l0.dtype`, and returns packed step outputs
`[N,H]` and sorted final states `[sizes[0],H]` in that parameter dtype without
detaching gradients. Under `bf16` autocast, recurrences stay float32 alongside
their float32 weights instead of letting CUDA's fused GRU return `float16` or
`bfloat16` into float32 join tables. CPU and CUDA call `nn.GRU`; MPS projects
all packed rows once and runs a hand-written backward that carries only the
state gradient through the reverse step loop, avoiding MPS `nn.GRU`'s roughly
twenty dispatched ops per step over a `PackedSequence`.

`Learner` and `forward_precision` accept `"float32"`, `"tf32"`, and `"bf16"`,
refusing unknown precision names and `"bf16"` on CPU with `ValueError` rather
than silently falling back to float32.

Read card-program rows through `SemanticCardEncoder.lookup`
(`manabot/backends/torch/semantic_cards.py`), never `table[rows]`. Card and fact
IDs repeat heavily in a batch; under CUDA autograd `lookup` uses embedding
backward, which groups repeated rows, where advanced indexing accumulates each
row separately and made PPO updates 2.17× slower on an L4
(`experiments/reports/ppo_cuda.md`). CPU results are identical either way.

The reusable pieces in `rl.py`, `learner.py`, and `arrays.py` depend only on
PyTorch, the shared host returns, and the profiler at runtime; they load neither
the policy network nor the training configuration.

## Policy checkpoints

```python
from manabot.backends.torch.checkpoint import load_checkpoint, save_checkpoint
from manabot.env.match import Match

save_checkpoint(
    agent, agent.observation_space, "policy.safetensors",
    player_configs=Match().to_rust(),
)
agent, obs_space = load_checkpoint("policy.safetensors")
```

A policy is saved as one `.safetensors` file, loaded by Torch and by MLX Metal
evaluation for supported v11 architectures. Training writes its policy files
with the `.safetensors` suffix (`self-play-raw.safetensors`,
`monitor-3.safetensors`). The file is a
[safetensors](https://huggingface.co/docs/safetensors) archive holding:

- the float32 parameters under canonical names. These are the PyTorch
  state-dict names with two framework idioms renamed: a GRU holds
  `input_weight`, `hidden_weight`, `input_bias`, and `hidden_bias` (gates
  reset, update, new), and attention's packed in-projection is `qkv_weight` /
  `qkv_bias` (query, key, value);
- every other state entry (catalog programs, record vocabulary, naming joins)
  under `buffer/<name>`, in its own dtype;
- metadata, as JSON strings: the model and observation configuration
  (`hypers`), the `world_binding`, the `architecture` receipt, the `source`
  record of the revision that wrote it, `global_step`, the `bc` record with the
  critic's `value_semantic`, and for a belief policy `belief_schema_identity`
  and `belief_content_manifest_identity`. `parameter_names` preserves the
  writer's parameter order for optimizer warm starts.

The container carries every configuration the Torch policy runs: belief inputs,
policy history, FiLM, either critic, hashed or catalog record ids, and policy
input v11. Saving never casts or truncates a tensor; a parameter that is not
float32 fails the save, naming it.

`save_checkpoint` binds the policy to the setups in `player_configs`, or to the
world itself when that is `None`, so the policy may play any deck the world
admits. It writes the container whatever the path's suffix; name policy files
`.safetensors`.

`load_checkpoint` reads a container or a `.pt` file written by an earlier
revision, telling them apart by their first bytes, never by name. Both give the
same policy: world binding, architecture receipt, `value_semantic`, and belief
binding are validated the same way and fail with the same errors, and a refusal
names the revision that wrote the file. Both honor the `bucketed_shapes` and
`live_tokens` options. A file that is neither (a truncated download, an older
non-ZIP PyTorch serialization) raises `NotAContainer`.

Code that needs a checkpoint's configuration but not its weights reads the
header without importing a framework:

```python
from manabot.policy.checkpoint import read_metadata

metadata = read_metadata("policy.safetensors")
metadata["world_binding"], metadata["hypers"]["agent_hypers"]
```

Tracked training continuation uses the four-file safetensors/JSON layout
([continuing a run](#continuing-a-run)); numerical incidents write `.pt`
evidence. Legacy `.pt` policies load on Torch (or convert via
`manabot.backends.convert`), while legacy `.pt` training saves and belief
samplers are refused.

### Convert an older `.pt` checkpoint

`load_checkpoint` reads old `.pt` policies directly on Torch. MLX Metal
evaluation reads only the `.safetensors` container:

```sh
uv run python -m manabot.backends.convert .runs/example/checkpoint.pt
```

```text
read   .runs/example/checkpoint.pt  (180 tensors)
wrote  .runs/example/checkpoint.safetensors
```

The converter reads the `.pt` file with PyTorch and writes the container beside
it, with the original file's name under `converted_from`. Every Torch tensor
becomes one parameter or buffer, or conversion fails naming the key. It
converts any configuration and refuses a `.safetensors` input.
