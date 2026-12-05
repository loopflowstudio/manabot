# Manabot agent guide

### Python structure and documentation

- Design around the domain's data structures and public APIs. Keep the core
  types and entry points easy to find; separate orchestration, learning rules,
  and persistence when they have different responsibilities.
- Give substantial modules a short opening explanation of their purpose,
  principal types and entry points, and non-obvious ownership or data flow.
  Use section comments to group related code when that helps navigation.
- Explain intent, invariants, units, tensor shapes, and algorithmic choices
  beside the code that depends on them. Training code should explain what an
  estimator measures, where gradients flow, and which samples a loss uses.
  Cite a method when claiming to implement it; document meaningful departures.
- Keep docstrings concise: state non-obvious contracts, side effects and
  failure behavior; omit `Args:`/`Returns:` boilerplate and obvious narration.
  Update comments with behavior.
- Put imports at the top; use explicit imports. Do not prefix a function or
  module with an underscore merely because it is internal; keep peer packages
  aligned in layout. Keep one implementation and one owner for each fact; use
  git for old versions rather than `_new`, `_old`, or `_backup` variants.
- Import names from their defining modules (`manabot.env.observation`, not
  `manabot.env`); package `__init__` files re-export nothing, so evaluation
  game and replay children stay Torch-free
  (`tests/test_package_boundaries.py` enforces the child modules). Launch
  evaluation children with `manabot.sim.child.ChildProcess`, not
  `multiprocessing` spawn, which re-imports the parent's `__main__`.
- `manabot/training/` and `manabot/recipes/` import `manabot.backends.torch`
  directly. Outside training, library modules in simulation, evaluation,
  belief, and verification receive a `BackendPolicy`, `PolicyLoader`, or
  `CheckpointReader` and never import `manabot.backends.*`. Only composition
  roots choose a backend: `experiments/`, `scripts/`, the CLI and child-process
  entry points, `manabot/eval/agent_loader.py`, `manabot/sim/policy_provider.py`,
  and the backends' tests, by import or `manabot.backends.resolve(...)`.
  `tests/test_package_boundaries.py` enforces roots and named entry-point scopes
  in mixed CLI/library modules ([who chooses a backend](backends/README.md#who-chooses-a-backend)).
- Standalone local checkpoint admission and scalar games can run with
  `manabot.training` unavailable. Load the backend learner on first training
  use so opening a policy in these children needs only inference.
- Generic backend learning helpers (`rl`, `learner`, `arrays`) keep role-specific
  types under `TYPE_CHECKING`; importing their annotations at runtime must not
  pull in checkpoint, player, observation or training-configuration modules.
- `manabot.policy.prepare.Prepared` is the only policy input in every backend.
  Integer lookups, masks and admission run once on the host in `prepare`; do
  not add a forward that reads an observation dictionary or a second
  preparation for one framework.

A v11 policy reads native `ObservationBatch` rows or an `ObservationSelection`
over them. The private Torch Scene family reads native `SceneRows` and prepares
them through the shared `Prepared` handle. V11 `ObservationBatch` offsets certify live rows
and native joins; keep model layout and vocabulary admission on that path,
read packed fields from `layout.csr_fields` and fact units from
`layout.csr_fact_divisors`, and use full int32 words for lookups with saved
logical columns for readings. Tests read padded fields through
`ObservationSelection.project` (`tests/fixtures/observation_rows.py`); Rust
tests read one observation's rows through
`managym::agent::observation_rows::InputRows`.

Execution row limits bound prefix materialization before preparation, independently
of stream counts and logical optimizer minibatches. Accumulate actor and critic
terms with their own logical denominators and clip/step once. Collection keeps
one sampling call per original row group. A prefetch generator must release its
previous Prepared input and completed Future before submitting another chunk;
the completed Future also owns the host result.

Jagged CUDA attention's static sequence bound must not exceed the physical
packed token total, even when a short execution chunk retains more padded
slots. Bound it from host shape metadata; do not read a CUDA scalar for it.
Compiled forwards branch on `Prepared.bucketed`. The NumPy `bucket_needs`
array is host telemetry for collection, and Dynamo cannot guard it under
`torch.inference_mode()`.
### Functions and objects (Python)

Use a class where it offers something genuinely valuable, and avoid one where
it does not. An object is a thing; a function is what happens. A class earns
its place as a value, a resource or an interchangeable part, where the type
guarantees something every user relies on. Functions do the work: anything
with steps, a loop or an order of operations. A class whose methods sequence the
work (an executor, trainer, manager, runner or collector) is the shape to
avoid; write the loop as a function whose body shows each step
(`manabot/training/loops/self_play.py`:
`row = step(settings, learner, ema, collector, counts, rng, out=run.out)`).
That step updates the learner, EMA and counters in place. Etude restores the
registered counts before calling the self-play restore callback. Register the
live exporter with `run.save(export=...)` once the collector has opened.
Etude 0.5.1 declares implicit `track()` clocks on first use. Log the restored
coordinates before reading `run.until` or publishing the initial policy.
Recipes declaring their clocks in `track(clocks=...)` already have them.

Where classes are valuable here, with the examples to copy:

- **Configurations and records** (`ObservationConfig`, `ModelConfig`,
  `MatchConfig`, `Learning`, `GameErrorPolicy`, `llm/schema.py`). A config
  enforces real domain and structural invariants when built (never arbitrary
  upper caps or tested-grid `Literal` sets on resource counts), compares and
  hashes by content, serializes with stable keys, and is copied rather than
  edited (`model_copy(update=...)`, `dataclasses.replace`). It may own
  validators and pure derivations, never I/O, runtime construction, or
  execution.
- **`torch.nn.Module` subclasses** (`ActorCritic` and its parts). Keep
  construction and `forward` there; training logic is functions over the
  module.
- **A resource with a lifetime** (`VLLMServer`,
  `PolicyInference`, `ChildProcess`, native `managym` environments, Etude's
  `Run`): something opened, used and closed. Make it a context manager, or a
  `@contextmanager` function when there is no state to hold. Do not wrap
  another library's handle in our own class to add methods.
- **A guarded invariant** (`BudgetLedger`: spend never exceeds the cap across
  restarts; `AdmittedRollout`: rows admitted once; `Profiler`: nested
  timers). The methods exist so no caller can break the invariant; name it
  in the docstring and keep orchestration out.
- **Interchangeable parts behind one small interface** (the LLM runtimes,
  the loop's `Tracker` protocol). Declare the interface as a `Protocol`;
  pick an implementation with a table or an argument, not an `isinstance`
  chain.
- **Exceptions** callers catch by type or that carry a typed payload.

These are examples, not a closed list. For a class of another kind, ask what
it gives a caller that a dataclass and a few functions would not; if the
answer is real, write the class.

Everything else is functions:

- Pass what a function needs and return what it produces: the next state,
  not a mutated argument. A function that must change its argument in place
  says so in its docstring; Torch modules and optimizers are the usual case.
- No hidden state: no module globals that change, no environment reads below
  the entry point, no callbacks that reach back into a caller's object.
- No operator overloading to make data act like something else, and no
  `try/except/finish` repeated in callers where a `with` would scope it.

Apply this to new and changed code. Convert an existing class when the
change already touches it; do not rewrite a module only for style. Rust in
`managym/` follows its own README.

### Python typing

- Write fully typed Python: annotate parameters and return values on all
  functions and methods, including private helpers and tests; use `-> None`
  where appropriate. Type model fields and collections with their element
  types. Local variables can rely on clear inference.
- Represent structured domain data with named types: dataclasses, existing
  Pydantic models, `TypedDict`, or small protocols as appropriate. Avoid
  passing unstructured dictionaries or positional tuples across API boundaries.
- Prefer precise unions, literals, and callable signatures to `Any`. At
  untyped library, JSON, or native-extension boundaries, validate or narrow
  values once and expose a typed interface. Keep necessary `Any`, casts, and
  type-checker suppressions local, with a reason when it is not evident.
- Use Python 3.12 forms (`list[T]`, `T | None`). A nullable annotation means
  `None` is a real possible value; a default determines whether an argument
  can be omitted. Return `None` for expected absence only when the API defines
  it; do not disguise failures as empty results.
- Apply these conventions to new and changed code incrementally. Do not claim
  repository-wide type safety without a passing configured type check, or
  weaken types merely to silence one.
- A checkpoint records the revision and Etude run that wrote it
  (`checkpoint_source`), its column names, definition keys and naming names.
  `manabot.model.interface.model_interface` checks the recorded input contract.
  The shared policy reader then binds the learned arrays by key. Academy uses
  that reader when listing checkpoints. When the checkpoint records exact decks,
  compare its non-schema binding fields exactly and admit its saved column prefixes.
  Otherwise the card and naming digests record what the writer used. Append
  input columns to named buffers. Shared host preparation projects each buffer
  to the saved prefix. Preserve column order and meaning. Renaming a Rust type,
  field or record name the token serializer hashes needs an entry in
  `managym/src/cards/token_renames.rs`; a name is never reused with a new
  meaning. Classify each runtime token or hashed record name removed there.
  Keep the pre-0.3.0 synthetic record and decision-memory token retirements
  independent of current registrations. Never learn a `CardDefId`.
  Bind tables indexed by card or name by definition key or name. A change that
  alters what a stored pilot computes fails `tests/model/test_pinned_pilot.py`
  until it adds the rename or column or declares the break with
  `scripts/pinned_pilot.py record --reason`. Do not bump the input version for
  a layout change.
- The engine has no world label. New checkpoints, recordings, decision captures
  (v6 onward) and evaluation records write none; a reader ignores one in an older file
  (`manabot.model.world.current_binding_form`, optional `world` fields omitted
  when absent) and never rewrites stored data. Matchup ids keep `w17` as the plain string
  `manabot.sim.matchup.SUITE_PREFIX`, and frozen experiment files write the
  literal, so retained tournaments find their records. Add no new label.

- The model reads each numeric input column by a reading. A fresh model
  derives it from the column's native kind (`ValueLayout` in
  `agent/observation_layout.rs`): unscaled counts get the log squash, a
  category of declared `size` n reads `one_hot:n` and a selector `one_hot:15`
  (the last flag is always "above the size", never a real value), a count or
  number stored in tenths reads `steps:8`. Scaled player mana pools keep one
  scalar (`as_is`), and unscaled mana reads `log`. Every `rank` is rank / 128
  independent of fact and effect capacity. Gather references and look up ids
  before projection. When compacting policy facts, keep the facts each frame
  reads in that frame unless an explicit gather supplies them from elsewhere.
  No category or index reaches a projection as a magnitude. A new
  column declares its kind (`scale` when the encoder divides it, `size` for a
  category); add no Python column table and no per-backend scaling. The one
  table is `PLACED_READINGS` (`manabot/policy/readings.py`): validity flags,
  embedded words, fact durations and join extents read by their place in a
  structured row. A sized reading is recorded as `name:size`, so a stored
  model keeps its width when a category grows. A checkpoint records its readings
  (`input_readings`) and never consults the rule; one without the record gets
  `legacy_readings`, which is never extended. The native kinds of buffers with
  their own preparation (decision memory, history events) are not used. A
  run's saved state records its model settings and readings. Resume checks both before
  restoring weights.

### Targeted checks

- After a world or observation-shape change, validate current-world arena
  admission and monitoring with `uv run --extra dev --extra artifacts --extra reports pytest tests/semantic/test_elemental_world.py tests/eval/test_evaluation_models.py tests/eval/test_mirror_admission.py tests/eval/test_vector_eval.py tests/model/test_choice_separability.py -q`.
- Artifact storage and Etude integration tests require the `artifacts` extra.
  Validate dependency changes in an isolated environment so locally installed
  extras cannot hide missing CI dependencies:
  `uv run --isolated --extra dev --extra artifacts pytest tests/training/test_artifact_storage.py tests/training/test_etude_sdk.py tests/training/test_etude_source.py tests/training/test_recipe_etude.py -q`.
