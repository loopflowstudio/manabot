# MTG-629: Explicit saved model/training configs and default depth stabilizers

## Direction

From Jack Heart (2026-12-01):

> * Saved checkpoint JSON and experiment run configs must be explicit — stop hiding active model/training fields with `exclude_if`. Export a full resolved config (every field including defaults) as part of running an experiment/self-play training run so any run's exact settings can be inspected and replicated directly.
> * Turn proven wins on by default quickly and as deeply as possible; if someone wants an exact old training recipe, they run the old commit.

## Status

The concept review (79cd86daf) and user docs (66afe6240) preceded implementation.
Pass 1 is committed. Pass 2 adds the run record that the docs describe.

## User-visible outcome

1. **Explicit saved model and training records.** `model_dump()` of
   `ModelConfig`, `ObservationConfig`, `DampedPolicyLearning`, `Learning`,
   `Kickstart` and `SelfPlay` (except retired `world`) writes every active field;
   new checkpoints' `hypers.agent_hypers` / `hypers.observation_hypers` list every
   field. `checkpoint_payload()` becomes `model_dump()`.
2. **Depth stabilizers on by default** at the deepest config layer:
   `ModelConfig.attention_qk_norm=True` (resolves to `False` when `attention_on=False`
   and the field is omitted; explicit `attention_on=False, attention_qk_norm=True`
   still raises) and `DampedPolicyLearning.logit_z_loss=1e-4`. Evidence:
   `l4_depth_stabilizers@u200` (+9.4 ± 8.8 pp on w384l8 vs native-v4, +5.5 pp on
   w512l12, 56.3% pooled H2H, z-loss ~5 vs 44–109, 0 rejected steps). Every recipe
   on these types inherits both.
3. **Reproducible run record.** Every `self_play` / `fresh_iteration` run writes
   `out/config.json` (the initial admitted configuration) plus, for a sampled
   roster, a content-addressed `out/inputs/decks-<digest>.json` companion, and per
   admitted attempt `out/attempts/<start_update>.json`. A reader can fetch the
   config, retrieve and verify every input it names, and start the same setup.
4. **Old evidence keeps working.** Existing checkpoints load bit-exact and keep
   their `architecture.identity`; old in-flight runs either resume with
   identical semantics or refuse loudly; old recipe declarations still reach
   Etude's resume checks.
5. **Policy documented** in `AGENTS.md`, `docs/experiments.md`,
   `docs/learning.md`, `docs/observation-and-model.md`, `docs/training.md`,
   `manabot/README.md`.

## Decisions

### Saved identities have their own encoding (review finding 4)

- `architecture_identity` (`manabot/model/architecture.py:40-85`) freezes the v2
  projection: strip `_HISTORICAL_AGENT_OMISSIONS` (`decision_memory="none"`,
  `decision_memory_summaries=1`, `decision_memory_gate_scale=1.0`,
  `recent_events=False`, `policy_film=False`, `focus_film=False`,
  `stream_norm=False`, `attention_feedforward_dim=None`, `attention_qk_norm=False`,
  `attention_qk_norm_scale=1.3`, `attention_exclusive=False`) and
  `_HISTORICAL_OBSERVATION_OMISSIONS` (`max_stack_objects=32`,
  `action_overflow="error"`, `mana_payment="manual"`, `mana_floats="off"`,
  `decision_memory_include_own=False`, `max_decision_records=0`,
  `max_decision_reference_details=0`, `max_decision_references=0`,
  `max_decision_members=0`, `policy_history_version=0`) when they equal those
  values, keeping the existing `semantic_pack`/record-vocabulary/definition-names/
  feedforward/capacity treatment. Review reproduced the pinned receipt
  (`0f0f0e73…606f`) and showed that adding just `attention_qk_norm: false` and
  `max_stack_objects: 32` moves it. Verify the table against the field list
  in code before trusting it.
- `ModelConfig.from_checkpoint` fills omitted `attention_qk_norm=False`
  regardless of `world`, before constructing; world-only `record_vocabulary` /
  `definition_names` fills stay as they are.
- Fresh-constructor default resolution: in `validate_value_architecture`,
  `if not self.attention_on and "attention_qk_norm" not in self.model_fields_set:
  self.attention_qk_norm = False`. Fix the two invalid-object callers:
  `tests/model/test_torch_container_load.py:110` (mutation) and
  `tests/model/test_prepare_rows.py:794` (`model_copy(update={"attention_on": False})`
  bypasses validation) — construct a valid config instead.
- Continuation resume (`manabot/training/state/continuation.py:273-282`) compares
  the observation semantically:
  `ObservationConfig.from_checkpoint(json.loads(header["observation"])) == settings.observation`,
  same error on mismatch or decode failure; digested-file integrity checks unchanged.
- **Learner objective on resume.** Nothing today compares learning settings on
  resume, so an old QK-norm run would pass `resume_model` and silently gain z-loss.
  Add an optional `Counts.learning` record (`exclude_if None`, so `counts_sha256`
  of old saves is unchanged) holding `settings.learning.model_dump(mode="json")`;
  on resume with a saved record, compare decoded values and refuse a change like
  `resume_model`. With `updates > 0` and no saved record, refuse with "resume from
  the revision that started the run". *For review:* passed over inferring the
  old defaults (z-loss 0) for record-less saves — the recipe could have set
  fields explicitly through Etude config, so inference can be wrong.
- **`learner_digest`** (`self_play.py:366`; consumers: numerical incidents
  `state/incidents.py:72`, `verify/learning_regression.py:457`,
  `reports/training.py:208`, `eval/monitor.py:97`) changes with dump expansion.
  *Decided for review:* it is a new version of the evidence, not a span over
  historical receipts — consumers only group reports by equality, so old and
  new runs simply stop grouping together. Alternative passed over: a frozen
  projection like `architecture_identity`, which adds a second omission table
  for a digest nobody stores as a contract.

### Recipe declarations keep their Etude representation (review finding 3)

`SelfPlayRecipe` and its parent `RunSettings` are what `track(config=…)` submits;
Etude's `resume_conflicts` compares that declaration field by field, so adding
`"backend": "torch"` to an old declaration with the same seed reports a conflict
before the restore callback runs. **Keep `exclude_if` on `SelfPlayRecipe.backend`
and `RunSettings.combat_probe_*`** (declaration representation unchanged) and
make the admitted run record explicit instead: `out/config.json` writes
`run_settings` and the recipe fields field by field from `model_fields`, not
through their dump. *For review:* passed over making those dumps explicit plus a
compatibility projection on the owner — a second representation for no reader.
Test: a real old declaration (omitting `backend`) resumes to the restore callback;
a genuinely changed backend still conflicts. Implement checks
`experiments/eval_precision_profile.py:74` (has `ModelConfig` fields) is not a
`track(config=…)` declaration.

### The run record retains exact inputs (review findings 1 and 2)

- **When written:** after `self_play_games` validates replayed roots and before
  the first `publish`/update (`self_play.py:1314-1327`), so a refused recovery or
  root-replay failure never replaces the previous record. `fresh_iteration`
  writes at the same point in its flow.
- **`out/config.json`:** written once per run by its first admitted attempt. A continued child
  may inherit a parent's file and writes its own after root validation. Keys: `settings` (explicit `SelfPlay`), `backend`, `seed`, `kind`,
  `recipe`, `etude_run` (the live run's `address` or null for `fresh_iteration`),
  `learner_digest`, `horizon` (the schedule's configured value),
  `started_at_update` (0 for a fresh run; N when an older run first gains a
  config on resume, so it is not mistaken for the original settings), and
  `inputs` (below). The recipe's `updates` argument is not the target.
- **`out/attempts/<start_update>.json`** per admitted attempt: effective target
  `run.until("updates", default=updates)` (Etude 0.5.1; `--until` resolves there),
  producer revision via `etude.eval.source.source_commit`, backend, device,
  workers, threads, row limits. Written every attempt (tiny), so changes across
  attempts are always visible.
- **Deck population:** `UniformDecks` rosters are 17–31 MB, so not inline. Write
  the realized `UniformDecks` once as `out/inputs/decks-<digest>.json` (ordered,
  duplicates, both boards, `entry_ids`), committed locally (dotfile temp +
  `os.replace`) before the config that names it; config records
  `{"path": "inputs/decks-<digest>.json", "digest", "deck_count", "decklists",
  "sampling"}`. A reader rehydrates with `UniformDecks.model_validate` and checks
  `.digest`. Reuse the digest admission already computed. A fixed `match` is
  inlined in full.
- **Policies:** teacher and pretrained/parent policies recorded with the
  existing `parent_checkpoint` provenance (`self_play.py:618`: Etude run, update,
  byte sha256). When the run/update is absent (local-only file), copy the file
  to `out/inputs/policy-<sha256>.safetensors` and reference that path. Worker
  staging paths only as a diagnostic field.
- All writes atomic via dotfile temp + `os.replace`; Etude skips dotfiles and
  `.partial` (`etude/carriage.py:319`).

### Unchanged

- Public API snapshot: `scripts/public_api.py` records field presence and
  requiredness only, so `tests/public_api.json` stays unchanged.
- Stored eval/replay/wire identity models keep `exclude_if`: `MatchConfig`,
  `UniformDecks`, `Deal`, `AuthoredMatchup`/`DeckMatchup`,
  `EvaluationKey`/`PlayerRegistration`/`MonitorProtocol`, `Counts`,
  `GameErrorPolicy`/`GameAttempt`/`GameErrorState`, `GameInputs`; frozen
  `experiments/*.py` and `recipes/tla_trophy_cohort.py` pins untouched. The run
  record still writes these explicitly.
- `damped_policy_loss(..., logit_z_loss=0.0)` and `UpdateSettings.logit_z_loss=0.0`
  stay; `DampedPolicyLearning` is the config authority.

## Passes

- **Pass 1 complete in `47099345f`.** Explicit config and checkpoint serialization, depth stabilizer defaults, historical receipt compatibility, and learning admission on resume passed targeted checks.

### Pass 2: run record, input retention, docs

Delivers outcome 3 and 5. Teaches whether a second machine can rebuild the run
from `out/` alone.

- `self_play.py`: `run_record(...)`, `write_run_record(...)`, deck companion and
  policy references; call in `self_play` after root validation and in
  `fresh_iteration`.
- Tests (`tests/training/test_self_play_loop.py`): fresh, resumed and
  `fresh_iteration` runs write the files with every active field explicit;
  effective target from `--until` (e.g. recipe 800, until 1000 → 1000, horizon
  unchanged); two fixtures with identical deck card tables and different
  `entry_ids` rehydrate to distinct populations that verify their digests; a
  tiny sampled run through both entry points resolves the companion by its
  relative path; refused resume and failed root replay leave the prior
  `config.json` untouched and no temp file; an older run gaining a config
  records `started_at_update`.
- Docs listed in outcome 5.
- Acceptance: `uv run python scripts/public_api.py check` plus the pytest list
  below.

```bash
uv run python scripts/public_api.py check && \
uv run pytest tests/model/test_pinned_pilot.py tests/test_public_api_contract.py \
  tests/model/test_attention_stabilization.py tests/model/test_record_vocabulary.py \
  tests/model/test_torch_container_load.py tests/model/test_prepare_rows.py \
  tests/training/test_self_play_loop.py tests/training/test_tla_trophy_recipe.py \
  tests/training/test_kickstart.py tests/training/test_update_backends.py \
  tests/training/test_numerical_health.py tests/training/test_memory_self_play.py \
  tests/training/test_training_game_journals.py -q
```

Demo: `uv run etude train manabot/recipes/local.py`, then open
`out/config.json` (`"attention_qk_norm": true`, `"logit_z_loss": 0.0001`,
`"max_stack_objects": 32`, …), `out/attempts/0.json`, and the first policy's
header.

## Deferred findings

None yet.

## Open choices for ship-review

- Record-less old saves refuse resume rather than infer z-loss 0. (Note: if
  refused, an older run without `Counts.learning` cannot reach `write_run_record`
  to write `started_at_update=N`, so `started_at_update > 0` only triggers when
  a save has `Counts.learning` without an existing `out/config.json`.)
- `learner_digest` treated as new evidence version.
- `RunSettings`/`SelfPlayRecipe` keep `exclude_if`; explicitness lives in the run record.
- Run record layout: `config.json` + `attempts/<start_update>.json` +
  `inputs/decks-<digest>.json` / `inputs/policy-<sha256>.safetensors`. This is
  the first version future readers rely on — confirm the path form before ship.
- **Continued child runs.** The installed Etude 0.5.1 SDK copies the parent's
  output into the child when continuing from output. Use `run.address` to
  recognize which run owns `config.json` and update the docs to say once per
  run. Test that the child's first admitted attempt replaces its inherited
  copy while a same-run resume keeps the original bytes.
