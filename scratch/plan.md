# MTG-629: Explicit saved model/training configs and default depth stabilizers

## Direction

From Jack Heart (2026-12-01):

> * Saved checkpoint JSON and experiment run configs must be explicit — stop hiding active model/training fields with `exclude_if`. Export a full resolved config (every field including defaults) as part of running an experiment/self-play training run so any run's exact settings can be inspected and replicated directly.
> * Turn proven wins on by default quickly and as deeply as possible; if someone wants an exact old training recipe, they run the old commit.

## Status

Pass 12 completes the ship-review direction. Commit `f76ec1c48` marks the
0.4.0 removals and checks their deadlines in release preflight. Commit
`63c8f0e76` restores attention timing for QK-normalized evaluation.

Passes 1–11 are committed. The ninth review (`ad1b8da6b`,
`scratch/concept-review.page.html`) confirmed the defaults, explicit
records, admitted setup and missing-pointer refusal, and found three further
admission gaps in operator-manipulated recovery. They are filed as MTG-650.

Publication verification against `main` at `8a44f87b9` covered all 921
training cases. The sweep had 900 passes and seven skips. All 14 failures
passed after fixing test expectations for explicit defaults and z-loss and
making the forward KL penalty measurable in the float32 loss comparison.
The four affected test files passed together (94 cases). The model and API
suite passed 182 cases, with one skip, including the pinned pilot. The public
API snapshot matched and Ruff passed on the changed Python files.

## User-visible outcome

1. **Explicit saved model and training records.** `model_dump()` of
   `ModelConfig`, `ObservationConfig`, `DampedPolicyLearning`, `Learning`,
   `Kickstart` and `SelfPlay` (except retired `world`) writes every active field;
   new checkpoints' `hypers.agent_hypers` / `hypers.observation_hypers` list every
   field. `checkpoint_payload()` becomes `model_dump()`.
2. **Depth stabilizers on by default** at the deepest config layer:
   `ModelConfig.attention_qk_norm=True` (resolves to `False` when `attention_on=False`
   and the field is omitted; explicit `attention_on=False, attention_qk_norm=True`
   still raises) and `DampedPolicyLearning.logit_z_loss=1e-4`. Every recipe on
   these types inherits both. Docs cite the only retained receipt, the interim
   exploratory report at `12d3f9acb` (branch
   `jack-heart/report-l4-depth-stabilizers`): log-partition 5.6–5.8 vs 58–71,
   no rejected steps, 8L u200 +7.0 ± 8.6 pts vs native-v4. The Task brief's
   later figures (+9.4 ± 8.8, 56.3% pooled) have no receipt on any branch; when
   `evals-b7298b821bdb`'s report lands, cite it instead.
3. **Reproducible run record.** `config.json` holds the initial admitted
   configuration and `attempts/<start_update>.json` holds each attempt's resolved
   settings. Etude runs write them under `out/runs/<etude-address>/_training/`.
   Standalone `fresh_iteration` writes them under `out/`. Records reference
   policy, deck and inherited-state files under `out/inputs/`. Callers supply
   their snapshot components again. Same-run retry saves follow Etude's
   rolling retention.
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
and `RunSettings.combat_probe_*`** (declaration representation unchanged).
`config.json` records the selected backend and resolved device and fills
omitted `run_settings` fields from `model_fields`. *For review:* passed over making those dumps explicit plus a
compatibility projection on the owner — a second representation for no reader.
Test: a real old declaration (omitting `backend`) resumes to the restore callback;
a genuinely changed backend still conflicts. Implement checks
`experiments/eval_precision_profile.py:74` (has `ModelConfig` fields) is not a
`track(config=…)` declaration.

### The run record retains exact inputs (review findings 1 and 2)

- **When written:** after `self_play_games` validates replayed roots and before
  the first `publish` or update, so a refused recovery or
  root-replay failure never replaces the previous record. `fresh_iteration`
  writes at the same point in its flow.
- **`config.json`** is the earliest committed attempt of its run address
  with `start_update` presented as `started_at_update`. It includes that
  attempt's effective target and source revision. If config writing is
  interrupted, the loop derives it from the first committed attempt on retry.
- **`attempts/<start_update>.json`** per admitted attempt (review Q1,
  recommended direction taken): the *same* projection as `config.json`'s
  `settings` — the full resolved `SelfPlay` as admitted by this attempt, plus
  resolved `RewardConfig` — with start update, effective target, producer
  revision (`source_commit`) and the checkpoint's dirty-source marker, backend,
  device, and input references. No hand-picked execution list, no diff against
  `config.json`. Retries at the same update keep the newest at top level and
  earlier ones in `prior_attempts`, each readable on its own. *For review:*
  passed over a diff from `config.json` (saves JSON, adds merge semantics) and
  a growing override list.
- **Target:** resolve `run.until("updates", ...)` only after Etude has
  established the `updates` clock. Calling it first broke `track()` on Etude
  0.5.1 (`undeclared clock: 'updates'`, review repro); `etude train` hid it.
- **Deck population:** `UniformDecks` rosters are 17–31 MB, so not inline. Write
  the realized `UniformDecks` once as `out/inputs/decks-<digest>.json` (ordered,
  duplicates, both boards, `entry_ids`), committed locally (dotfile temp +
  `os.replace`) before the config that names it; config records
  `{"path": "inputs/decks-<digest>.json", "digest", "deck_count", "decklists",
  "sampling"}`. A reader rehydrates with `UniformDecks.model_validate` and checks
  `.digest`. Reuse the digest admission already computed. A fixed `match` is
  inlined in full.
- **Policies:** teacher and pretrained load a private snapshot which is
  retained as `out/inputs/policy-<sha256>.safetensors`. The Etude input artifact
  reference, when verified, and the producer experiment, run and update are
  provenance. One update publishes distinct raw and EMA files. The snapshot's
  checksum feeds `learner_digest` and teacher resume.
- **Reward and caller-supplied inputs:** resolve `RewardConfig` once, use it
  for collection and the record. For `snapshot_vector`/`scorer`/`bank`/
  `capture_predicate`, record that the caller must supply it and any producer
  or retained-state identity available (review Q3: no portable format now).
- **Continued child:** the first attempt names the exact inherited save under
  the child's `out/inputs/state-<sha256>/` and records Etude's parent source key,
  clock and value. Etude prunes ordinary same-run saves on its existing schedule.
- Install inputs before committing the attempt. Local publication uses
  atomic replacement or rename from hidden staging paths.

### Run record identity (third and fourth reviews, settled)

Pass 6 `aa50df355` and pass 7 `56a89caaf`: records live at
`out/runs/<RunRecord.id verbatim>/_training/` (reserved leaf; compact `probe` and
qualified `probe/probe` are distinct); inputs stay content-addressed and shared
at `out/inputs/`; every input policy keeps a checksum companion (Etude locator
is provenance); inherited state installs under `inputs/state-<sha256>/` only
after root validation; lineage is Etude's supplied `Continuation` source key
plus the archived save (no derived parent address); remote fetch is documented
as eventually consistent.

### Fifth review (pass 8, settled)

Pass 8 `ec4982365`: retries load the first committed attempt's retained
policies (recipe path with different bytes refused; damaged copy fails with
its expected SHA-256), invalid roster companions are rewritten from the
admitted roster, and `docs/training.md` says continuations keep the objective.

### Sixth review (pass 9, settled)

Pass 9 `660a23ae9`: the typed first attempt governs pre-save retries (model,
observation, learning, roster); save headers carry policy and sampled-roster
references bound by `Counts.inputs_sha256`; a child verifies them, older saves
fall back to recipe paths.

### Seventh review (pass 10, settled)

Pass 10 `18802f9aa` binds the authored match or sampled roster, policies, input readings, lookup-buffer digests and behavior in one attempt and save setup, and refuses recovery before the latest committed starting update.

The review reproduced the four failures in `scratch/concept-review.page.html`
(`5e1292f1a`). The fixed match appears once in `inputs.decks`. To
reconstruct a fixed run, pass that value as `match`.
New saves bind the shared setup with `Counts.inputs_sha256`. Saves predating
it retain their original admission checks. A missing child pointer now names
the required update and the archived inherited save.

### Eighth review (pass 11, settled)

Pass 11 `085a4adc6` refuses a missing Etude selection when saved progress
survives, verifies a child's inherited manifest until it writes its own
save, binds collection settings, and writes the policy input contract once.

Twenty focused self-play cases and six portability cases passed across Torch,
MLX and legacy layouts. Ruff and the public API check passed. The local Etude
CLI trained to update 1, refused the missing pointer, and resumed to update 2
when the pointer was restored. The resumed attempt and save carried the same
digest-bound setup. The replaced-pointer fixture confirmed that Etude may
prune the original save even when self-play refuses the replacement. The
archived child input provided the exact bytes to restore.

### Ninth review (filed as MTG-650)

Aligned: defaults and historical loads, declaration/attempt/config,
decks and policies, milestones vs saves, snapshot requirements. Gaps,
reproduced with real Etude tracking and filed together as MTG-650:
selected-save classification on continuations (handoff at 1 with a save at 2
accepted; child-owned save re-archived as inherited after its receipt was
removed), ordinary retry accepting another run's save, and stream count /
snapshot settings outside `CollectionSettings`.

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

- Pass 1 `47099345f`: explicit serialization, stabilizer defaults, historical receipts, learning admission on resume.
- Pass 2 `208e60ac7`: run records and exact inputs after root admission.
- Pass 3 `736a319c1`: full attempt settings and reward, implicit/declared clocks, snapshot requirements, continued parent's save.
- Pass 4 `55b8ed578`: exact raw/EMA policy bytes via verified Etude keys, checksum companions otherwise; fresh deck-belief iteration fits and publishes.
- Pass 5 `209a7cb06` binds policy loading and receipts, commits attempts before config, retains the child's starting save, and documents snapshot dependencies.
- Pass 6 `aa50df355` scopes Etude records by experiment and run name, retains all input policies, and installs inherited state after root admission.

- Pass 7 `56a89caaf` uses the verbatim Etude address with a reserved
  `_training` leaf, preserves the supplied continuation with the inherited
  save, and documents eventually consistent remote fetch.

Pass 7 verification (`ed5b63063`): 12 focused pytest cases, Torch-free MLX
continuation, public API check; compact parent / qualified child refusal and
retry published correctly; two-update CLI smoke matched under
`out/runs/local/_training/`.

- Pass 8 `ec4982365`: retries bind to committed policy inputs; roster
  companions repaired; 13 focused cases + public API check passed.
- Pass 9 `660a23ae9`: the typed first attempt governs pre-save retries. Save
  headers carry policy and sampled-deck references bound by
  `Counts.inputs_sha256`. A child verifies the saved companions and uses the
  recipe paths for older saves.

Pass 9 verification: 25 distinct focused cases passed, including config-write
interruption, unchanged update-zero weights, child retries with deleted policy
sources, corrupt reference refusal, legacy child admission and Torch/MLX
recovery. The Torch/MLX hooks forward `settings_digest`, and the four-row
cross-backend fixture trains the critic even if the actor filter is empty.
Ruff and the public API check passed. The local Etude CLI trained to update 1
and resumed to 2 with explicit stabilizer defaults and a matching saved input
digest.

Pass 10 verification: 22 focused self-play and kickstart cases passed,
including pre-publication readings and lookup changes, current-to-EMA refusal
with compatible execution changes allowed, changed fixed matches on children,
legacy saves, and missing-pointer refusal followed by successful retry. Five
portable continuation cases passed across Torch and MLX, including the
Torch-free MLX path. Ruff and the public API check passed. A local Etude CLI
run trained to update 1 and resumed to 2 with matching config, attempt and
save setups and the same digest bound by the saved counts.

Focused acceptance command:

```bash
uv run python scripts/public_api.py check && \
uv run pytest tests/model/test_pinned_pilot.py tests/test_public_api_contract.py \
  tests/model/test_attention_stabilization.py tests/model/test_record_vocabulary.py \
  tests/model/test_torch_container_load.py tests/model/test_prepare_rows.py \
  tests/training/test_self_play_loop.py tests/training/test_training_run_record.py \
  tests/training/test_tla_trophy_recipe.py \
  tests/training/test_kickstart.py tests/training/test_update_backends.py \
  tests/training/test_numerical_health.py tests/training/test_memory_self_play.py \
  tests/training/test_training_game_journals.py -q
```

Demo: `uv run etude train manabot/recipes/local.py`, then open
`~/.etude/track/local/out/runs/local/_training/config.json` (`"attention_qk_norm": true`,
`"logit_z_loss": 0.0001`, …), `…/attempts/0.json`, and the first policy's header.

## Deferred findings

- **Selected-save classification, retry producer, collection stream count
  and snapshot settings** (ninth review): filed as MTG-650 in Wave infra,
  to build on main after this merges. Its open questions: whether Etude
  delivers a child's first receipt with its selected state, and whether
  stream count and snapshot settings fix at first admission.
- **Etude handoff carries parent storage address and committed save
  identity; Etude retires selected state only after admission succeeds**
  (ninth review, Etude Task in `loopflowstudio/etude`).

- **Run export for the standalone belief sampler and Etude tutorial loop**
  (review: File Task). Neither loop is touched here; extending the record to
  them needs each loop's fitted inputs and recovery state identified. A
  separate Task after this record format settles.
- **Portable description of caller-supplied snapshot inputs** (review Q3, both
  reviews). Records requirement and provenance only; serializing Python
  callables is a new capability. Waits for a caller that needs one.

- **Consistent publication of records and their inputs** (fourth review Q3,
  Etude Task in `loopflowstudio/etude`): Etude's shipper and worker courier
  list then read, so a replaced attempt can publish before its new input.
  Freeze membership at the publication boundary and test a shipment across an
  attempt replacement. Until then the docs call remote fetch eventually
  consistent.
- **Exact parent storage address in Etude lineage** (fourth review Q2): needs
  Etude's `Continuation` to carry the parent's full address; record it once
  Etude supplies it.

## Open choices for ship-review

- Missing Etude selection with surviving progress refuses and names the
  recoverable save; no automatic newest-folder pick (eighth review Q1).
- A child verifies its inherited digest until it has its own save; a
  child-produced save at the inherited update is accepted (eighth review Q2).
- Collection procedure (learning seats, batch closure, games per stream,
  matchup curriculum, deck source) joins the admitted setup; transition quota
  and target stay per attempt (eighth review Q3). Durable once saves carry it.

- Attempt and save share one admitted setup: deck input (fixed match or
  sampled roster), policy input contract and rollout behavior; target and
  compatible execution stay per attempt (seventh review Q1). Encoding is
  durable once saves carry it.
- A recorded child with no selected save stops at its inherited boundary and
  names its archived save; no automatic rewind (seventh review Q2).

- The first admission fixes model, observation, objective and input
  identities until a save carries them; target and compatible execution
  settings stay per attempt (sixth review Q1).
- Save headers carry the admitted input references; a child reconstructs from
  them rather than an ancestor's record address (sixth review Q2).

- The first committed warm-start policy is bound to the run address; a
  different policy at the recipe path on retry is refused, and a replacement
  warm start takes a new address (fifth review Q1).
- Learning objective is fixed across retries and continuations (fifth review Q2).

- Record-less old saves refuse resume rather than infer z-loss 0. (Note: if
  refused, an older run without `Counts.learning` cannot reach `write_run_record`
  to write `started_at_update=N`, so `started_at_update > 0` only triggers when
  a save has `Counts.learning` and there is no earlier attempt for this run address.)
- `learner_digest` treated as new evidence version.
- `RunSettings`/`SelfPlayRecipe` keep `exclude_if`; explicitness lives in the run record.
- Each attempt carries complete resolved settings (review Q1).
- Policies always retain a checksum companion; the Etude locator is provenance
  only (third review Q2).
- Record paths carry the verbatim Etude address plus a reserved `_training`
  leaf (third review Q1, fourth review Q1).
- Lineage is Etude's source key plus the archived save; no derived parent
  address (fourth review Q2).
- Remote fetch is eventually consistent until Etude snapshots publication
  (fourth review Q3).
- Continued runs retain their exact inherited save; ordinary retries keep
  rolling retention (second review Q1).
- `config.json` is a view of the earliest committed attempt (second review Q2).
- Run record layout: `runs/<etude-address>/_training/config.json` +
  `runs/<etude-address>/_training/attempts/<start_update>.json` +
  `inputs/decks-<digest>.json` / `inputs/policy-<sha256>.safetensors` /
  `inputs/state-<sha256>/`. This is
  the first version future readers rely on — confirm the path form before ship.
- **Continued child runs.** A child inherits the records in the parent's
  `runs/<parent-address>/_training/` and writes its own after validating roots.
  A same-run resume keeps the original config bytes.

## Ship-review direction (2026-12-02)

Jack Heart, in ship-review: "can we make sure the historical stuff is slated to go away in 0.4.0 somehow"

Asked which scope; answer chosen: "Both, refuse old ckpts (Recommended)": 0.4.0 removes the
resume compatibility for pre-change saves, and refuses checkpoints that omit any
field with an error naming v0.3.x as the last release that reads them (like the
v1–v8 policy-input drop). The pinned pilot and the hosted released policy need
re-saving before 0.4.0.

Pass 12 (completed):

1. Tag every compatibility path this PR adds as one deletable graph removable in
   0.4.0, using the existing comment form (`managym/src/python/layout_bindings.rs:236`):
   - old-save resume: `TrainingInputs`, the `legacy_input` branches in
     `continuation.py`, `legacy_readings` decoding of older saves, the null-readings
     encoder case, the "save predates recorded learning settings" refusal,
     `AdmittedSetup.collection` NotRequired;
   - old-checkpoint load: the `attention_qk_norm=False` fill in
     `ModelConfig.from_checkpoint`, `HISTORICAL_AGENT_OMISSIONS` /
     `HISTORICAL_OBSERVATION_OMISSIONS` and `historical_omissions` in
     `manabot/model/architecture.py`.
   For the checkpoint graph, the 0.4.0 replacement is refusal: a checkpoint missing
   any `ModelConfig`/`ObservationConfig` field raises a typed error naming
   `v0.3.x` as the last release that reads it. Document that in
   `docs/observation-and-model.md` beside the old-checkpoint paragraph and in
   `docs/training.md` for old saves.
2. Enforce the deadline: one machine-readable marker (e.g.
   `# compatibility: remove in 0.4.0 (<graph name>)`) and a test that reads
   tracked files and fails when `pyproject.toml`'s version is >= a marker's
   version. Convert the existing `layout_bindings.rs` 0.4.0 tag to the same
   marker so it is covered. Document the marker in `docs/development.md`
   under "Patch-clean main".
3. Fix CI (review finding f1): `experiments/eval_precision_profile.py` hooks
   `nn.MultiheadAttention`, but QK-norm attention calls `attend_objects`
   functionally, so the profile loses its `attention` bucket
   (`tests/eval/test_eval_precision_profile.py:174`, `KeyError: 'attention'`).
   Label the attention computation in both paths.

Ship-review questions 1–4 (scope, layout, old-save refusal, receipt) and
findings f2–f6 were not answered; keep them as built.

The deadline test passed on 0.3.1. In a temporary Git repository a tracked
Rust marker passed at 0.3.99 and failed with its file and line at 0.4.0 and
0.10.0. When removing the architecture projection, verify the replacement
pilot and hosted policy with the 0.4.0 reader. Current writers still use
the layout-v2 hash even when all config fields are explicit.

CPU capture and replay reproduced the arena logits and reported positive
attention time with QK normalization both enabled and disabled. The focused
test found exactly one populated attention scope per layer in each case.
The synthetic CUDA trace test passed. The run used no CUDA hardware.
