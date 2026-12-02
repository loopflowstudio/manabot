# MTG-629: Explicit saved model/training configs and default depth stabilizers

## Direction

From Jack Heart (2026-12-01):

> * Saved checkpoint JSON and experiment run configs must be explicit — stop hiding active model/training fields with `exclude_if`. Export a full resolved config (every field including defaults) as part of running an experiment/self-play training run so any run's exact settings can be inspected and replicated directly.
> * Turn proven wins on by default quickly and as deeply as possible; if someone wants an exact old training recipe, they run the old commit.

## Status

Passes 1–4 are committed. The second concept review
(`scratch/concept-review.page.html`, 1d49eabab, 23d8b1419 vs origin/main
`ea3c1fffa`) found four new `Fix here` gaps, each reproduced locally by the
reviewer; pass 5 closes them. Its earlier seven findings are closed (passes 3–4).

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
3. **Reproducible run record.** Every `self_play` / `fresh_iteration` run writes
   `out/config.json` (the initial admitted configuration) plus, for a sampled
   roster, a content-addressed `out/inputs/decks-<digest>.json` companion, and per
   admitted attempt `out/attempts/<start_update>.json` carrying that attempt's
   complete resolved settings. A reader can fetch the config or any attempt,
   retrieve and verify every input it names, and start the same setup.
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
`out/config.json` records the selected backend and resolved device and fills
omitted `run_settings` fields from `model_fields`. *For review:* passed over making those dumps explicit plus a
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
- **`out/attempts/<start_update>.json`** per admitted attempt (review Q1,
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
- **Policies (review Q2, recommended direction taken):** teacher and
  pretrained record a durable locator for the exact admitted file: the Etude
  input artifact reference when one resolves to those bytes, otherwise
  `out/inputs/policy-<sha256>.safetensors`. Writer experiment/run/update stay
  as provenance only — one update publishes both raw and EMA files, so the
  coordinates alone are ambiguous (review repro: two update-1 policies, same
  coordinates, different digests). `learner_digest` must hash input byte
  identities, not worker staging paths. *For review:* passed over always
  copying a companion (portable, more storage).
- **Reward and caller-supplied inputs:** resolve `RewardConfig` once, use it
  for collection and the record. For `snapshot_vector`/`scorer`/`bank`/
  `capture_predicate`, record that the caller must supply it and any producer
  or retained-state identity available (review Q3: no portable format now).
- **Continued child:** the first attempt from inherited state records Etude's
  parent continuation coordinate and a route to its save (parent state stays
  with its owner), so a reader never mistakes `started_at_update=N` for a fresh
  start or another parent's save at the same N.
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

- Pass 1 `47099345f`: explicit serialization, stabilizer defaults, historical receipts, learning admission on resume.
- Pass 2 `208e60ac7`: run records and exact inputs after root admission.
- Pass 3 `736a319c1`: full attempt settings and reward, implicit/declared clocks, snapshot requirements, continued parent's save.
- Pass 4 `55b8ed578`: exact raw/EMA policy bytes via verified Etude keys, checksum companions otherwise; fresh deck-belief iteration fits and publishes.

### Pass 5 (next): close the second review's four gaps

Delivers a run record whose every reference survives the parent advancing,
names the bytes actually loaded, and can never show a config without its
attempt. Teaches whether retained continuation state is affordable in storage.

1. **Admitted policy is what loads** (review: "Bind the receipt to the policy
   bytes loaded by the worker"; repro: swapping the staged file between load and
   record recorded the update-1 digest for an update-0 load). Admit each selected
   policy once (`run_record.py:294-313`, `self_play.py:504-526`): checksum, then
   load, record the locator/companion, check teacher continuation and compute
   `learner_digest` from that one admitted input. If the worker path is mutable,
   load from the immutable companion copy. Worker staging paths leave the
   portable settings. Test: replace the staged file after admission; the
   record and the loaded weights agree.
2. **One commit point for admission** (repro: failure after `config.json`
   left quota 4 with no attempt; retry ran with quota 8). Write inputs, then
   `attempts/<start_update>.json`, then `config.json` derived from the earliest
   committed attempt of this run address; a missing config with attempts
   present is regenerated from that attempt (`run_record.py:351-370`). Test
   an injected failure after each write.
3. **Continued run's starting state is retained** (repro: child named
   `state/<save>`; parent resumed to 2 and Etude pruned the old directory).
   At the restore boundary (`self_play.py:1181-1207`), retain the inherited
   save (tensors, Adam, RNG/host state, replayed roots) once as a content-addressed
   verified artifact (`out/inputs/state-<sha256>/` with a file-digest manifest)
   and put that reference in the child's first attempt, keeping parent address
   and clock as lineage. Ordinary same-run retries record their restored state
   digest only and follow Etude's rolling retention. Test: extend
   `test_self_play_loop.py:413-443` so the parent advances and prunes, then the
   child's reference still fetches and verifies. *For review:* passed over
   retaining every resumed boundary (replay-any-attempt, multiplies storage)
   and naming the parent's current save (wrong weights).
4. **Docs state what snapshot receipts reproduce**: `docs/experiments.md:250-261`
   and `docs/training.md#run-record` say caller-supplied snapshot components
   (vector, bank, scorer, capture predicate) are recorded by producer and bank
   state digest only and must be supplied again.

Checks: the targeted run-record/resume tests touched, `scripts/public_api.py check`,
then the acceptance command below for CI.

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
`out/config.json` (`"attention_qk_norm": true`, `"logit_z_loss": 0.0001`, …),
`out/attempts/0.json`, and the first policy's header.

## Deferred findings

- **Run export for the standalone belief sampler and Etude tutorial loop**
  (review: File Task). Neither loop is touched here; extending the record to
  them needs each loop's fitted inputs and recovery state identified. A
  separate Task after this record format settles.
- **Portable description of caller-supplied snapshot inputs** (review Q3, both
  reviews). Records requirement and provenance only; serializing Python
  callables is a new capability. Waits for a caller that needs one.

## Open choices for ship-review

- Record-less old saves refuse resume rather than infer z-loss 0. (Note: if
  refused, an older run without `Counts.learning` cannot reach `write_run_record`
  to write `started_at_update=N`, so `started_at_update > 0` only triggers when
  a save has `Counts.learning` without an existing `out/config.json`.)
- `learner_digest` treated as new evidence version.
- `RunSettings`/`SelfPlayRecipe` keep `exclude_if`; explicitness lives in the run record.
- Each attempt carries complete resolved settings (review Q1); durable Etude
  locator for policies with companion fallback (review Q2).
- Continued runs retain their exact inherited save; ordinary retries keep
  rolling retention (second review Q1).
- `config.json` is a view of the earliest committed attempt (second review Q2).
- Run record layout: `config.json` + `attempts/<start_update>.json` +
  `inputs/decks-<digest>.json` / `inputs/policy-<sha256>.safetensors` /
  `inputs/state-<sha256>/`. This is
  the first version future readers rely on — confirm the path form before ship.
- **Continued child runs.** When Etude hands the parent output to a child, the
  child writes its own `config.json` after validating roots. Ownership comes
  from `run.address`; a same-run resume keeps the original bytes.
