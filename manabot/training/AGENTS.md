# Training agent guide

## Training configs and defaults

- **Explicit saved configs and run records:** Active fields on `ModelConfig`,
  `ObservationConfig`, `DampedPolicyLearning`, `Learning`, `Kickstart`, and
  `SelfPlay` (except retired `world`) serialize explicitly—do not hide active
  model or training fields with `exclude_if`. Keep `exclude_if` only on stored
  eval/replay/wire identity models (`MatchConfig`, `UniformDecks`, `Deal`,
  `AuthoredMatchup`/`DeckMatchup`, `EvaluationKey`/`PlayerRegistration`/
  `MonitorProtocol`, `Counts`, `GameErrorPolicy`/`GameAttempt`/
  `GameErrorState`, `GameInputs`) and Etude declaration models (`RunSettings`,
  `SelfPlayRecipe`). Preserve historical `architecture_identity` hashes in
  `manabot/model/architecture.py` through its historical-omission projection,
  and fill legacy omissions in `ModelConfig.from_checkpoint`. Every
  `self_play` / `fresh_iteration` run commits `attempts/<start_update>.json`
  after root validation and materializes `config.json` from the first
  committed attempt. Etude runs write these under
  `out/runs/<etude-address>/_training/`, using the stored `RunRecord.id`
  verbatim. The reserved leaf keeps compact and qualified addresses distinct.
  Standalone iterations write directly under `out/`. Each attempt carries
  its settings and input references, with earlier attempts at that update in
  `prior_attempts`. `out/inputs/` holds content-addressed companions for
  sampled rosters (`decks-<digest>.json`) and input policies
  (`policy-<sha256>.safetensors`). Continued children retain their
  starting save (`state-<sha256>/`) after root validation and record Etude's
  continuation source key. Ordinary retries follow Etude's rolling retention.
  Remote fetch is eventually consistent. Verify referenced inputs before use.
  Load from the same admitted policy bytes used for the recorded checksums.
  On retry, verify and load the first committed attempt's policy companions.
  A recipe path with different bytes needs a new run address. Repair invalid
  roster companions atomically from the admitted roster.
  The first attempt and portable save share one admitted setup with the full
  authored match or sampled roster reference, policy references, readings,
  lookup-buffer digests, rollout behavior and collection procedure. The first
  attempt also binds model, observation and learning settings before the first
  save. `Counts.inputs_sha256` binds the save's setup, which governs a child's
  first admission. Older saves use recipe values for fields they did not
  record. Read historic counts readings and header buffer digests for older
  layouts. Require a selected save at or beyond the latest committed starting
  update once an attempt starts past zero. A surviving save folder or positive
  policy milestone also requires Etude's selection. On a child retry, verify
  the inherited digest until the child writes its own save. Counts bind the
  producing run so a child's save can resume at the inherited update. Name
  the child's inherited archive if the selection is missing or differs.
  Resume compares `Counts.learning` and refuses changed learning settings
  or record-less old saves.
- **Promote proven wins to defaults:** Turn proven training and architecture
  wins on by default at the deepest config layer
  (`ModelConfig.attention_qk_norm=True` when `attention_on=True`,
  `DampedPolicyLearning.logit_z_loss=1e-4`); reproducing an old training recipe
  runs its commit rather than keeping stale defaults on `main`.

## Decision-memory collection

Decision-memory capture is opt-in from positive record capacity or include-own;
search clones never append hypothetical records, while rollback snapshots preserve
capture. Raw prefix chunks can be interned across streams with identical early
content: a growing serving segment belongs to its native stream, never that shared
chunk. Historical diagnostic inputs without the capture setting mean enabled.

Profile observation retention separately from policy preparation: `_retain_obs_rows`
runs before the preparation track and includes MemoryStore capture. Capture is
nested under retention; do not add both as disjoint collection costs.

### Decision-memory rows

Collected and bootstrap rows retain immutable prefixes; materialize raw memory
only for admission/preparation, never as configured padded buffers per row. Prepared learner rows keep
ordinary action fields for reference distributions, never a second padded memory
owner beside Prepared (including prefetch). Numerical incidents are bounded
diagnostics and must report omitted complete prefixes explicitly. Etude's game
sampler prepares the log for a memory checkpoint and forwards each such row as
its own batch; `blank_decision_memory` on a seat's config is the ablation.

Expose read-only native transport metadata through
`managym.recording._VECTOR_READS`. Collectors own one recorded vector.
Native workers borrow disjoint slot ranges and publish packed rows in slot order.
Journal context and durable writes stay on the caller thread.
Runtime-checkable vector extension protocols list their concrete capability
methods. Python 3.12+ protocol checks use static lookup and miss the ordinary
native reads delegated by `RecordedVectorEnv.__getattr__`.
CLI subcommands import their execution runtime at the command boundary when
needed to keep migration/help available without the training SDK.

### Etude training records

If a direct launch on the shared Etude server cannot see the provider key,
check availability with the provider's Doppler environment and submit with
`etude queue` on the same server. Its running scheduler admits and cleans up
rentals with its own credentials. Confirm placement in `etude status`.

When a worker's cap buys enough time only if the GPU is shared, quote and
submit the whole group with `etude launch` and inject the Doppler credentials
into that command's launcher environment. Queue placement can assign a solo
worker deadline even when later jobs share the same machine. Check each
retained worker deadline after admission. If fetching source for several jobs
would exhaust Etude's preparation reservation, freeze their common revision
once before submitting and use that source receipt for the whole group.

A launched training job's experiment label must match the label supplied to
Etude tracking by its recipe/stage, including training in a subprocess. Etude
rejects a mismatch with `experiment_differs_from_launch` before the first update;
changing the launch label does not rename the recipe's tracking label.

For a training warm start, `run.input("start")` inside `with track(...) as run`
returns the staged `Path` directly. Verify the producer's exact raw or EMA
output on the local Etude track before recording an Etude `Input` locator.

Etude preserves a checkpoint's source suffix. Worker tests wait for a registered
checkpoint through the SDK, rather than assuming the file ends in `.pt`.

Training row tables belong under the metric run's `artifacts/`, named by their
content digest, with `.partial` staging before atomic rename. Etude's tracker
and launcher courier carry these immutable author artifacts before metric
references; they are never checkpoints. Resolve a reference through its selected
metric block's Storage and run prefix, after attempt/update supersession, so
relocated evidence and resumed runs keep the same meaning.

Etude report labels are the text metrics `run/kind` and `run/recipe`; explicit
declaration kind/job fields take precedence. `RunData.points` reads numeric
metrics only: read text through the stored block's series columns without
decoding the entire update history.

Etude requires every declared clock on each row, table and checkpoint. A
missing checkpoint clock warns and skips recording; verify the recorded
checkpoint, including downstream recipe outputs, rather than file existence.

Read a learner root's recorded config through
`TrainingRunSummary.stored.file.config_json`. Etude can carry that JSON in the
run declaration or in its launch specification. Compare decoded JSON to the
declared config before counting roots. Report job names can acquire config
digest suffixes when a source contains several configs under one launch name.

Etude launched source is an extracted commit without `.git`. Read its revision
through `etude.eval.source.source_commit`; direct `git rev-parse` in a training
loop cannot identify it. Local `--seconds` passes an ISO-8601 `ETUDE_DEADLINE`;
continuation targets use `ETUDE_UNTIL_CLOCK` and `ETUDE_UNTIL_VALUE`.
`etude continue` queues the child in the parent's pool with its rental settings.
A device config override must be runnable in that pool.
