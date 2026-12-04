# Belief training from player games — MTG-357

## Current integration direction, 2026-11-14

The Etude operator's comments `0bb084c3-48ac-49d0-acbe-2d2e23deecd8` and
`15be0e3e-09c2-406f-b491-e9fc87b4bd59` supersede the producer-facing commit
API and exact lost-interval accounting requirements below. The latter reports
Jack Heart's replies "walk me through this", then "yes".

Etude publishes stored out membership after its named bytes. Fits are declared
from that stored state, selecting immutable self-contained content-keyed packs,
never `producer.json`. No producer-facing remote commit receipt is required or
planned. EXP-76 supplies out-member discovery/Input construction in
ExperimentState; use its final API rather than the proposed spelling.

The first handoff restores the player checkpoint as a new attempt with fresh
streams and unique per-attempt game IDs. Games unfinished at machine loss are
absent. Exact reserved/started-game accounting and recovery counterexamples
requiring it are deferred, not prerequisites for this slice. Report the limit;
do not describe absent games as complete or claim exact game recovery.

Restart planning when EXP-76 lands and MTG-329 repins Manabot to Etude main.
Until then prepare independent pack/worker boundaries only. Added
`stage_snapshot_output` to stage verified packs as
`run.out/snapshots/<sha256>.json`, and `fit_sampler_input` to validate and fit
`ETUDE_INPUTS_DIR/snapshot`. Etude owns delivery, membership and attempt identity.
These helpers do not launch jobs or implement the pending experiment-state API.

Preparation validation: Ruff passed. The two focused fixture tests could not
collect because the local native extension lacks `managym.ObservationRead`,
required by current `manabot/env/failures.py`. No optimizer or games ran; the
runtime mismatch remains an unavailable test, not passing coverage.

## What to build

Train a reloadable TLA belief sampler for gameplay search, and make completed
player-training games reusable by independently progressing belief fits.
Completed private game shards feed immutable, producer-selected snapshots;
frozen-player collection is another producer of that same contract. The first
scientific reference remains original Small/raw/u1952, not MTG-349's adopted
player. Search integration and strength comparisons follow separately.

The developer sees a real chain: player update → completed games → snapshot A →
belief fit and reload, while later player work publishes snapshot B. A remains
unchanged. The final demo shows the dataset/producer/sampler identities, held-out
losses against native physical-deal odds, coverage and a viewer-safe prediction.
An honest negative result is useful; a fixture-only pipeline is not completion.

## Direction and evidence

Jack Heart: "The belief model is meant for search during gameplay".

Jack Heart: "At least in theory you could be using the training games as input data themselves".

Jack Heart identified two goals: "Train a belief model that we can use for the purpose it's discussed" and "Continue to push the limits of multi-stage training or multi-model training and discover the difficulties and the requirements of that kind of setup."

Jack Heart: "ok, so lets turn tat into a design and then start a puruse".

Jack Heart, Task comment 13f06c68-0d20-41f2-95f5-fc44d514850c:
"New design from the Task conversation: reuse completed player-training games through immutable producer-selected snapshots; exercise the real data handoff before expanding orchestration. Read scratch/tla-belief-sampler.md and scratch/design-discussion.md. Preserve prior work and USD25 cap. Stop at interactive demo; no auto-land."

The reported uniform-world versus oracle-search comparison motivates this work;
its exact run and sampling measure remain unrecovered. Do not identify it with
physical-deal sampling. The retained Ataraxos review describes final-policy
self-play, not mixed-history training. Deck-builder opening-value versus
full-game-outcome rewards remain separate. Full conversation quotes live in
`scratch/design-discussion.md`; historical producer/runtime and failed inventory
receipts live in `experiments/tla_belief_sampler.md` and remain unchanged.

## Current architecture and risk findings

- `sampling.py:AutoregressiveBeliefSampler` learns corrections to native
  physical-deal hand-count probabilities. Public constraints and normalized,
  order-independent commitment counts are inputs; hidden hands are targets.
  Its GRU decodes card counts, not game time. Keep this model. Retained-selection
  and foretold constraints cannot be represented: omit those viewer rows with
  reasons while continuing the game and history. Other constraint failures stop.
- `sampling_collection.py:capture_game` already validates public inputs before
  reading labels, advances both `ViewerHistory` instances on every transition,
  and uses a separate seeded reservoir. Its passive accumulation is now
  `GameAccumulator`, shared with scalar capture; keep `collect_schedule` as the
  dedicated frozen producer. Do not add a player game loop or use actor-loss filtering to choose belief rows.
- `sampling_data.py:SamplerDataset` now admits either unchanged v1 single-policy
  data or explicit `SnapshotBinding` membership. Snapshot games use `GameKey`,
  permit completed zero-row games and retain prospective `SplitPlan` assignment.
  `sampling_fit.py:_sample_training_rows` draws uniformly over nonempty games,
  then rows. `sampling_snapshot.py` verifies sealed shards and canonical packs;
  `sampling_publication.py` now retains the producer's acknowledged membership,
  split plan, output frontier and pending/verified references independently of
  learner saves. Maintained-loop/Etude saved-output integration remains absent.
- `training/rollout/collection.py:SeatRoutedCollector._collect/_settle_step`
  owns behavior inference, native stepping and game settlement. Complete-game
  batches keep weights fixed within games; one-seat exact-quota can span updates.
  `snapshot/restore` replays action prefixes. Export must distinguish replay
  reconstruction from new publication and preserve behavior changes in those
  spanning games. Existing `record_attempt` is recovery-specific, not a general
  successful-game sink; enabling export must not enable failure tolerance.
- `managym/src/agent/vector_env.rs:step_with_autoreset_on_env` resets before
  returning terminal buffers. `hand_snapshots` explicitly returns replacement
  hands after reset. `CapturedVector._step` retains pre-step semantic frames,
  but vectors expose neither both-viewer transition streams nor the required
  full constraint stream. Therefore a post-step Python callback is insufficient.
  Capture must observe the native step before reset, including mixed built-in
  continuation. `ShardedVectorEnv` must carry those observations in global slot
  order without changing policy sampling or sharing CUDA state with workers.
- `Game::step` in `flow/tick.rs` is positional; canonical public commitments and
  `TransitionReceipt` construction live in `decision.rs`'s semantic path. The
  new tap must share that provider-owned projection/receipt construction, not
  infer commitments from action-type IDs or change training to atomic compound
  commands. Preserve positional action support and native trivial skipping.
- Checkpoint admission (`belief/checkpoint.py`), reports (`reports/belief.py`),
  cohort analysis (`sampling_cohort.py`) and saved demo now accept snapshot
  bindings alongside v1 identities. Reports distinguish evaluation producers
  from training producers and equal-game from pooled-row losses. Retiring stage
  callers still need consolidation with MTG-329. Fits sharing a snapshot are fit
  seeds, not independent data-generation seeds.
- `infra/artifacts.py:ArtifactStore.publish/download` supplies immutable
  digest/size checked storage with no overwrite. Use it for private snapshot
  delivery; never store training data as policy checkpoints. Etude's
  `Run.log_table` writes immutable author artifacts, but a full logging queue
  drops its reference and counts the drop. Metric delivery alone cannot be the
  publication acknowledgement for requested training data.

### Execution ownership checked on 2026-11-14

`lf task status MTG-329 --json` reported idle with open PR #500, Graph `code`;
this checkout still has `training/execution.py` and Etude 0.3.2. MTG-329's current
`scratch/plan.md` and `implementation.md` instead describe `SelfPlay` + Etude
`Run`, deletion of execution.py, and current `training_jobs(state)` declarations.
Its source now pins Etude `9e8fec1268ed` over 0.4.0 requirements. `self_play.py` explicitly saves no
native game or RNG: resumed work starts fresh streams at update-derived seeds.
Thus the old collector's prefix reconstruction is not a maintained-loop recovery
proof. Integration must preserve acknowledged outputs and original game keys,
record abandoned in-flight games and distinguish newly started streams; exact
native/learner continuation is not supplied by the adjacent implementation.
Its `experiments/belief.py` still collects fresh frozen games after a policy;
that checkpoint-only example does not supply the requested reusable data handoff.
Do not extend the retiring executor or copy that recollection into this design.

EXP-66 was not registered in this repository's Loopflow task inventory. Read its
existing checkout's `scratch/design.md` and `training-jobs.md` instead. They
place work selection/deduplication with Etude's experiment-file pass, identify
PR #113 for review, and retain unknown cross-launcher ownership as an open issue.
No other Task was started or steered.

A contrary finding to MTG-329's earlier input-carriage failure: inspected
`etude.exp-66-name-the-job/src/etude/local.py` now passes job environment and
`inputs_directory` into `_prepare`, then `_place_inputs` verifies inputs.
`spec.py:Input` accepts a file with URI/run, digest and size;
`jobs.py:TrainingJob` accepts `inputs`. This supports a self-contained snapshot
file, without disguising it as `start=` a policy checkpoint. It is source
support in that checkout, not a released-version or remote-delivery proof.
MTG-329's earlier `input not given: 'start'` run remains valid historical evidence.

The prior mini inventory refused the shared launcher database; capacity, writer
ownership and costs remain unknown. A new version's empty database cannot prove
old work is idle. Resolve compatible read-only inventory and account for old
owners before any launch. No database migration/deletion, alternate controller,
or repeated speculative launcher adapter belongs here.

## Chosen architecture

### One passive capture state per game

Extend the maintained collector with an optional completed-game sink and the
native environment with opt-in capture transport. Capture is off by default.
A reusable accumulator owns both viewer histories, omission counts, independent
reservoir state and selected private labels. Scalar frozen collection and the
vector training tap feed the same accumulator. The accumulator never selects a
policy action or owns stepping.

Before each exposed decision, project both viewers and their native hand
constraints; select moments without labels, validate public inputs, then read
only admitted labels. At each committed positional transition, retain its native
public commitment/revisions and resulting viewer projection before autoreset.
Share receipt construction with the semantic path, without executing a second
command. Internal built-in decisions must advance history too. Trivial decisions
remain skipped and do not become model rows. Bound retained rows to eight
moments per game initially; retain complete replay prefixes separately.

Drain capture at the native/Python boundary before a slot can be reused. Persist
successful game closure and its shard atomically; only then acknowledge it to
the sink. Failed, truncated, abandoned and fatal attempts retain diagnostics and
prefixes but never successful labels. Completed zero-row games retain coverage.
Strict batch failures cannot publish an unverified successful subset. Export
errors propagate before the next optimizer update; completed prior work remains
intact. Successful enabled/disabled runs consume identical policy RNG streams
and produce identical player batches/gradients. Publication may add elapsed time.

### Durable games and immutable snapshots

Extend existing game/data types rather than build another replay dataset:

- Stable game identity is producer run + original attempt + global stream +
  game ordinal. Preserve that identity when reconstruction replays a prefix;
  a new attempt/game has a new identity. Native generation counters are only
  process-local guards. Deal/group identity is separately declared; a numeric
  seed in another run is not automatically the same game or dependent group.
- A producer record binds source/runtime/world/observation schema, behavior
  settings, policy role and actual weights generation. Record each seat's run,
  update and raw/EMA identity and weight digest, computed once per behavior
  generation, plus a saved-checkpoint reference when available. Do not claim an
  unsaved intermediate generation is a published checkpoint. Built-ins bind
  their code/configuration. Exact-quota games retain ordered step-range behavior
  segments; range selection includes a game only if all its segments qualify.
- A sealed private shard binds the game, producer segments, replay provenance,
  selected examples and coverage to a successful completion record. `.partial`
  files and orphan rows are never committed games. Duplicate identical game
  publication is idempotent; the same identity with changed bytes is corruption.
- The producer seals snapshot manifests at update boundaries. A manifest names
  explicit producer/update/checkpoint filters, an observed publication watermark,
  ordered shard digests/sizes, declared game/deal groups, stable split assignment,
  coverage/failed-attempt references, schema/world and `equal-game` weighting.
  Later games cannot change an earlier manifest. Snapshot creation requires the
  selected shards to be closed, not the entire producer to have finished.
- Use a seeded group-key split fixed for the producer family before capture.
  Later snapshots reuse it; swapped legs and both viewers stay together.
  Validate explicit reserved-deck membership before assigning TLA panels.
  Global group checks reject train/test overlap across snapshots, not just
  duplicate game IDs. A recent snapshot cannot silently move an old test group
  into training. Zero-row games count in coverage but supply no gradient.

Pack the manifest and its selected closed shards into one self-contained
immutable file for transport. That pack is not a second dataset representation:
its manifest is the membership authority and every contained shard is verified.
The canonical JSON pack needs no extraction or producer-supplied paths. Publish through `ArtifactStore` to a verified
private destination, shards/pack bytes before a discoverable manifest reference;
acknowledge only after storage verifies the object. Synchronous bounded
publication at update boundaries is the first implementation. There is no new
background uploader, replay server or unbounded queue. A dropped descriptive
metric cannot erase the durable snapshot. Interrupted upload can resume the
same content key; it cannot create new experiment games or fit attempts.

Etude gives each fit the selected snapshot as a named `Input`, with exact URI,
digest and size. The fitter reads only those bytes. It samples a nonempty train
game uniformly, then a row uniformly within that game; test metrics keep
equal-game and pooled-row summaries distinct. All-history and recent/final
snapshots are separate declared selections. Evaluate producer-shift comparisons
on an independently fixed panel only if compatible data and budget exist.

Keep v1 serialized datasets/checkpoints and their single-policy bindings readable
without rewriting bytes or recomputing their identities. New multi-producer
snapshots use an explicitly versioned binding with a producer set, selection and
weights. Keep one optimizer/report implementation; branch only at artifact
parsing/admission. Do not overload `policy_identity` with a dataset/producer-set
hash. Existing single-policy API calls retain their old meaning; new binding
arguments are explicit and mutually exclusive. A mixed sampler reload checks
its training snapshot/producer set, schema, world and bytes, while reports also
name the evaluation producer set and mark distribution shift.

### Etude owns execution

Adopt the maintained MTG-329 learning-loop entry point after its integration;
add sink configuration there, not to execution.py. Compose one
`experiments/tla_belief_sampler.py` with named Etude training jobs for the tiny
handoff player, snapshot fit(s), frozen admission/collection and TLA fit seeds.
A declaration selects only an already published snapshot identity; later passes
may see another snapshot and declare a separately named fit. Explicit snapshot
selection suffices: no always-on scheduler, inferred final-player equivalence,
shared optimizer or automatic retry is required.

Retain the existing saved-artifact `demo` command and one experiment report.
Replace custom dispatch/worker scaffolding with Etude `TrainingJob`/`Input`/`Run`
and existing artifact storage. Launcher inventories/cost receipts own execution;
producer completion owns shards; manifests own fit membership. Preserve every
scheduled TLA slot, including failed/interrupted/unattempted and zero-row games,
when closing the finite collection report. An ongoing producer does not need a
fake global closure to publish a snapshot.

## Consolidation boundary

The duplicate `sampling_evidence.py` controller, dispatch/worker framework and
its exclusive fixtures are removed. `fit_saved_sampler`, `report_panels` and
`demo` no longer depend on it. Closure/source checks and fatal-prefix evidence
remain in `sampling_collection.py`; immutable game/snapshot validation belongs
to `sampling_snapshot.py`. Old controller receipts remain historical evidence,
not interfaces to restore or a ledger to populate. The deletion is complete;
remaining work is producer integration and connected proof.

MTG-329 owns retiring execution.py/regime infrastructure and its exclusive stage
fixtures (`test_belief_stages.py`); do not repair or independently delete those
from a stale branch. Carry surviving belief assertions onto the maintained
recipe/collector tests at integration. Consolidate any new `belief/collect.py`
and `belief/train.py` entry points with this implementation instead of keeping
parallel fit/capture algorithms. Update the guide's planned custom admission/run
commands to the real Etude jobs when those jobs exist.

Forbidden: recollecting games to simulate reuse; a mutable directory as fit input;
labels or private seeds in features/public output; invented semantic history;
partial/failed games relabeled complete; silent uniform-row fitting; a mixed
producer labeled final-policy; a snapshot selecting the best test result;
a new launcher/ledger; source adoption or capacity changes that rebind frozen
evidence. No Legacy/New training implementations or silent historical fallback.

## Current implementation and recovery boundary

`sampling_publication.py:ProducerPublication` closes the local caller-owned
membership gap. `create_producer` fixes producer/schema/world/split bindings;
`retain_game` seals successful closure before acknowledging membership;
`retain_failure` names evidence already persisted by its owner.
`prepare_snapshot` retains exact pending bytes and destination;
`publish_pending_snapshot` reconciles that content key and retains a verified
reference before returning. The index is independent of learner saves. Local
fixtures cover lost storage/local replies, orphan exclusion, conflicting
redelivery, unchanged A and reopening newer outputs after a stale learner cursor.
They do not restore a lost worker directory or integrate a collector.

### Recover one coherent producer output cut

A snapshot answers which completed games train a fit; a producer output cut
answers which outputs and attempts survive worker loss. They differ because a
snapshot may select only part of history and excludes unfinished games. Keep the
existing snapshot/publication APIs; connect their state to the maintained
SelfPlay/Etude owner rather than add a publication manager or operator lifecycle.

The cut must bind the producer index to every referenced shard/pack, failure
evidence at its existing owner, and recoverable started-attempt identities.
Restore and validate that referenced set before exposing fit references or
starting fresh streams. Its committed frontier must remain discoverable
independently of learner saves. Immutable object verification and local index
acknowledgement are necessary but do not acknowledge recoverable remote outputs.
Fit declarations need both boundaries; a local `verified` reference alone is
insufficient. Missing authoritative state stops recovery; directory scanning
cannot distinguish acknowledged members from orphans.

Bind a bounded allocation of stream/game identities to Etude's attempt before
collection can disappear. Distinguish reserved/unattempted from started where
known. Preserve acknowledged failures and diagnostics. Never infer exact counts
or missing prefixes after machine loss; the lost interval remains unresolved
where its start/outcome was not retained. SelfPlay resumes fresh native streams:
record abandoned started games as interrupted, and give fresh games distinct
attempt/stream identities even if updates or seeds repeat. Do not advance the
learner from an output frontier. Prefix reconstruction and replay suppression
apply only to an adapter that actually restores native games.

Proposed usage remains: enable private export on the maintained player job,
select a producer/behavior range, fit verified and recoverable A while the player
publishes B, and resume through Etude without rebuilding membership manually.
There is no export switch or connected command yet. Saved `demo` is unchanged.

Required recovery counterexamples:

- Loss before commit restores the preceding coherent cut and leaves the lost
  interval explicitly unresolved.
- Loss after an acknowledged commit, including deletion of the worker directory,
  restores that exact index and every referenced byte.
- Restoring an older learner cursor preserves newer A/B references and failures
  without advancing the learner.
- A storage-accepted upload with a lost reply restores its pending identity and
  reconciles the same key before fit discovery.
- Loss before any snapshot still accounts for recoverably started games; snapshot
  retention alone is not producer recovery.

### Integration dependency — reconciled 2026-11-14

Source recheck: MTG-329 remains idle with open PR #500 at
`3288630c991fa135241996153e4c4ee0ca6ec519`; EXP-66 remains at
`c8ff84b3ebdc42d7856ce379c54a784d2a63f6a8`. MTG-329's
`training/loops/self_play.py` saves no native games/RNG and resumes fresh streams.
Its `scratch/plan.md` retains a failed real local Input probe
(`input not given: 'start'`); its final source selection is Etude
`9e8fec1268ed` over 0.4.0 requirements. This checkout still has Etude 0.3.2,
`training/execution.py` and no maintained SelfPlay module. Its cutover is a
prerequisite, not an invitation to copy the loop or wire into the retiring owner.

EXP-66's `local.py:_prepare/_place_inputs` carries and verifies job Inputs and
environment. That contrary source support does not prove installed or remote
Input delivery. Its `carriage.py:publication/recovery_files` delivers ordinary
files by key, then filters recovery against prior output membership. Special
save-pointer recovery applies only to named state.

Retained controlled check: `uv run --no-sync python` imported that source's
`publication`/`recovery_files` with three temporary fixture files — passed.
Order was `games/old.json`, `producer.json`, `snapshots/new.json`; recovery under
preceding membership retained the first two and omitted the new pack. This is a
source/fixture counterexample, not observed remote loss. Ordinary `run.out`
placement can restore an index without its newly referenced pack.

The missing API is at the maintained Etude owner:
`train/tracking.py:Run.save` (lines 477–512) is cadence-dependent, returns
`None`, writes locally and wakes delivery; `TrainingRun.ship` (1203–1208)
leaves launched-job acknowledgement to the courier.
`launch/worker/courier.py:_track` (568–622) tracks acknowledged pointers
internally and publishes membership after the pass, with no producer-facing
committed-cut receipt. Neither recipe call establishes durable acknowledgement
at that courier's destination.

The prerequisite is an explicit bounded commit/restore boundary independent of
learner-save cadence, acknowledging the exact referenced bytes, failure evidence
and reserved/started identities; the acknowledged cut must be discoverable and
validated before fit discovery or fresh stream allocation. No such caller API
is demonstrated in these inspected sources. Adopting the cutover or putting
`producer.json` in a named save alone cannot discharge this requirement. The
counterexamples above remain the acceptance bar when the owner supplies it.
There is no second uploader, SDK stub or publication manager in this design.

The concept review in `scratch/concept-review.html` found no open product
choice: export, select A, fit/reload A, continue to B and resume remain the
interaction. Save cadence and courier acknowledgement belong to the maintained
owner. This dependency does not require another product review.

| Remaining boundary | Required evidence |
| --- | --- |
| Maintained SelfPlay/Etude integration | Adopt the cutover and explicit output commit/restore API; prove lost-directory recovery, stale learner rollback, pending-key reconciliation, failures and distinct fresh-stream identities. |
| Native capture and collector sink | Pre-autoreset both-viewer observations, shared provider-owned positional receipts, built-in transitions and global-slot transport; strict-batch publication, actual behavior segments and enabled/disabled batch/gradient parity. |
| Connected handoff | Compatible shared inventory/costs and private destination; exact remote A/B Input delivery, fit, reload and restart. |
| Original TLA reference | Original-runtime full capture/materialization admission, prospective sizing, actual fits and saved measurements. |

All four remain unproved. Local publication fixtures establish only their stated
data boundaries. Capture never chooses actions or enables failure tolerance;
successful membership follows whole strict-batch success, and export errors stop
before the next optimizer update. USD25 and the interactive-demo stop remain.

## Internal slices and acceptance

`docs/tla-belief-sampler.md` and the linked paragraph in `manabot/README.md`
describe the intended capture/snapshot/fit experience. The saved-artifact `demo`
remains the only concrete experiment CLI. Capture integration, snapshot jobs,
remote handoff and TLA fits remain unfinished. Documentation now distinguishes
verified immutable storage from a recoverable producer output cut.

1. **Finish producer integration.** Passive accumulation, typed producer
   segments, sealed shards, snapshots, equal-game fitting/reload/report admission
   and duplicate-owner removal are implemented. Add native pre-reset opt-in
   transport, the maintained collector sink and Etude retention/restoration of
   the implemented producer publication state.
   Focused fixtures must additionally prove both-viewer
   isolation, terminal autoreset ownership, actual public commitments, both-seat
   and exact-quota segment attribution, sharded ordering, failed-game exclusion,
   zero-row accounting, stable splits, conflicting duplicates, unfinished writes,
   abandoned in-flight accounting and distinct fresh-stream keys after resume,
   remote lost-acknowledgement reconciliation, rollback without erased outputs,
   and fit stability after snapshot B appears. Local publication fixtures already
   cover pending reconciliation and reopening newer outputs after a stale learner
   cursor; the maintained-owner proof must restore those outputs after losing the
   original directory. If an adapter restores native prefixes, additionally prove
   reconstruction without republishing.
   Enabled/disabled capture must preserve batches and player updates. A fixture
   with unequal row counts proves equal-game fitting. No new game loop.
2. **Connected handoff proof, then TLA admission.** Integrate MTG-329/EXP-66
   ownership, verify old/current inventory and exact Input delivery, then run
   a tiny remote producer for two updates, two streams and at most eight games
   (two games/stream/update). Snapshot A after the first update must have usable
   train/validation/test groups; choose the tiny fixture split prospectively,
   keeping independent games as groups. Fit A and reload it while the producer
   proceeds to snapshot B. Show unchanged A identity/fit inputs, B's additional
   producer generation, and restart without duplicate shards. Use retained games
   only if they have the required private labels/history and bindings. Budget
   proof and eight-slot frozen-runtime admission within the existing USD2 setup
   subcap, reducing planned work prospectively if ordinary pace requires it.
   This measures a pipeline, not playing strength.
3. **Original TLA reference.** The unchanged 3,945,456-byte original checkpoint,
   SHA-256 `c95c61aa298528e5c2782430d5e3f90929d3e9b7ac8b1fc45f560ed6ab4bbaf8`,
   remains Small/raw/u1952 from `59718fe34945`; preserve its missing
   `checkpoint_source` and producer export. Its original isolated runtime uses
   v9/card128/permanent96/fact512/event32/action64/first-legal/focus2. The
   existing scalar adapter can produce the shared shard contract there; do not
   require the new vector tap in, or transplant new native bytes into, that
   frozen runtime. Prove full capture/native materialization and serialize/reload
   in admission; earlier import/loader checks did not do so. Then prospectively
   freeze up to 1,024 attempt slots, eight moments/game, 27 sampler-held-out deck
   IDs and seeds 357/358/359. Initial fit allocation is 512 steps, batch32,
   hidden64, lr .001, dropout0; use admission pace to size within remaining cap.
   TLA games are separate from the current-world handoff proof. Incompatibility
   is an explicit dependency, never a silently substituted world/player.
4. **Saved measurement and demo.** Run reports at 16/64 samples, compare joint
   hand NLL (nats), inclusion Brier, ten-bin calibration, conjunction Brier,
   count-support and native materialization validity. Retain equal-game and
   pooled-row metrics, full attempt/omission denominators, same-field/reserved
   panels, whole-deal-group intervals and separate variation over fit seeds.
   Seed357 supplies the demo regardless of score: first test row with nonempty
   public history, otherwise unavailable. Display normalized commitments,
   prior/learned inclusion probabilities and history-zeroed sensitivity; do not
   call that ablation causal evidence. Retain all candidates and observed
   multi-model requirements in the report. Stop for interactive demo review.

### Headless checks at gate

Commands below are acceptance targets after implementation, run once for the
changed paths. Game/fit integration checks run on the admitted remote worker;
local planning performs no collection or fitting. The final implementation maps
any renamed MTG-329 test path explicitly rather than rerunning retired fixtures.

```sh
uv run --extra dev --extra artifacts pytest tests/belief/test_sampling_data.py tests/belief/test_sampling_fit.py tests/belief/test_sampling_report.py tests/training/test_collection.py -q
uv run --extra dev --extra notebook --extra artifacts --extra reports pytest tests/training/test_batch_closure.py tests/model/test_layer_input.py tests/semantic/test_elemental_world.py -q
uv run --extra dev --extra artifacts pytest tests/training/test_recovery.py tests/training/test_game_error_recovery.py -q
uv run --extra dev pytest tests/env/test_observation.py tests/training/test_action_cutoff.py tests/verify/test_native_buffer_capacities.py tests/model/test_record_coverage.py -q
uv run --extra dev --extra artifacts --extra evaluation pytest tests/eval/test_experiment_files.py -q
```

Expected: focused files pass, including the new capture/snapshot/cutover cases;
unchanged actor/encoder semantics and surviving recovery behavior remain covered.
If MTG-329 removed a recovery test with its owner, map surviving invariants to
maintained collector/output tests. SelfPlay recovery checks cover fresh streams,
abandoned attempts and output preservation; exact-prefix checks belong only to
an adapter that restores native games. Do not resurrect the retired executor.
Run changed-file Ruff check/format, `git diff --check`, and
`uv run python scripts/check_loopflow_workflows.py` if graph changes survive.

Native changes require workspace formatting, Clippy and the debug suite on the
remote worker, with `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path
managym/Cargo.toml --profile ci --test-threads 2`; also use
`cargo fmt --manifest-path managym/Cargo.toml --all --check` and
`cargo clippy --manifest-path managym/Cargo.toml --all-targets --all-features -- -D warnings`.
Rebuild/install the matching native extension from the repository root per
AGENTS.md before Python integration. No observation layout, policy ABI or rules
change is intended; if one occurs, the extra current-world checks in AGENTS.md
apply and frozen inputs remain frozen. No individual test may reach 300 seconds.

Target real handoff entry point, after jobs and compatible launch ownership exist:

```sh
uv run --extra artifacts etude launch experiments/tla_belief_sampler.py --job handoff-player --seed 357 --max-usd 2
uv run --extra artifacts etude launch experiments/tla_belief_sampler.py --job handoff-fit-a --seed 357 --max-usd 2
uv run --extra artifacts python experiments/tla_belief_sampler.py demo --artifacts experiments/data/tla-belief-357
```

These are planned interfaces, not claims that today's CLI launches them. Jobs
bind the immutable published A input and prospectively capped work; repeat
passes deduplicate the same full Etude addresses. Expected remote transcript:
A contains only completed first-generation games; fit A and later player work
both complete; B adds later games; reload A retains its original binding; saved
TLA demo/report names its original producer and measured panels. Before launch,
job caps, startup allowances, remaining funds and shared capacity must be known.
`--max-usd` alone is not a persistent cross-pass budget: derive each later pass's
remaining ceiling from existing launcher costs/commitments, and retain job caps
covering the entire startup + execution window. Unknown commitments stop launch.

## Operational boundary and absent states

All prior setup, attempts, fitting, evaluation and teardown share USD25; the USD2
setup subcap is not additional money. Use the launcher's cost number once, not a
second billing reconstruction. Doppler injects needed credentials without
printing them. Check actual private storage access before uploading labels.
No laptop game collection/fitting, artificial load, shared-database repair,
large player retraining, auto-land or live-play promotion.

No completed games means no fit; empty split means unavailable, not zero loss.
Missing/corrupt referenced bytes, schema/world mismatch, unknown native errors
or failed requested export stop with a retained cause. Unsupported count rows
are explicit coverage omissions only. A fit interruption is not a candidate;
Etude owns restart/attempt identity and any acknowledged saved state. No blind
same-seed restart or orphan-candidate adoption. Saved artifacts remain readable
without live launcher access. Unknown writer ownership never authorizes a second
writer. Public reports expose controlled counts and viewer-safe predictions,
not hands, private seeds or replay prefixes.

Wild success is that a completed-game producer becomes useful to another learner
without knowing its schedule, and a stale snapshot is still reproducible while
both move forward. Wild failure is silently training on changing files, mislabeled
weights, survivor-only coverage or dropped exports, then spending the allowance
on orchestration without a sampler. Immutable manifests, behavior segments,
strict publication and the tiny real handoff address those failures directly.

## Alternatives and decisions

- Dedicated final-player-only collection is the first scientific reference,
  but alone cannot demonstrate training-game reuse. Keep it as a producer.
- Reuse ordinary rollout tensors or card-exposure tables: rejected as a complete
  source; they lack both-viewer hand constraints, labels and semantic history.
  Replaying retained prefixes is an optional explicit conversion only when all
  original runtime/producer inputs exist; it is not invented missing evidence.
- Mutable replay directory/service or a second launcher: rejected; neither is
  needed for independent snapshots and both expand the unresolved ownership work.
- Metric-reference-only publication: rejected because the inspected logger can
  drop references. Reuse immutable artifact storage with explicit acknowledgement.
- Temporal history, shared card embeddings, search-guided labels and builder
  reward changes remain follow-ups. Multi-producer data is a declared mixture,
  not a claim of improved prediction or full-game strength.

## Done when

A real bounded remote player exports complete private games, two immutable
snapshots identify its changing behavior, a belief fit consumes A while player
work advances to B, and restart/reload preserves membership and provenance.
The original TLA sampler is trained and reloadable with held-out losses,
calibration, validity, grouped uncertainty and every attempt/omission accounted
for under USD25. Its public saved demo shows the producer→snapshot→sampler chain.
A specific unresolved runtime/launcher dependency is reported as incomplete,
not relabeled experiment completion. Search gains and the Wave's full-game and
human-strength KRs remain unclaimed. This contributes the Wave's reproducible
model/evidence KR without inventing a new metric target (the Task lists none).

Data-boundary check: `uv run --extra dev --extra artifacts pytest tests/belief/test_sampling_data.py tests/belief/test_sampling_report.py tests/belief/test_sampling_fit.py -q -k 'not real_frozen_collection and not count_sampler_rejects and not capture_runtime_restores and not fit_generalizes and not held_out_labels_do_not_change and not foreign_baiting'` — 39 passed, 8 deselected (7.46s). Real native collection and optimizer-fitting cases remain for the admitted remote worker. Fixed-weight persistence/reload checks run without optimization. Changed-file Ruff check/format passed.

Publication check: `uv run --extra dev --extra artifacts pytest tests/belief/test_sampling_data.py -q -k 'producer or snapshot or sealed_publication'` — 11 passed, 19 deselected (2.27s). Covers storage/local lost acknowledgements, orphan/unfinished exclusion, zero-row membership, fixed splits, conflicting redelivery and unchanged A while B is prepared. After adding missing-index refusal, `uv run --extra dev --extra artifacts pytest tests/belief/test_sampling_data.py::test_producer_fixed_splits_and_bindings_are_not_replaced -q` — 1 passed (1.85s). Changed-file Ruff check/format and `git diff --check` passed. These are synthetic filesystem/storage fixtures, with no native collection, optimizer or remote durability claim.

Realignment, 2026-11-14: rechecked publication APIs/fixtures, native autoreset,
maintained SelfPlay and EXP-66 carrier source; reused the retained checks above.
No implementation or experimental acceptance changed. The entire Experiments
memory was read; its directory has no immediate child Waves. No tests, games,
fits, uploads or rentals ran. Validation: `git diff --check` passed; `lf context`
reports memory and scratch below their token and byte targets.
