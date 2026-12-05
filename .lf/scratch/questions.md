# MTG-730 decisions and assumptions

Headless kickoff choices (reversible, recorded for ship-review):

1. **New focused module `managym/src/flow/targeting.rs` (mirroring `flow/modes.rs` and `flow/retarget.rs`).** Placing `TargetAnnouncement`, `TargetStep`, the moved relation/division helpers, and the unified progression in `flow/targeting.rs` keeps `game.rs`, `play.rs`, and `triggers.rs` focused and avoids duplicating any filename across `managym` / `manabot`. Alternative: keep the code inside `play.rs`, which is already 3,296 lines.
2. **Preserve existing `PendingChoice` variants (`ChooseTargets` with cached `legal_targets`, `ActivatedTarget`, `DivideAmount`) and v16 `serde` field layouts.** Custom `serialize_spell` / `serialize_activation` on `TargetAnnouncement` plus `PendingTrigger::serialize` keep state digests (`state_digest`, `search_state`, `conformance`) and v16 `PendingTrigger` / `ActivatedAbilityOnStack` JSON byte-identical without widening or renaming wire keys. Alternative: merge `ChooseTargets` and `ActivatedTarget` into one `PendingChoice` variant, which would alter serialized `PendingChoice` JSON digests mid-targeting.
3. **Unify triggers onto per-clause division (matching spells and activations) and `with_partners` partner lookahead.** All existing divided triggers in the catalog (`hob.gandalf_spark_starter`) have a single clause, and no existing trigger uses `TargetsTogether::ShareCreatureType` or `ShareCardType`, so no existing card's offered choices or benchmark digests change; for a trigger during `DivideAmount`, `PendingTrigger.targets.clause` now names the clause actually being divided (`0`) rather than `clause + 1`, matching `SpellTargeting` and `ActivatedTargeting`. Alternative: keep `next_trigger_division` as a post-loop trigger-only pass.
4. **Leave legacy `PendingChoice::DivideAmongTargets` (`PrintedCharacteristics.division: u8`, `target_shares: Vec<u8>`, used only by `rna.biogenic_upgrade`) untouched.** Changing it would alter offered choices (it prompts even on a single target and uses the `"target_shares"` stage/projection) and is out of scope for unifying target announcement.
5. **Remove unused `<A = Box<ActivatedAbilityDefinition>>` generic parameter from `ActivatedTargeting`.** It existed solely so `activation_targets_available` could borrow `&ActivatedAbilityDefinition` while calling `with_activation_targets`; once `clause_candidates` takes `&TargetAnnouncement` and `&[TargetRequirement]` directly, `ActivatedTargeting` needs no generic parameter.

Concept review (plan pass):

6. **A clause that runs out of candidates below its minimum after a selection asserts and finishes, for every producer.** Today spells and activations finish silently and triggers are dropped. Returning `Impossible` there would reject an action the engine offered, and spells have no rewind path. Alternative for ship-review: return `Impossible` and rewind the announcement (closer to CR 601.2c).
7. **The trigger cursor during division changes from `1` to `0` in serialized state (`hob.gandalf_spark_starter`).** Accepted as the one exception to byte-identical state; the alternative is a serializer that misreports the cursor.
8. **The payable-prefix filter applies to every spell candidate, not only a clause's first.** Treated as inert pending the catalog scan in plan item 1.

Implementation pass:

9. **The spell cast-stage check keeps counting raw partners for Burglar’s Plot.** That adventure requires two nonland permanents sharing a card type. Counting only candidates with a matching partner would remove the historical cast offer on boards with two unrelated card types. The shared candidate reader defers that check to target announcement for spells. Secret Tunnel’s activation still requires a partner up front.
10. **The placing-trigger observation keeps the v11 end-of-clauses marker during division.** For Gandalf, Spark Starter, the serialized state cursor becomes 0. The announcement frame still records clause 0 on each target slot and leaves `active_clause` unset. The placing-trigger frame still reports `active_clause: 1`.
11. **No printed spell combines a multi-target clause with payable-prefix pricing.** The pass scanned `CostsLessIfTargets` and `AdditionalCost::Pay(PaymentCost::AnyOf(...))` across `managym/cards/src`. The four reduced-cost spells (Luminous Rebuke, Uneasy Partings, Magnificent End, Swampsnare Trap) all have one target. The printed alternatives (Feed the Cycle, Silence the Echo, Countersculpt, Stir Up Trouble, Silvergill Adept, Eaten Alive, Deadly Precision, Redirect Lightning) likewise have at most one target per clause, so none reoffers the same clause after a pick.

12. **Use a constructed Fiery Annihilation for division followed by an empty optional clause.** Only Rolling Thunder has a printed spell division in a target clause. Its replay checks the divided spell through native Commands. The constructed spell keeps its printed clause positions for the Scene projection and adds a division budget to its first clause.
13. **Use journaled board edits for printed-card replays.** That starts the fixtures at a bounded first-main decision and retains cold replay authority. Diaochan uses Lightning Bolt's issued priority addresses as object preconditions on its target Commands, since target prompts issue no addresses of their own.

Concept review (built pass):

14. **Item 9 is reversed.** The historical Burglar’s Plot cast offer on a board with no shared card type returns `AgentError("no legal targets")` when stepped. The spell cast-stage check should look for a partner like activations do, removing that offer. Taken without asking: it removes an action that could only fail.

## MTG-730 sync with MTG-652

Keep the target announcement plan and concept review at their working paths.
The block-trigger versions remain in main at `0f43790005`. Keep both sets
of decision notes in this file.

---

# MTG-734 decisions and assumptions

Headless kickoff choices, marked for ship-review in `.lf/scratch/plan.md`:

1. **Retire single-step Study Retry (`study_branch.py`, "Try another line", `self._study_roots`) alongside Study-v1 Evidence.** Play on from here + See its line already deliver persistent multi-step forks via SQLite + `RecordWalker`, and retiring Study Retry removes ~1,100+ additional lines, eliminates per-decision `env.clone_env()` RAM growth, and lets `CanonicalReplayV1` / `replay_index.py` / `replay-index.ts` delete cleanly. Watch games currently have no Play-on-from-here button (can be added later on `played_from` + `RecordWalker`).
2. **Retire unreferenced `POST /api/watch` alongside the 3 legacy Trace/Watch read routes.** Zero `academy/ui/src/` callers (UI uses `/api/watch/setups/{handle}`); retiring it lets the CI route-reachability gate start with an empty allowlist while keeping internal `watch.create_watch()`.
3. **Keep `ChoiceStep` / `CandidateSource` / `ChoiceAnswer` additive in `protocol/experience-v1.schema.json` (`experience.rs`, `experience.py`, `types.ts`) until `0.4.0`, tagged `# compatibility: remove in 0.4.0 (experience-v1 compound choice fields)`.** Deleting all ~1,850L of compound-offer lowering in `decision_surface.rs` is independent of `experience.rs` and ships now; keeping `experience-v1.schema.json` unchanged keeps `0.3.x` patch-clean and preserves `experience_protocol_sha256` and `bolt-target.json`.
4. **Exclude sunsetting `managym/academy/packs/{elemental-world,tla-gw-allies-jeong-vs-ur-lessons}` from MTG-734.** Actively used by `DeckSelector.svelte` and `scripts/release/validate.py`; coordinate with `MTG-388`.
5. **Delete all 4 `protocol/fixtures/advice-*.json` files plus un-run historical `conformance/public_commitment_parity.py` and `scripts/verify-public-commitment-parity`**, leaving frozen receipts under `conformance/public-commitment-parity-w17-{v1,v2}/` untouched.

Plan-stage concept review (`bcf101e1d8`), recommended answers taken headless; each open for ship-review:

6. **Fork order (1a):** retire Study Retry now; watched/imported games and opponent decisions have no fork until "Play on from any recorded decision" (`played_from` with a seat) lands as its own `academy` Task. Alternative 1b: hold the Study Retry deletion until then. This narrows Wave measure 4 for a release — a person should confirm.
7. **Wave goal (2a):** rewrite GOAL.md's "Start from … Study forks, and fixture advice" to name Play on from here, See its line and saved analyses, with this delivery.
8. **Frozen decision keys (3a):** empty `source`/`help`/`choices`/`answers` keys and the `object_candidates` numbering stay untagged frozen spellings of decision schema version 8. Alternative 3b: tag for 0.4.0, forcing a fingerprint/snapshot break then.

Pass 2 took three local choices.

- Checkpoint capture runs before the native step and the rules RNG draw. Only conformance accumulates those engine snapshots. The live session keeps its pending decision clone for previews and grouped Commands.
- Replace the deleted Rust structured-offer test in the parity source manifest with the checkpoint probe. Build the browser unit tests' priority and attack cases from existing board fixtures. The frozen receipts were verified byte for byte.
- A Watch step whose producer has left memory returns HTTP 409 with `watch_stopped`.

Pass 3 keeps only the acting observation, the chosen Command and its
frame metadata in each deliberate step. Retain prompt controls and displayed
deck names with the frame because stops and seat swaps can change them.
Watch keeps the other hand separately for spectator reveal. Compact JSON
separators contribute to the storage reduction without changing JSON values.
An old encoded choice link opens the latest saved position.

The storage comparison held the freshly rebuilt native extension constant.
Both runs played UR Lessons against random GW Allies with deal seed 0, stops
off and human choices from `random.Random(3)` for eight prompts, then a
new `Random(3)` to finish. Read `attempts.trace_json` as UTF-8. The 152-step
game ended with seat 1 winning in both runs. The old and compact unfinished
rows resumed at `42d7eed889127320af762d94dba0edb2ac357fadfd6c266b615a511d475ef03e`.
Reading and reopening left the old JSON untouched. One further Command
produced a compact row with 20 steps.

Pass 4 uses the existing unsupported-message reply for the retired indexed
action. The route check reads full path templates in History and Replay,
including the two preview variants. The WebSocket comparison ran the original
and compact serializers on the same installed engine with fixed game IDs and
time. Play used UR Lessons against random GW Allies with deal seed 0 and auto
pass off. The measurements are the raw UTF-8 sizes of the first observation.

---

# MTG-731 decisions and assumptions

Headless choices, marked for ship-review in `.lf/scratch/plan.md`:

1. **Boundaries on `BatchTargets`, not `AdmittedRows`.** Reads the direction's "resolve once at learner admission" as "once, before learning, in original row order". Alternative: `AdmittedRows.boundaries` (recomputed per admission, hidden field on a published class).
2. **Sibling credit keeps the split** (spans for snapshot ID/seat, boundaries for endpoint/cut) because the Task direction names sibling credit as a consumer. The concept review recommends leaving it wholly on spans; ship-review should decide whether to drop that clause of the direction.
3. **Exact `p` at every categorical cut.** The packed fixture stayed bit-identical. The rectangular fixture changed by up to one ULP at cuts and two ULPs earlier in the same trajectory. Review that propagation with the choice of exact cut targets.
4. **No live-column compaction of `next_obs`**; skip the bootstrap forward only when no cuts exist.
5. **Torch is the sole training backend** (MTG-733, `8dff6fcdab`); MLX untouched.

The compress pass keeps decision 2. Grouping validates snapshot and seat on
the spans and passes root row indexes to scoring. Categorical sibling credit
reads the estimator's endpoint distributions, including for one-row siblings.

Pass 3 uses bounded CPU fixtures and holds the native engine constant for the
paired Python revisions. The layout test aligns decisions explicitly and allows
`1e-7` absolute difference for bootstrap forwards with different batch widths.

## Publication sync

Keep MTG-731's plan, QA and reading order on their active Graph paths. The
incoming MTG-746 versions remain available in main at `0bd39f924b`.
Carry main's decision history forward below.

The model admission test keeps its complete-game fixture and compares total
admitted rows with the critic row count. The retained reset observation is
unused, and the three-epoch PPO check still expects the same admissions.

## Headless ship-review

Kept the built defaults (post-compress sibling credit reading `boundaries`,
exact `p` at categorical cuts) so delivery proceeds without reopening the
design; both choices remain open on `.lf/scratch/ship-review.page.html` as
questions 1 and 2. Filed follow-up Task `cee9b5` in Wave `self-play` (pending
Linear sync via `lf task sync cee9b5`) to publish one layout-agnostic
batch-boundary reader and deprecate `RolloutBatch.bootstrap_indexes()` and
`RolloutBatch.segment_ends()` for `0.4.0`.

# MTG-736 open questions

- **Runtime vocabulary derived from witnesses (concept review 1a, reversible, for ship-review).** Taken: `register_runtime_tokens` serializes per-type `Pattern => value` witnesses; typed lists stay only for names with no live type. Alternative 1b: typed lists plus macro test witnesses.
- **Clear payment object ids at the write (2a).** Taken. Alternative: witness with empty fields and a comment.
- **Unknown tokens stay fatal in release (3a).** Taken; no Task filed.
- **Concept review 2 (reversible, for ship-review).** Taken: deny unused
  bindings/unreachable arms in `witnesses!` (alt: type-qualified patterns);
  `GameEvent` as four plain values (alt: keep one omit shape for all subset
  types); live `Effect` names split out of `register_retained_tokens` (alt:
  leave as built). The split includes the `index` field that
  `Effect::SelectTargetRequirement` still serializes.

- **Register all 7 missing resolving `CostComponent` variants + `Field("exiled")` now (reversible, for review).** Taken: register `Forage`, `ExileFromGraveyard`, `Reveal`, `Tap`, `TapPower`, `AddCounters`, `Source` and `Field("exiled")` alongside `EntryChoice::Number` and `EXECUTION_TEXT` `"cycling"`, so every variant emitted by `CostComponent::resolving` is admitted. Alternative: register only variants currently used on printed `MayPay`/`Ward`/`EntryUnless::Pay` cards.
- **Expose `ManaSpent` and `PlayGrantExtension` as `pub(crate)` for struct-literal exhaustiveness (reversible, for review).** Taken: `pub(crate)` struct + fields so `record_vocabulary::tests` constructs complete literals without `..Default::default()`. Alternative: `#[cfg(test)]` constructor helpers in their defining modules.
- **Keep historical unused `runtime_tokens()` and `EXECUTION_TEXT` entries intact (reversible).** Removing them would require classifying retirements in `token_renames.rs` and checking checkpoint compatibility, which is out of scope for MTG-736.

- The Necrodominance fixture uses the synced engine's draw replacement choice
  between Bard and Eruth to observe the retained number after paying life.
- Resolution payment advances its first component. The projection copies that payment only when it needs to move selected objects into viewer joins.
- The Python workflow needs the locked dev environment and a dev extension. Debug assertions are useful for the policy admission regression, so use the dev build described by the verifier.
- The Python incident fixture uses automatic mana payment and three distinct
  creatures to reach sacrifice through ordinary offers with native
  forced-decision skipping enabled.

- Compression uses the same variant identifier for the exhaustive match and the
  serialized constructor. The earlier pattern/value spelling and runtime
  assertion can go because mismatched variants cannot be expressed.

## MTG-736 sync

Keep the MTG-736 plan, concept review and tour in the shared scratch paths
for the active Graph. The MTG-741 versions remain in main at `cb74d9db5801`.

Keep the MTG-736 QA pages in the shared paths for this Graph as well. The
MTG-706 plan, review and tour and the MTG-726 QA pages remain in main at
`aed6729703`. Keep both sets of engine QA instructions and use main's
checkpoint retirement entries for the replaced permission tokens.

The second publication sync keeps the MTG-736 review pages at their working
paths. The MTG-733 pages remain at `8dff6fcdab`; its decisions are carried below.

The delivery sync onto `879aee0a37` keeps the MTG-736 plan, review and
QA pages, and tour at their working paths. The MTG-683 versions remain in
that commit, and its decisions are carried below. The conformance receipts
come from that commit.

The Scene copy regression checks the actor and critic inputs directly and
keeps the per-head gradient checks and the blank-program control. Comparing
scalar outputs from randomly initialized heads made the test depend on the
size of an incidental projection.

## MTG-736 ship-review (headless)

- Advanced PR #763 to delivery as built (`72df4be79c`, base `8dff6fcdab`; 10
  non-scratch files changed). Every promised behavior holds across concept
  review 3 (`3afb729638`), compression (`61bf2c1d3c`), QA (`e5d358f769`), and
  the final sync (`72df4be79c`).
- Filed zero follow-up Tasks: all five deferred findings (five runtime-only
  `Effect` strings, marker trait for `Projection::field`, fatal unknown tokens,
  historical `register_retained_tokens` keys, skipped-value witnesses / hex-only
  panics) stay dropped.
- Open questions Q1–Q4 remain on `.lf/scratch/ship-review.page.html`:
  (1) witness-derived registration vs. typed string lists,
  (2) viewer-safe payment joins for `TapPower.selected` and
  `RemoveCounters.choosing_from`,
  (3) leaving the five runtime-only `Effect` names as typed strings, and
  (4) keeping all seven resolving `CostComponent` variants registered upfront.
- CI `Engine Budget` (run `47465095750`, job `145499854658`) was still running
  during headless ship-review; static hot-path review confirms zero stepping,
  search, or digest impact (`TokenNames` defaults to zero-sized `()`,
  `register_runtime_tokens` runs once in `LazyLock`, and `Decision::Payment`
  uses `Cow::Borrowed` on observation projection only). Delivery/land remains
  gated on CI completion.

# MTG-683 open questions and assumptions

All three concept-review questions were answered headless with the review's recommendation; each is reversible and marked for `ship-review` in the plan.

- **Q1 → 1a: emit `"finish ability"` plus a `Target::StackAbility` reference from `effect_execution` and Scene.**
  Adds one hashed name (`effect_execution.rs`, `cards/token_renames.rs`). Passed over: no token (1b), where the frame doesn't say which stack row is resolving. If Pass 1 shows the pinned v11 pilot moves, bring the diff to a person (1c) instead of re-recording.

- **Q2 → 2a: keep `MATCH_STATE_HASH_VERSION = 41` and reword its comment.**
  The encoding is byte-identical for every state that never held `resolving_state_trigger`. Passed over: bumping to 42 and re-recording every receipt and fixture.

- **Q3 → 3a: clone the resolving ability first, then measure.**
  Add an abilities-only borrow only if the paired measurement is outside the 10% budget. Removing the spell clone is separate `engine-performance` work. Passed over: borrowing for all three variants.

- **Engine Budget baseline and frozen conformance receipts.** Keep the clone candidate for directed rules coverage. The paired abilities-only borrow ran the same workloads and increased worst-reply time. Bring the worst-reply overage and moved digests to `ship-review`. The pinned v11 pilot passed. See the Pass 1 measurements in the plan.
- **Scene links the choice holder to the ability's stack row.** Read the caller chain for that join so an entry replacement or spell announcement can own the prompt during ability resolution. The stack row retains its separate source link.
- **State-trigger fixtures.** Emperor Crocodile triggers when its controller has no other creatures. The Crocodile and Olivia fixtures substitute scry for the resolving instructions to keep each trigger's identity and condition intact through a choice. The still-true condition should produce a fresh occurrence before priority.
- **Freeze the Academy receipts while realigning spell capture.** The paired run found a later payment-offer change after ward counters Allies at Last. Keep the narrower semantic-kernel receipt and stage the Academy receipts for diagnosis. Pass 3 records the code paths and witnesses.

- **Concept review 2 Q1 → 1a: drop the mana receipt from the retained `SpellLki.copiable` spell.** Reversible; for `ship-review`. Passed over 1b (capture only for copy-capable triggers) and 1c (re-record Academy receipts).
- **Concept review 2 Q2 → 2a: judge the worst-reply overage after the fix from one fresh paired run, with moved games attributed.**
- **Pass 4 receipt comparison.** Review the four suspension checkpoints and the lifetime of the ward copy record. The 174 Academy Commands and their events are identical to the frozen run. The terminal hash still differs because canonical state keeps the ward capture past stack release. Keep the recorded receipts for the review.
- **Pass 4 Engine Budget.** The diagnostic reproduced every reference digest by restoring pre-existing mana retention and removing ward only while it resolved. Decide which departed spell choices future instructions can read before adopting a baseline.

- **Concept review 3 Q1 → 1a: release a departed spell's copy data when the last waiting or stacked trigger naming it leaves, in `remove_stack_ability`/`exile_stack`.** Reversible; for `ship-review`. Passed over 1b (move it onto the trigger now — belongs in MTG-625) and 1c (keep it all game and re-record every receipt).
- **Concept review 3 Q2 → 2a: re-record the frozen Academy authority and parity receipts in this PR once only the four suspended choices and two inventory rows differ, listing them.** Re-recording frozen evidence is for a person at `ship-review`; alternative 2b holds the PR.
- **Concept review 3 Q3 → 3a: adopt a new Engine Budget baseline from one paired run if every moved game is attributed to the base's dead-receipt land splitting.** For `ship-review`; alternative 3b brings the run to a person first.
- **MTG-625 brief:** added the deferred move of retained copy data onto the trigger, with no separate Task.
- **Pass 5 turn ending:** clear retained spell copy data in one sweep after discarding all waiting and stacked triggers. The ward-plus-Teach fixture forks at that point to exercise Sundial of the Infinite.
- **Pass 5 Academy receipt decision:** stage the candidate receipts and hold the frozen pins. Live seat 0 retains the resolving abilities in four decision-memory records, which changes both viewer digests through the terminal checkpoint. The rules witness and Command tape are unchanged outside the planned suspension checkpoints.
- **Pass 5 Engine Budget decision:** keep the current baseline for review. The same-host timings pass, and dropping dead payment origins accounts for step seed 30 and search seed 1. Search seeds 2 and 3 also depend on references to targets in the expired copy records.

## MTG-683 sync

Keep the MTG-683 assumptions first alongside the incoming notes from main.

- Keep this Task's plan, review page and tour on the active scratch paths.
  Main's MTG-726 versions remain at `bb1a42a139`.
- Use main's v42 hash with the resolving ability in canonical stack state.
  Regenerate the active semantic receipt from the merged catalog. Keep
  main's frozen receipts and leave Academy receipt adoption to the Pass 5
  copy-lifetime comparison.

- Sync to `5f44ebdc48` keeps the MTG-683 plan, concept review and tour on
  the active scratch paths. Main retains the HOB 2 versions. Record the
  combined semantic receipt under `hob-2-play-permissions-ability-resolution`
  and keep Academy receipt adoption in Pass 6.

- Sync to `8dff6fcdab` keeps the MTG-683 plan, review pages and tour on the
  active scratch paths. Merge the MTG-733 decisions into this log. The
  incoming changes leave the catalog and conformance inputs intact, so the
  active semantic receipt carries forward.

# MTG-733 questions and decisions made for review

- **Remove `manabot/eval/local.py --backend mlx` and keep MLX strictly behind `eval/agent_loader.py` (made for review, reversible).**
  The task brief flagged this as an open decision. Keeping CPU float32 scalar local eval on MLX would force retaining `configure_cpu_inference`, `seeded_inference` (currently importing `preserve_rng` from deleted `mlx/runtime.py`), `seed`, `PolicyInference`/`CollectionMemory`, scalar sampling (`sample*`, `win_probabilities`, `normalize_logits`), and `backend_name` threading through `eval/{local,evaluation,match}.py`, `sim/{match,native_game}.py`, and `backends/__init__.py` (`local_cpu_backend`). Fast Mac evals run through Metal `eval/agent_loader.py` (`mlx_logits` / `PolicyCache`), while `eval/local.py` already defaults to Torch CPU. Choosing Torch-only for `eval/local.py` makes `MLXActorCritic` and `MLXBackend` strictly single-purpose Metal inference.

- **Keep the three critic parameter groups for checkpoint admission.**
  The value token shapes object attention and therefore action logits.
  `value_head` and `value_readout` retain the saved parameter keys and shapes.
  The forward exposes `evaluate_logits` and skips critic evaluation.

- **Keep `manabot/training/rollout/numerics.py` and `manabot/belief/protocol.py`.**
  `numerics.py` (78L) backs the published `open_collector(..., numerics=...)` contract and fake-scope unit tests without circular Torch imports; `belief/protocol.py` (47L) preserves the Torch-free `manabot/sim/search/` and `manabot/belief/` boundary enforced by `tests/test_package_boundaries.py`.

- **Drop `backend` from `recommended_training_precision` and update the one call in `experiments/tla_aligned_bf16.py:349`.**
  `tests/training/test_tla_trophy_recipe.py:92` invokes `tla_aligned_bf16.settings(...)` at test time, which passed `backend="torch"`. Removing that redundant kwarg leaves all arms, settings, and reports in `tla_aligned_bf16.py` unchanged while keeping `manabot/training/learning.py` free of `TrainingBackend`.

- **Preserve `"execution/backend": "torch"` in `self_play.py` logged rows and run records.**
  Retaining this string key costs one line and keeps historical run-record schemas and `tests/training/test_mini_backend_measurements.py` compatible.

- **Preserve Torch-only continuation and prefetch tests when deleting multi-backend test files.**
  `tests/training/test_cross_backend_continuation.py` contains 3 pure-Torch tests (`test_torch_cuda_sampling_on_cpu`, `test_legacy_torch_save_is_refused`, `test_torch_cpu_safe_stop_matches_uninterrupted`) and is explicitly named in `.github/workflows/manabot-integration.yml` (lines 82 and 93). Move those 3 tests (plus an `"mlx"` domain refusal test) to `tests/training/test_torch_continuation.py` and update `.github/workflows/manabot-integration.yml`. Likewise rescue the 2 Torch prefetch tests from `test_update_backend_protocols.py` and Torch-unique update-edge tests from `test_update_backends.py` before deleting those files.

## From the 2026-12-04 concept review (need a person; recorded for ship-review)

- **PR #736 order (reversible).** Review recommends #736 lands first. #736 is open, not auto-merging. Headless choice: build on `main`, keep only the MLX surface with callers here (`resolve("mlx")`, `load_policy`, `gpu_available`, `clear_allocator_cache`); #736 rebases. Alternative: `lf sync` onto #736 before pass 1.
- **Multi-backend layout retired or paused? (expensive to undo).** The 2026-11-12 direction put Torch/MLX/JAX behind matched packages. This Task removes the seam from training only; the review proposes removing `resolve`'s MLX branch, `MLXBackend`, `test_only_composition_roots_choose_a_backend` and the four local Protocols too. Fence kept until a person answers. Review 4 (`e53ccab7b7`) narrows the question: with MLX training and the training protocols deleted, what is left is ~60 lines (`MLXBackend`, `resolve("mlx")`, its `precision`, two doc blocks) and is cheap to restore; it recommends "retired" and building R4-1 here, then filing R4-4 (remove "backend" from `manabot/`) with PR #736 as dependency. Headless realign kept the fence; this is ship-review's first decision.
- **Scene on Metal.** Write a Scene MLX forward later, or let Metal eval fall to MPS for Scene? Decides whether the unsupported-checkpoint fallback is long-term or a stopgap.

## MTG-733 sync

Keep the MTG-733 review notes and carry forward the MTG-689 additions from
main. Preserve CUDA forward compilation and its eager fallback in the
Torch-only training pass.

Keep the MLX model field allowlist in the evaluation loader alongside the
header check so admission works without Torch or MLX installed. Apply the
same check in the throughput CLI before choosing precision, and in its
managed worker when reporting the selected device.

## From the 2026-12-04 built-branch concept review

- **Captured update stays a Torch tool (made for review, reversible).** `experiments/tla_compile.py` (`v3-parity-rerun`) checks compiled vs eager CUDA on a captured update. Headless choice: keep `torch/capture.py` with `minibatches`, `Targets`, `Settings` moved in; delete the rest of `parity.py`. Alternative: treat the check as a one-time gate, drop the job from the declaration and delete capture (freeze commit `4cd8e2b30fd3` keeps it).
- **PR #736 now conflicts with `main`.** The review now also recommends this Task landing first; #736 rebases.

## Pass A

- The latest sync brought in the credit-assignment fork and probe. The fork
  uses the default Torch learner and the probe uses Torch because it samples
  trajectories and reads critic values. The published report retains the
  original MLX commands and receipts from the measured runs.
- The resolver owns missing-extra diagnostics. MLX uses a plain package
  initializer, and the serving path casts weights when preparing inference.

## From review 3 (branch at 47ed419561)

- **Aligned-bf16 bench arms stay runnable at HEAD (made for review, reversible).** `experiments/tla_aligned_bf16.py` builds its learner in a `patch.object(self_play_module, "Learner", build)` scope that passes `fused_adam`/`compile_forward` and attaches the SDPA receipt; the backend wrappers go. Alternative: pin the bench stage to `19cf5408d24b` and make `train` a plain `self_play` call.
- The local aligned-bf16 CLI smoke explicitly set `workers=1`. Passing the
  serialized smoke config alone kept the full job's four producers, which
  exceeded the smoke's two streams.

## MTG-733 sync with Hobbit and play permissions

Keep the Torch training plan, concept review and tour at their working paths.
The HOB 2 versions remain in main commit `196824659b`. This sync adds the
combined engine catalog and its conformance receipts to the Torch training
and MLX evaluation code.

## MTG-733 Pass C

Remove the projection's int32 slab and memory flag with packed attention.
That path owned their only uses. Rebuild and atomically install the debug
extension through the diff verifier for the Python checks.

## MTG-733 Pass D

Use two held-out deals and four slots for the documented Metal quickstart.
This exercises the two-worker bf16 default and checks all eight replays with a
seeded policy. Use the exact belief fixture schema in the Metal parity test
so the portable checkpoint follows normal save and load admission.

## MTG-733 Pass E

Remove `TorchBackend.rl` with the other unused members. Training uses the
module directly, and the apparent snapshot-test users accessed the Torch
package module. Keep thread and precision configuration in the coverage
CLI so belief and verification share the same policy factory contract.

## MTG-733 compression

Loading an MLX checkpoint prepares its fixed weights and catalog on Metal.
Both the resolver example and the evaluation loader can score immediately.
The resolver itself remains the open ship-review decision. Torch keeps ranked
actor indexes on the host so the selection mask and PPO shuffle share one
source of truth.

## MTG-733 publication

Use the synced `main` as the PR base. Keep the aligned-bf16 benchmark
runnable and preserve its historical report byte for byte. Use the local
CPU, MPS and Metal checks for review. The integration workflow uses CPU
Torch, so the CUDA training and compiled-versus-eager rerun still need a
GPU run.

## MTG-733 Academy CI

Use the History browser proof to cover reopening the remembered game at
`/`. Wait for the server to release the Play socket after leaving the board.
The policy recovery proof still verifies restoration from History after a
server restart and replays the recovered game.

## MTG-733 ship-review (headless)

- Advanced PR #760 to delivery as built (`54c63805a8`, 12,417 net lines removed
  outside scratch). Every promised behavior holds across concept review 5 and
  QA, and zero stale references to deleted files or layouts remain.
- Filed follow-up Task `84ae7f` (`task_84ae7ffc75ef4be7bfa03da152c551f8`,
  `infra` wave, pending Linear sync via `lf task sync 84ae7f`) to remove the
  remaining `resolve` / `TorchBackend` / `MLXBackend` / `Backend` protocol seam
  (R4-4 + R4-1) once PR #736 lands.
- Open questions Q1–Q5 remain on `.lf/scratch/ship-review.page.html`:
  (1) retiring the remaining backend seam in `84ae7f` vs taking R4-1 now vs
  keeping it paused, (2) landing PR #760 before PR #736, (3) keeping
  `torch/capture.py` rerunnable, (4) whether Scene on Metal needs an MLX
  forward later, and (5) keeping `experiments/tla_aligned_bf16.py` runnable at
  `HEAD` via `bench_learner`. Close obsolete unstarted `MTG-562` once PR #760
  merges.

# MTG-725 open questions

- **`MEDIUM` cap sizing (reversible).** Taken: `44 h / $6.00 / 8` (exact 2× of
  `22 h / $3.00 / 4`). Alternative: `40 h / $5.50 / 6`.
- **Equal-updates endpoint against shorter frozen cohorts (reversible).** Taken:
  `equal_update_target` reads the highest shared update (`u400` / `u2000`).
  Alternative: mark equal-updates missing when the control ends early.
- **Keep `tla-v3` for the 4,000-step schedule (hard to undo once `tla-v3`
  control pins exist).** Taken: keep the version, dated ledger amendment.
  Alternative: bump to `tla-v4`. For `ship-review`. Note: MTG-655's 2,000-step
  TLA+FDN champion is also titled `tla-v3` but never used the standing `settings()`.
- **Equal-time endpoint release (changes a documented rule for future trials).**
  Taken: read once the candidate is past the control end. Alternative: wait for
  run end (~13 h later on L4). For `ship-review`.

- **`tla-v3` cohort owner (outward).** Recommended: steer MTG-662 to also pin
  the `tla-v3` `MEDIUM` cohort. Alternative: a separate Task. For `ship-review`.

- The evaluator uses Etude’s saved checkpoint order for the last save at each
  update, including saves on a continuation.
- Draft publication uses `gh pr create --draft` with the installed Loopflow
  version. Its `lf publish` command marks PRs ready.

# MTG-671 open questions

- **CR 601.2g/h payment order (needs a person).** The engine offers one interleaved
  payment decision and withholds a delve exile until a graveyard-reading mana ability
  is tapped. Following the rules' order (activate mana abilities, then pay) would remove
  delve-vs-mana coupling but changes the payment action space, replay digests and
  Academy's payment panel. Taken: leave as is (2a). Alternative: file a Task to study it.
- **One read set vs. direct/characteristic split (reversible).** Taken: one read set;
  Teval + Theorix runs a ≤ generic+1 state coupled search. Revisit if `bench_steps` shows it.

- The shared read slice uses a graveyard-and-exile revision so an exile-only
  zone move refreshes a layer that counts exiled cards.
- The catalog guard checks registered definitions and their inset spells.
  Catalog registration supplies the back faces, meld results, tokens and emblems.
- The ten-Forest regression treats 155 visited states as an upper bound so a
  cheaper search can pass. Its payable and unpayable controls cover legality.
- The classifier returns `None` for settled statics. A retained static may
  have an empty read set, so the catalog guard still checks it.

## MTG-685 sync

Main retains the shared scratch paths for MTG-671. The MTG-685 plan and tour
are archived in `.lf/scratch/mtg-685-review` alongside its earlier reviews.

## MTG-716 sync

Consign uses the composable target clause from main. Its ability branch adds
an optional kind restriction, so clauses that accept either ability kind keep
their existing serialized form.

## MTG-703 sync

The Academy fixtures use main's recorded commands, which match the Hobbit
branch's commands. The combined catalog gets new conformance receipts under
`hob-batch-1-target-clauses`. The main-side receipts remain as frozen evidence.

## MTG-716 and MTG-703 sync

Mind Twist selects X cards from the targeted hand and discards them as a
batch through the random selection path used by Curse-Marring Demon and
Getaway Barrel. The Academy openings retain main's Commands, which match
the FRA branch's Commands. The active receipts use the combined catalog.
The FRA review notes are archived in `.lf/scratch/mtg-716-review`.

## MTG-706 assumptions (reversible)

- The sync at `76532034d` keeps the HOB 2 plan in the shared scratch path. The MTG-725 plan is recorded in that main commit.
- **Recruit composed as a catalog helper (no dedicated `Effect::Recruit`).** Zero HOB cards trigger on or replace "recruit" as a keyword action, and `Decision::Discard` already populates `frame.this_way` through `discard_batch(EventBinding::ThisWay, ...)`. Taken: compose `recruit()` in `managym/cards/src/hob.rs`; promote to an engine variant only if a future card references recruit events.
- **Unifying `Effect::AttachSourceTo` -> `Effect::Attach` (M5).** Taken: unify into `Effect::Attach { attachment, what }` (defaulting `attachment` to `ObjectSelector::This` with `skip_serializing_if`) and map `Effect::AttachSourceTo` -> `Effect::Attach` in `managym/src/cards/token_renames.rs`. Reversible fallback: keep the variant name `AttachSourceTo` and add optional `attachment` if any frozen pilot asserts the literal name without `token_renames.rs` resolution.
- **`Dwarven Shortsword` + token doubling.** Taken: follow `CreateTokens("token.dwarf_2_2_r", 1)` with `SelectCards` from `CreatedThisWay` (`min: 1, max: 1`) -> `Attach(This, Selected)`, which skips trivially for 1 Dwarf under `skip_trivial` and offers a complete choice when Bard creates 2 Dwarves.
- **`token.bird_soldier_4_4_w_flying` color.** Scryfall's THOB token JSON (`9ed2d2f3-e1b0-41e0-a29d-31624e5e9004`) currently has `colors: []`, while `The Eagles Are Coming!` Oracle text explicitly specifies "4/4 white Bird Soldier creature token with flying". Taken: set `Colors::from_iter([Color::White])` per Oracle text.

## MTG-582 sync

The Academy openings use main's recorded Commands, which match the VOW branch's
Commands. The Hobbit and VOW receipts use the suffix `hob-batch-1-vow-commons`.
The branch keeps its VOW plan and tour in `scratch/`.

The MTG-582 compress pass keeps the existing JSON shapes for searches and
library looks. It uses the Serde attributes on each selection domain. The
VOW reading order and handoff record stay with its plan under `scratch/`.

The FRA sync uses the shared benchmark advance helper and keeps both catalog
fixtures' entries. The refreshed receipts use the suffix
`fra-special-guests-hob-batch-1-vow-commons`.

## MTG-706 sync with VOW

The combined effect catalog has 104 variants. Bramble Armor uses the
shared attachment effect, and zone movement keeps both resumable draws
and library placement. The VOW receipts carry forward. The HOB 2 plan
refreshes combined-catalog evidence in Slice 6.

Tarmogoyf landed on main in `4433cd324`. MTG-706 covers the 41 HOB cards.

## MTG-706 slice 6 (reversible)

- Receipt suffix `hob-2-scoped-results` names the active combined catalog.
  The earlier suffixes kept growing (`fra-special-guests-hob-batch-1-vow-commons`).
- The local venv got the locked `dev` extra through
  `uv sync --extra dev --inexact --no-install-workspace`, so the editable
  engine and its installed release extension stayed in place.

## MTG-706 concept review (pass 7, reversible)

- **`equipped` representations.** Taken: cut the departed field, and the in-layer path too if the MTG-671 catalog guard would refuse an under-read static. Alternative: keep the in-layer path as an untested guard. For `ship-review`.
- **Spell division unification.** Taken: deferred as a Task to file. Alternative: wait for a second card that needs the spell-only shape.

## MTG-726 decisions after concept review 1 (reversible, taken headless)

- **Q1 → 1a:** `StaticAbility::Flashback` / `Disturb` stay as authored keywords
  expanding to a permission via `play_permission()`. Alternative: delete them
  and have authors write the permission (kickoff plan).
- **Q2 → 2b:** `CastWindow.free: bool` stays; fold to `cost: PlayCost` when a
  resolution-time cast first needs another cost.
- `play_route_code` fallbacks for new shapes: graveyard static → 7, exile
  static → 12, rather than appending codes 13+ (observed column).
- `MaxHandSize::Unlimited` absorbs both no-maximum variants.

## MTG-726 linked-exile query

- The shared query returns distinct `CardTypes` for the exact linked exile
  appearances. The predicate tests for a match and the discount counts the
  intersection. The linked-name predicate reads names through the same exile
  iterator.

## MTG-726 decisions after concept review 2 (reversible, taken headless)

- Combined offers: one offer per distinct resolved cast among unlimited/SelfCard
  routes, first admitting source named. Passed over: a fifth
  `PlayRoute::Unlimited(scope)` and splitting `PlayTerms` into admission/cast.
- Granted flashback = `LeaveStack::Exile` via `PlayTerms::flashback(cost)`.
  Passed over: `keyword` on `Effect::GrantPlay` (Option B).

## MTG-726 Pass 1 decisions

- Retain the priced obligations in the existing payment and carry stack
  departure and turn-limit use in the announced cast. Payment can remove the
  permission source without looking the terms up again.
- Compare timing, alternative-cost availability and waterbend along with the
  resolved cost, additional costs, spending and stack departure. This keeps
  routes that happen to have the same price but allow different casts.
- Forge's [MayPlay application](https://github.com/Card-Forge/forge/blob/master/forge-game/src/main/java/forge/game/staticability/StaticAbilityContinuous.java)
  passes the approving static to the card. XMage's [asThough query](https://github.com/magefree/mage/blob/master/Mage/src/main/java/mage/abilities/effects/ContinuousEffects.java)
  collects approving abilities. These paths preserve source identity and do
  not establish a precedent for merging equal offers.

## MTG-597 assumptions and choices

Settled choices and their alternatives live in the plan's "Choices taken
headless". Open for ship-review:

- **Scope widening (premise question).** Standard-set judgment (~2,840 unbuilt
  identities) moves into `review.jsonl` and the November ledgers freeze, which
  changes `card-implement.md` and `card-batch.md`. Taken because one record per
  idea; the roadmap did not say either way.
- **CLI name** `scripts/cards/coverage.py report|refresh` is cheap now and
  awkward later.

## MTG-597 implementation choices

- Kept defect-only rows for admitted cards and authored-set reports such as
  `report --set lea`. Authored sets can report test gaps using the native
  catalog. Target lists supply the membership for `--missing`.
- Kept `targets.tsv` as the work order and `--cube <list>=<path>` for cube
  imports. Sheet rows follow their hosts from the shared sheet inventory.
- Added `report --members` for per-identity audit evidence, including the
  complete paper Arena list when bulk data is supplied. `--missing` prints
  Oracle IDs so authors can find the exact review row.
- The frozen VOW ledger only covers the 41-card batch now admitted, and the
  November snapshot has no TRK ledger. Used the available cube and Standard
  reviews when they overlap. Kept blank cohort fields for the 329 unbuilt
  identities where the retained sources supplied no judgment.
- When two ledgers reviewed the same identity, the earlier target supplies
  the cohort. Kept each distinct obligation and uncertainty and ordered
  dependencies with the earlier target's entries first.
- Card authors record cross-Task blockers in the batch plan. The review row
  keeps rules judgment, and its `defects` field tracks known card bugs.
- **Sheet rows leave `targets.tsv` (revises the earlier done-when).** Concept
  review 2 recommended 19 hand-written rows with sheets derived from
  `SHEETS`, and committed membership in both report modes. Taken (1a, 2a,
  3a); alternatives in the plan's "Choices taken headless".
- **Bulk snapshot older than committed membership.** Show `dates unavailable`
  for the affected New and Reprinted cells and keep the committed identity
  counts. Refresh alone resolves the pinned sheet printing IDs.
- **Adjacent products → direct card check (revises done-when).** Concept
  review 3 recommended asking "which new Standard-legal cards are in no
  Standard list" over the bulk file and deleting `ADJACENT` and its table
  (1a). Taken for Pass 4; alternatives 1b (keep both) and 1c (as built) in
  the plan's "Choices taken headless".
- **Banned booster cards are Stage 1 work (concept review 4, 1a/2a).**
  Taken: commit `<set>-boosters.tsv` so a set closes for Limited; Vivi
  Ornitier and Cori-Steel Cutter move from Gaelaria to FIN/TDM. Alternative:
  keep bulk-only (1b) or as built (1c/2b). Roadmap silent; for ship-review.
- When the flags are unpopulated, both report modes show the committed host
  count with the unpopulated marker. A refresh drops a generated booster list
  if the supplied snapshot no longer flags its host.
- The set's `--missing` output prints shared set and main-booster cards once.
  Selecting the booster list directly still shows all its missing cards.
- The Standard gap groups each identity under its first paper set. Same-day
  printings use the first set code alphabetically. The cutoff uses Standard
  targets present in the supplied snapshot. With no target dates, the check
  has no cutoff and emits no gap lines.
- **Stale planning rows (concept review 5, 1a).** Taken: removed the seven
  rows for cards main built after the conversion; rerun `report` after the last
  sync before landing. Alternative 1b: leave them for the next VOW Task.

## MTG-726 sync

The active plan, concept review and tour stay with MTG-726. The MTG-725
versions are in their main commit. The VOW catalog and behavior tests keep
the incoming additions alongside the permission definitions and regression.

## MTG-726 Pass 2 decisions

- Hand-size adjustments add before clamping at zero. This preserves the
  previous result of `7 - 9 + 3 = 1` and the plan's net-adjustment rule.
- The v11 `no_maximum_hand_size` flag still requires a resolved unlimited
  effect and an unlimited effective maximum. Printed abilities remain in the
  card program, as the existing static hand-count witness expects.

## MTG-726 Pass 3 decisions

- Shared play scopes and linked-exile terms retire the old combined program
  tokens. Like-for-like duration and mana-value names carry their learned
  vectors forward. The numeric hand-size modifier supplies the vector for
  `MaxHandSize` in both the program and the effect-name table.
- Canonical match-state hash version 42 covers the new permission and
  announcement serialization. The new receipts use the `play-permissions`
  suffix.
- The pinned pilot replayed before recording. The declared vocabulary update
  changes only the recording's reason and revision.

## MTG-726 Pass 4 decisions

- The permission-heavy run uses 100 seeds and one basic land of each color
  after the opening decisions, so expensive permission sources enter play.
  All 12 route codes occurred in the resulting offers.
- Keep the exact label comparison to the original base. Use the synced
  base as a second control to attribute label changes from the VOW sync.

## MTG-726 decisions after concept review 3 (reversible, taken headless)

- **Q1 → 1a:** add `PlayCost::OwnManaCost` and `is_alternative()`; the four
  granted-flashback cards author it and legality stops reading `LeaveStack::Exile`
  for "is this an alternative cost". Passed over: keep the departure inference
  until jump-start lands. Adds one program token inside the declared pilot break.
- **Q2 → 2a:** resolve each route's permission once per offer in this Task
  (`Arc<StaticPlay>`, scope-only accessor). Passed over: only if CI's Engine
  Budget fails.

## MTG-597 compression

A selected authored set includes linked defects for its eligible definitions,
including cards outside the visible membership lists. This follows the same
selection rule as its untested-card and leftover-review problems.

## MTG-597 draft publication

- The installed `lf` lacks `lf pr publish` and its `lf publish` creates ready
  PRs. Use `gh pr create --draft` after `lf sync`.
- The final verifier passed 22 Rust catalog tests and 247 Python tests. The
  December 4 snapshot reproduced all 42 lists and showed zero new Standard
  identities outside the targets. Reconciliation found all 517 FDN ledger
  identities admitted and all obligations retained for the 121 unbuilt HOB
  entries. Each live set list omits the five basic lands in its ledger.

## MTG-706 sync with the coverage audit

The shared plan, concept review and tour describe HOB 2. The coverage audit's
versions are in main commit `8936514ea`. The November HOB ledger stays frozen at
that revision. The live audit removes the 36 HOB 2 judgments backed by directed
tests and keeps the five that still need them. The old ledger cites a
Goblin-town Flunkies test for Down, Down to Goblin-town, so that Saga's
obligation remains open.

## MTG-706 performance comparison

Use the Task's synchronized merge base `8936514ea0` for the budget comparison.
The earlier revision at the top of the plan dates the card audit. For the two
trigger-order searches, include size 12 because their size-4 rollouts can
finish choosing the trigger order within the four-step horizon.

For HOB CPU sampling, use the size-16 boards, three replies and a
16-world, four-rollout search so the short checkpoints yield samples.
Keep the four-step horizon. The four-world stock replies remain the
instruction and digest comparison.

## MTG-689 sync

Main's VOW notes keep their paths. The CUDA compile plan, questions and tour
are archived in `mtg-689-review/`. CUDA compilation applies to v11 policies.
The benchmark pins the measured 2,000-update schedule while the standing TLA
recipe adopts 4,000 updates.
This sync target predates PR #736. The later landing of PR #736 or #738
owns enabling compile in `load_evaluator` and recording it in
`InferenceExecution`.

The installed Academy smoke test reproduced HTTP 500 with FastAPI 0.165.1
and OpenTelemetry 1.46. Disable FastAPI's OpenTelemetry log integration in
Academy while keeping the existing local logging and supported dependency range.

For the HOB draw queue, keep each owed draw in player order. A FIFO queue
preserves the existing serialized sequence and lets each completed batch
hand the remaining draws directly to its successor.

## MTG-706 draft publication

Use `gh pr create --draft` after `lf sync`. The installed Loopflow publisher
creates ready PRs and the older `lf pr publish` promotes drafts.

## MTG-706 ship-review (headless)

- Advanced to delivery as built (PR #757). Filed follow-up Task `733c11`
  (`task_733c11bb70094bb0a28e1c5104824783`, `engine` wave, pending Linear sync
  via `lf task sync 733c11`) to retire `PrintedCharacteristics.division` and
  `target_shares`.
- Open questions Q1–Q3 remain on `.lf/scratch/ship-review.page.html`:
  (1) keeping the in-layer `CardPredicate.equipped` guard,
  (2) Dáin Ironfoot + Bard using one reflexive trigger per CR 603.12, and
  (3) leaving the five untested composing HOB 2 cards tracked in `review.jsonl`
  for `MTG-727`.

## MTG-726 sync with MTG-597

The shared plan, concept review and tour describe MTG-726. The MTG-597
versions are in main commit `8936514ea`. This sync brings in the coverage
audit and its review records without changing the engine catalog or
conformance receipts.

## MTG-726 Pass 5 decisions

- The permission board adds Omnipresence beside Omniscience and Iroh beside
  printed flashback so it exercises equal offers in hand and graveyard. It
  also keeps Vizier's library-top play and Muldrotha's per-type offers.
- `OwnManaCost` has no predecessor token. The four updated definitions move
  the catalog digest within the declared pilot vocabulary change. The active
  Academy and conformance receipts replay against that catalog.

## Concept review 4 (realign pass 3)

- Finding 1 (carry one resolved permission view through pricing): took 1a,
  leave it until the first non-mana `PlayCost`. Alternative 1b collapses the
  four wrapper pairs now at the cost of a lifetime through payment, preview,
  Scene and observation. Recorded under the plan's Deferred findings for
  ship-review.

## MTG-726 compression

Keep the selected priority cast as the value passed to preview and target
selection. A resolving instruction already owns a `CastOffer` and can build
its choices directly. This removes `CastAuthority` without carrying a
borrowed permission through payment.

## MTG-726 draft publication

Use GitHub's draft option after `lf sync`. The installed app's `lf publish`
publishes ready PRs, and the older `lf pr publish` also marks drafts ready.

## MTG-726 Engine Budget repair

Keep the 10% budget and its reference. In run 47415530426 at `c413de4720`,
all four digests matched. The worst reply was 1.514 s against a 1.510 s
limit. Both candidate samples used more process CPU time than either
reference sample. Reuse the priority scan's evaluated play rules and check
the selected face once across its routes.

All 20 directed debug tests passed. The local release search run matched
all three full score digests, 22,784 simulations and zero caps against the
reference and the failed CI run. On the M4 Max a single run of the fix retired
656,998,760,765 instructions against 647,709,560,817 for the budget reference
(+1.43%). The same-runner CI comparison decides the timing gate.

## MTG-677 sync

CUDA v11 compilation stays scoped to registered checkpoint evaluation. Academy
and sweep forwards keep the eager execution measured in the search report.
Main's QA page keeps its path. The search QA source moves to
`scratch/search-sweep-qa.page.html` beside its screenshots.

Keep both vector readers during the credit-assignment sync. Search reads
terminal winners through `winner_indices`, and credit assignment reads live
decision counters through `_acting_player_clocks`.

Keep main's shared inference placement and Academy search on MLX. Search
needs the frozen critic and host input preparation. Regular evaluation still
calls the logits-only forward. The model-field admission check now lives in
shared inference so both registered evaluation and Academy use it.

## MTG-706 integration repair

Use six fixed card programs ending around the GRU's 64-step boundaries for
gradient parity. The live catalog binding has its own test. The former
full-catalog width-64 case took 54.98 seconds locally and hit CI's five-minute
limit in backward on `e294a60cff`.

## MTG-741 assumptions and choices

- **`WHOLE_SET_BOOSTERS = {"fra"}` in `scripts/cards/limited_sheets.py::main_booster`, no promo clause (concept review 1a, taken headless; for ship-review).** Passed over: the planned `UNFLAGGED_BOOSTER_SETS` with a `not promo` clause, whose name collides with "unflagged means no index" and whose clause selects nothing.
- **Per-sheet `indexed_in_boosters` switch (concept review 2a, taken headless).** File a separate Task to delete it; folding it in (2b) would change `dft`/`tdm`/`eoe`/`ecl`/`spm` pools, outside this Task.
- **Select `fra-spg` by `released_at="2026-10-02"` with no new JSONL fixture (reversible, for ship-review).** `set:spg` + `released_at == "2026-10-02"` uniquely matches all 10 FRA Play Booster Special Guests (CN 159–168) on Scryfall and already backs `.lf/wave/coverage/targets/fra-spg.tsv`. Passed over: adding a duplicate `managym/cards/tests/fixtures/fra-spg-bonus-sheet.jsonl`.
- Scope the printing refresh to the FRA memberships. The December 4 snapshot
  adds 28 unrelated memberships and changes reprint metadata under both
  generator versions. Keep those changes for a separate catalog refresh.
- The Rust catalog test checks exact FRA membership. The Python test uses
  the public format to count 295 cards, admit a pool-backed deck containing
  Ajani Resolute and Necrodominance, and reject Force of Negation.
- Headless ship-review kept `WHOLE_SET_BOOSTERS = {"fra"}`, the `2026-10-02`
  release-date selector for `fra-spg`, and the FRA-scoped `boosters.tsv` diff
  unchanged, left `LimitedSheet.indexed_in_boosters` removal and the 28-row
  Scryfall snapshot drift with MTG-729 (no duplicate Task filed), and advanced
  to delivery; Questions 1–2 remain open in the review page at `cb74d9db58`.

## MTG-706 sync with FRA boosters

The shared plan, concept review, ship review and tour stay with HOB 2. The
FRA versions remain in main commit `cb74d9db58`. FRA booster membership
lives outside card definition digests, so the existing HOB 2 receipts apply.

## MTG-726 sync with MTG-741

Keep the MTG-726 plan, concept review, QA pages and tour at their working
paths. The FRA versions are in main commit `cb74d9db58`, along with the
Limited booster index. Booster membership is printing metadata outside the
card definition digests.

## MTG-705 sync

- Keep main's play-permission representation alongside HOB's equip pricing
  and chosen-sacrifice state. The Great Goblin uses the new
  `PlayDuration::ThroughYourNextTurn` spelling for its existing exile window.

## MTG-683 concept review 4

- **Q1 → 1a (headless, for `ship-review`):** re-record the frozen Academy authority and parity receipts in this PR against the three-part list (4 suspended choices, 2 inventory rows, 4 decision-memory records 23/27/32/39 naming the resolving ability). Passed over 1b (filter the resolving object out of decision memory) and 1c (hold the PR).
- **Q2 → 2a (headless, for `ship-review`):** adopt this PR's own Engine Budget CI run as the reference with the reason "expired spell copy records no longer distinguish their payments and targets". Passed over 2b (bring the CI comparison to a person first).
- **Pass 6 receipt recording.** Reuse the active Academy receipt paths and
  regenerate from the synced catalog. The older staged receipts supply the
  expected changes, and the frozen receipts at `5f44ebdc48` supply the control
  with the same catalog identities.

## MTG-706 sync with play permissions

Keep the HOB 2 plan, concept review and tour at their shared paths. The
MTG-726 versions are in main commit `bb1a42a139`. Eruth retains its draw
replacement behavior and uses the shared `PlayDuration`. Record the combined
catalog under `hob-2-play-permissions` using the incoming hash contract,
preserve main's receipts, and remove the superseded HOB-only receipts.

## MTG-705 sync with HOB 2

Keep the HOB 2 review files at their shared paths and the MTG-705 plan in
`scratch/plan.md`. Both batches use main's existing red Dwarf token. HOB 2's
death abilities use the shared single-permanent trigger. The coverage review
ledger retains both batches' removals.

## MTG-696 evaluator recovery

The Mini reboot cleared the launch checkout in /tmp. Resume the original deal
schedule from the clean launch commit in ~/src/manabot-mtg696-eval on mini-heart,
using one Metal worker and the existing Etude records in R2. The retained Mini
track directory and R2 still contain the pre-reboot results.

The first resumed worker peaked at 10.4 GiB while a second experiment used
10.4 GiB on the 16 GiB Mini. Etude saved the pass on SIGTERM. Limit reusable
MLX buffers in this experiment's Metal worker to 128 MiB for the remaining
deals. The allocator setting lives in the evaluation venv, outside the tracked source.

Use Etude’s latest completed record per deal for the reported score. Preserve
the original and later scores together for the 216 two-epoch endpoint deals
repeated before abandoned local records were recovered (Etude Task a3689f).

- Headless experiment-review (2026-12-04, pass 1) advanced MTG-696 without a
  human reply. The report answers its question in plain words up front, is
  labeled exploratory (one seed, shared L40S), and keeps the incumbent
  (1 epoch, baseline rate) on the evidence. Ledger rows 85–87 mark two epochs
  as inconclusive and four epochs and 3×–4× rates as rejected. Jack Heart has
  not reviewed this. Ship-review should check whether "rejected" is too strong
  for the one-seed 4× arm, which stopped at u107 after an OOM.

## MTG-705 card performance

Used the synchronized merge base for the branch comparison. The Elrond/Bee
board pays for Black Sun's Zenith with all N Elves and resolves the same spell
as the wipe. The six board receipts are in the HOB 3 plan at `scratch/plan.md`.

For MTG-705 engine measurement, reuse the same-host card-perf runs. The
engine and both CI example sources at `a46e359423` match `ca334c26fd`.
Use the HOB-free curated matchup for rule-omission controls in a temporary
source archive. The six HOB boards always use the full rules.

## MTG-698 sync

Keep the MTG-698 review files in `scratch/`. Append the Scene result after
main's new ledger rows, preserving the existing row order.

## MTG-705 sync with Scene card frames

Keep the HOB 3 plan and tour at their current paths for the coverage graph.
Both Tasks' working notes are in `scratch/questions.md`. The Scene plan
and tour are in main commit `31a2adc5c3`.

## MTG-705 attack-tax measurement

Use the synced pass-start commit `debd471ead` as the paired control. It
includes changes to layer reads and decisions since the profile at
`a46e359423`. Keep the earlier control as a check on attribution.

## MTG-705 selected mana payment

Use `beb37599ef` as the Bolg control. Its engine and default benchmarks match
the measured `0cc244f6fa` candidate, so reuse that candidate's curated
readings. For the Bolg board, compare the ordered actions, each fork's
successor and the search scores directly. The stock digest includes every
payment query and therefore changes when execution skips the other Goblins.

## MTG-705 sync with Torch-only training

Keep the HOB 3 concept review at `.lf/scratch/concept-review.page.html` for
this Task. The MTG-733 review remains in main commit `8dff6fcdab`. The HOB 3
plan is in `scratch/plan.md`.

## MTG-705 equip measurement

Use the synced pass start `a127fdac40` as the control for both equipment
boards and the default release benchmarks. Compare each offered Cutlass,
each ordered target and each available payment mode through resolution on
a separate fork of the priority position.

## MTG-705 performance review

Use the current merge base `8dff6fcdab` for the cost of the whole HOB branch
and `a127fdac40` for the isolated equip change. The 51 HOB checkpoint
observations can be compared across the equip change. Those cards and
checkpoints first exist on the HOB branch.
## MTG-707 slice 1 (reversible)

- **Inherited once-each-turn usage stays index-keyed.** `Permanent::activated_this_turn` and `spent_abilities` index the effective activated list, so a graveyard Elf leaving can shift a later donor's limited ability onto an earlier index. Taken: leave it (pre-existing for every grant, no HOB card has a limited Elf activation). Alternative: key acquired usage by `(GrantKey, donor_ability_index)`.
- **Acquired-link pruning point.** Taken: `stabilize_before_priority` after `release_resolved_forms`, skipping boards with no live acquired link. Alternative: prune inside every layer rebuild.

## Slice 3 (MTG-707)

- `pay_life` is a new cast-permission term on every observation surface rather than encoding life in `cost`; the mana `cost` shows `{0}` beside it. Reversible if review prefers a structured cost.
- `CounterUnlessPays` moved to `exile_if` with `Counter` so one vocabulary names countered-spell exile; Syncopate keeps `Some(CardPredicate::default())`.
- Gift is delivered only for instant/sorcery resolution; permanent-spell gifts wait for a card that needs them.

## Slice 4 choices

- `Effect::Move.attach_to` became an explicit `AttachHost { Player, Permanent }` rather than an untagged enum, so its serialization names which kind of host it is. Radiant Grace's learning program gains one wrapper token; no token is retired.
- `ExchangeControl` records each side with its own timestamp (two `record_continuous` calls) rather than adding a shared-timestamp path; the records affect different objects.
- Thorin's "when one or more Equipment become attached this way" is `if_you_do` over the attachments `Attach` binds as `Moved`; Vow to Erebor's choice may pick an Equipment already on the Dwarf (a legal choice that does nothing).

## Slice 5 choices

- Conditional player rules (`ControllerHas.condition`) and flash permissions are asked live at read time rather than evaluated while building the LayerBoard, matching "runtime conditions are evaluated by consumers". Reversible if a hot path shows up in Engine Budget.
- `TriggersAdditionalTime` takes a bare `StaticScope` (no condition) until a card needs one.
- Restriction `unless` conditions now get the source object (needed for "two or more other Wolves"); The Lion-Turtle's sourceless condition reads the same.

## Slice 6 choices

- The Notary Hobbits' "if they're not a token" is `Condition::SourceMatches(nontoken)` as an intervening if; the token copies' own entries create nothing.
- `verify_plan.py` ran on the default merge base (31a2adc5c3) rather than `196824659b`, which would include main's merged Scene changes.

## Realign pass 1 (MTG-707)

- Taken: name the within-clause enum `TargetsTogether` (reads as the rule). Alternative: `ClauseConstraint`, passed over as vaguer. Reversible until ship.
- Concept-review finding 3 (named cost on `CastPermissionData`) is deferred as File Task: it breaks the published observation surface without approval. Ship-review decides whether to file it now.

## MTG-707 sync with MTG-733

Keep the HOB 4 plan and concept review at their working paths for the next
card implementation step. The Torch-only training versions are in main
commit `8dff6fcdab`.

For MTG-707 card-perf, use the synced merge base 8dff6fcdab and the default
curated step/search workloads. The six planned boards have no slice recipe.
Use 1, 2, 4 independently equipped Staff holders and 4, 8, 16 for the other
boards. Keep Thorin's creature targets fixed so only the Equipment pool grows.

For engine-measure, prioritize Thranduil’s snapshot read first. Treat the
Staff change as conditional on both ordering and priority costs because the
probe traded a cheaper 16-trigger search for more work on smaller positions.

## MTG-683 compress

Share the saved-caller walk between v11, Scene and hidden-card sampling.
Keep trigger-owned spell copy data in MTG-625 as planned. This pass moves
the departing spell’s choices into its existing last-known record.

## QA (2026-12-04)

- Academy History writes "<source>'s trigger resolved" when an ability starts
  resolving (`presentation_resolving`), so a paused ability now reads as
  resolved while it is still listed on the stack as "resolves next". Spells
  already did this. Left unchanged because it alters History presentation;
  ship-review decides whether to file it (wording "resolving", or emit the line
  at the final step).

## MTG-683 publication

Use the paired [Engine Budget run](https://github.com/loopflowstudio/manabot/actions/runs/47462060668)
for ship review. Head `a4cecfce85` met the 10% timing budget and reproduced
the four moved digests and one additional step from Pass 5. Subsequent
changes update the Fabled Passage and text retarget tests for the visible
resolving ability. Baseline adoption remains a ship-review decision.

## MTG-683 ship-review (headless)

- Advanced PR #761 to delivery. Adopted the Engine Budget baseline from paired
  CI run `47462060668` (`a4cecfce85`, recorded in `46e8146261`) with reason
  "expired spell copy records no longer distinguish their payments and targets":
  timings were -6.14% steps/s, +6.51% search total, and +2.48% worst reply
  against Dec 3's `7b6a7834c`, of which `main` (`31a2adc5c3`, run
  `47459917320`) already accounted for -5.00% steps/s and +4.38% search total;
  all five digest/count deltas are 100% attributed to releasing expired copy
  records.
- Kept settled headless defaults: v11 `"finish ability"` + Scene `Ability`
  link, three-part Academy authority/parity receipt re-recording (including
  decision memory), unchanged `MATCH_STATE_HASH_VERSION = 42`, and cloning
  resolving abilities in `resolve_top_of_stack`.
- Filed two follow-up Tasks locally (pending Linear sync): `c37618`
  (`academy` wave: show resolving spells/abilities as in-progress in History
  and stack rail; sync via `lf task sync c37618`) and `85e835` (`engine` wave,
  run with `--graph engine-performance`: measure borrowing `StackObject` across
  all three variants in `resolve_top_of_stack`; sync via `lf task sync 85e835`).
  Left moving `Arc<CopiableSpell>` onto triggers with `MTG-625`.
- Questions 1–4 remain open for confirmation or reversal on
  `.lf/scratch/ship-review.page.html`.

## MTG-707 sync with MTG-683

Keep the HOB 4 plan and concept review at their working paths and retain
both decision logs. The ability-resolution plan and concept review are in
main at `879aee0a37`.

## MTG-707 performance comparison

Use the synced pass start for each optimization comparison. MTG-683 changed curated play before slice 1, so the pre-sync measurements alone cannot attribute changes to the snapshot read.

## MTG-693 sync

Keep the shared evaluator, CUDA layout defaults and collection layout records
as Torch-only training lands. Use the Metal forward through the same evaluator
and retain the Torch capture checks at the recorded layout. The earlier MLX
training parity measurements remain pinned to their producing revisions.

## MTG-705 sync with ability resolution

Keep the HOB 3 concept review at its shared path and retain both Tasks'
working notes here. The MTG-683 review remains in main commit `879aee0a37`,
and the HOB 3 plan stays in `scratch/plan.md`. Record combined conformance
under `hob-3-event-history-ability-resolution` and remove the superseded
HOB 3-only receipts. Keep main's HOB 2 evidence.

For the storied comparison, use the post-sync Task head `ac00a3567d` as
the control and its second parent `879aee0a37` for the whole-branch cost.
The equip measurements precede the ability-resolution merge.

## MTG-705 sync with runtime program vocabulary

Keep the HOB 3 concept review at its shared path and the HOB 3 plan in
`scratch/plan.md`. The shared plan and incoming commit `23f3098b02`
retain the MTG-736 plan and concept review, respectively. Before the next
HOB performance pass, review the [ward payment counterexample](../../scratch/plan.md#payment-choice-counterexample-from-the-sync)
recorded after `09bbf83285` skipped player collection on boards without storied.

## MTG-705 ward receipt comparison

Use the synced pass start `0f24a05d42` for the verifier and paired release
runs. It includes the runtime vocabulary sync. Compare HOB work rows and
checkpoint captures with the preceding Storied pass. A resolving trigger
keeps its stack entry until completion, so its rule supplies the same
mana-source read during a suspended choice.

## MTG-746

- The constructed Zombie has a registered token ID, so the copy writer can use its catalog row. The Scene regression uses the same kind of copy in a duration effect and exercises the inline serializer.
- Headless realign dropped the plan's catalog-invariant test (Token/Emblem/MeldResult/BackFace rows ⊂ printed DefinitionRefs), following concept-review finding 2. It was not in the brief and would not have caught this defect. Ship-review can restore it as a guard for future card batches.
- Open rules question, out of scope: should a token copy of Mirrorhall Mimic-as-Stitched-Assistant keep the Mimic's physical faces as backing? Listed under the plan's deferred findings.
- The Python fixture has one creature to copy and one to exploit. Select the unique action of each kind and verify the Mimic reaches the graveyard with its copy in the Scry continuation.

The sync to `879aee0a37` keeps the MTG-746 plan, review pages and tour on
the active scratch paths. The MTG-683 versions remain in that main
revision. Keep both additions to the engine QA guide and append the
MTG-746 decisions to the incoming notes.

- Headless ship-review (pass 1): PR #764 advances to delivery with all 27 CI
  and release-package checks green on `12e1790ebf` (paired Engine Budget run
  `47467305810`: +1.10% step throughput, −0.30% search total, −0.14% worst
  reply, 0 digest changes; no baseline update needed). Kept settled defaults
  (producer fix in `object_row`, catalog-invariant test dropped). Filed two
  follow-up Tasks locally in the `engine` wave: `abfe44` (serialize runtime
  `back_face` from `faces.back.0` instead of by name; sync via
  `lf task sync abfe44`) and `6a28f7` (CR 707.8a vs 707.2 rules check for token
  copies of overriding double-faced copies; sync via `lf task sync 6a28f7`).
- Questions 1–3 remain open for confirmation or reversal on
  `.lf/scratch/ship-review.page.html`.

The sync to `23f3098b02` keeps the MTG-746 plan, review pages and
tour on the active scratch paths. That main revision retains the
MTG-736 versions. The combined notes retain both Tasks' decisions
and the MTG-693 sync decision.

## MTG-705 sync with double-faced copy records

Keep the HOB 3 concept review at the shared path. Keep the MTG-746 plan
with the HOB 3 handoff linking to `scratch/plan.md`, and retain both Tasks'
decisions here. The MTG-746 concept review remains in main commit
`0bd39f924b`.

For the Bolg measurement, use the synced `09f63efde7` control. Limit the
board scan to mana abilities, where the asker is the ability's source.
Frame and linked-ability sacrifice predicates keep their linked exile context.

For MTG-705 decision pass 3, use the latest synced main parent for the
whole-branch comparison and the saved uninstrumented candidate run. The
review head differs from that measured candidate only in scratch notes.

For MTG-705 decision pass 4, reuse the release measurements from
`4c3a0186b9` as the control. Its engine, content and benchmark sources
match the pass-start commit `c0c4ea73e6`. Measure the candidate with
the same build features, recipes and offer-index driver.

## MTG-705 sync with learner trajectory boundaries

Keep the HOB 3 concept review and the Bolg handoff at their shared paths.
The MTG-731 plan follows the handoff, and its concept review remains in
main commit `ab834416e6`. The HOB 3 plan lives in `scratch/plan.md`.

For the Bolg funding comparison, use the saved `1a659e8388` release
receipts. The pass-start commit `ca216b7c48` has identical engine,
benchmark and content trees. Use the same offer-index driver and build
features for the candidate.

For the pass 5 whole-branch comparison, reuse the same-host release receipts
from `0bd39f924b`. The sync to `ab834416e6` changed no engine, benchmark or
content files. Sample the candidate separately from the instruction runs.

For the MTG-705 compress pass, use the active HOB plan and tour under
`scratch/` as the review scope. The shared Loopflow tour still described
MTG-731. Point it at the HOB diff for this handoff.

## MTG-705 publication review

Keep the existing attack declaration order. Check the full outstanding tax
after each proposed attack, including attacks on an untaxed planeswalker.
Use a fork to verify completion when a restriction requires a later attack.
Uncover the Moon-Letters follows CR 118.12 and the ruling for Sanctum of Calm
Waters. Choosing to draw zero still commits the discard.

## MTG-705 headless ship-review (pass 1)

- Fixed two small `enduring_story` CI omissions in `fbccf1956f`: added `enduring_story?: boolean` to `PlayerState` in `academy/ui/src/lib/types.ts` (fixing `Academy UI` and `Protocol v1 Conformance`; verified with `protocol-conformance.test.ts` 5/5 and `svelte-check` 0 errors) and updated `test_encodes_every_observed_permanent_and_card_field` in `tests/verify/test_native_observation_contract.py` to assert the 20-column player tail (fixing `Integration (experiment)`; verified 24/24).
- All remaining CI and Release package checks passed on `c96a358176`, including paired `Engine Budget` (run `47479437916`: `bench_steps` +0.06% at 28,723.4/s, `bench_search` total +0.70% at 74.486 s, worst reply +0.67% at 1.796 s, 0 digest changes; no baseline update needed).
- Filed follow-up Task `4f6f08` in the `engine` wave (pending `lf task sync 4f6f08`) to fold `AddOneColorManaValue.creature_purposes` into `ManaRestriction` with its pinned-pilot token rename. Dropped already-tracked general performance follow-ups (`MTG-490`, `MTG-701`, `MTG-723`), concept-review notes N1–N5, Academy player-badge polish, direct `pre-storied` main schema-hash archive parameter, and minor untested card edges.
- Updated `.lf/scratch/tour.yaml` and `scratch/tour.yaml` to `fbccf1956f`, compiled `.lf/scratch/ship-review.page.html` → `.lf/scratch/ship-review.html`, left Questions 1–2 open on the page for Jack Heart, and advanced to delivery.
## MTG-660 kickoff (headless)

Choices made for review (details in `.lf/scratch/plan.md`):

- Track `had_attackers: bool` on `CombatState` (set on nonempty attacker
  declaration commit and when a creature enters attacking, preserved across
  `remove_from_combat`) rather than testing `attack_targets.is_empty()` alone,
  so removing all declared attackers from combat during `DeclareAttackers`
  priority still enters `DeclareBlockers` and `CombatDamage` per CR 508.8.
- Keep `MATCH_STATE_HASH_VERSION = 42` by emitting `had_attackers_removed` in
  `CanonicalCombat` only when `had_attackers && attack_targets.is_empty()`.
- Add `TrackedState::advance_step_from(step)` so `skip_steps_if_required` avoids
  a `DerefMut` cache invalidation on every empty combat.
- Keep `DeclareAttackers` priority (CR 508.2), `record_public_attackers`, and
  Academy's `ACTIVE_COMBAT_STOP_STEPS` behavior unchanged; skipping
  `DeclareBlockers` removes the empty `BlockersDeclared` public fact groups
  directly.

## MTG-660 realign after concept review 1 (headless)

- Took review recommendation 1a: store `attacker_removed`, set only in
  `CombatState::remove_from_combat`, replacing the kickoff's `had_attackers`
  field and its two write sites. Alternative: kickoff's design (three names).
- Took 2a: the hash emits the same field whenever set; version stays 42.
- `skipped_step` returns `Some(step)` for both skipped combat steps.
- Removed-attacker test uses Teferi's Protection (phase-out) in declare
  attackers priority.

## MTG-660 sync

Keep the MTG-660 plan, concept review and tour at the active scratch paths.
The MTG-736 versions are in the incoming main commit `23f3098b02`.
The shared questions file carries notes from both sides.

## MTG-660 consumer verification

Use `23f3098b02` for the local release comparison to isolate CR 508.8. Build
the release examples in separate target directories and use the same command
and Cargo workspace defaults on both sides. The local reference reproduced
all committed Engine Budget digests. Adopt the CI candidate measurement at
ship review.

The historical public-commitment verifier expects the original authority
receipt SHA `39ec3796e6b09bc4775aa29894274e82e88b96aaed3f440b252ca54d7b34b1dc`.
The supplied authority file hashes to
`48f7a8511df4337d52140af5b90f6b783270a370014177d1d35c9b0a2a689175`
on both the synced base and candidate. Its receipt belongs to the recording
revision. The current authored authority and parity use their own new
`skip-empty-combat` receipts.

## MTG-660 compress

Ordinary and skipped steps use the same tracked advancement. The CR 508.8
check stays beside whole-phase and single-step skips so both prediction and
play consume it. The existing receipts remain the replay reference.

## QA (MTG-660)

- Academy's `prompt.ts` labels the Declare attackers primary "To end of combat"
  from `permanent.attacking`; after an attacker is removed from combat the
  engine enters Declare blockers instead. The engine's `step_after_passes`
  would be the single source, but exposing it in the frame is a protocol
  change outside this Task. Noted on `qa.page.html`, not fixed.

## MTG-660 publish sync

Keep MTG-660’s plan, QA pages and tour at the active scratch paths.
The MTG-746 and trajectory-boundary versions remain in main at
`0bd39f924b` and `ab834416e6`. Keep both additions to the engine QA guide
and all sets of decisions.

## MTG-660 ship-review (headless)

- Inspected CI run 47475400707 on PR #767 (`142f2748d6`): all Rust, Python,
  Protocol, Semantic Conformance, Academy, and Integration suites passed except
  `Engine Budget` (5 expected digest/step-count moves; all timing metrics faster:
  `bench_steps` +5.1% to 30,176.3/s with 1,250 fewer steps, `bench_search` total
  −2.6% to 71.979 s, worst reply −4.7% to 1.699 s) and 7 tests in
  `Integration (experiment)` caused by 92 obsolete empty-combat `Pass priority`
  entries in `tests/fixtures/current-capacity-w17-smart-payment.json`.
- Adopted CI run 47475400707 into `managym/perf/baseline.json` and pruned the
  92 skipped empty-combat passes from
  `tests/fixtures/current-capacity-w17-smart-payment.json` (commit `c3cc41af09`).
- Filed combined follow-up Task `412720` in the `engine` wave (pending Linear
  sync via `lf task sync 412720`) covering both concept-review-2 conformance
  findings: retiring/reviving `conformance/public_commitment_parity.py` +
  `scripts/verify-public-commitment-parity` and keeping one current receipt per
  conformance corpus.
- Kept settled defaults (`CombatState::attacker_removed`, hash emitting it
  whenever set at `MATCH_STATE_HASH_VERSION = 42`, Academy stops unchanged) and
  left minor Academy UI rough edges from QA (`prompt.ts` next-step guess, button
  truncation, replay divergence counter wording) dropped unless Jack Heart wants
  to promote any of them. Advanced to delivery.

## MTG-707 sync with MTG-736 and MTG-693

Keep the HOB 4 plan, concept review and tour at their working paths, and keep
both decision logs. The vocabulary review artifacts are in main at `977a85f1c2`.
Register the HOB play-grant terms through the serialized witness and retain the
previous entry-type token for readers of the published vocabulary.

## MTG-707 Wizard's Staff performance comparison

Use synced pass start `0a645a9651` to isolate this change and merge base
`23f3098b02` for the final curated comparison. Start sharing at the event's
source capture so all four occurrences from one equipped Guttersnipe can use
the same immutable facts. Check both the cost of capturing those facts and
the cost of transferring them to the stack.

MTG-707 compress used the verifier's dev wheel for the Python handoff so
the label and input-scale tests exercised the edited engine. The release
timings in the plan belong to their recorded commits.

## MTG-707 publication sync

Keep the HOB plan, concept review and tour at their active scratch paths.
The incoming MTG-746 versions remain in main at `0bd39f924b`. Keep both
Tasks' decisions in this log.

## MTG-707 ship-review (headless)

- Advanced PR #766 (`db2cebc3e9`, synced base `0bd39f924b`) to delivery.
  Paired CI Engine Budget run `47474349853` (job `145530191454`) passed against
  rebuilt reference `a4cecfce8` with zero digest changes (512 games, 117,147
  steps, identical step and 3-seed search digests), −2.82% steps throughput
  (15,448.7 → 15,013.3/s), +0.99% search total (135.136 → 136.477 s), and
  +0.79% worst reply (3.279 → 3.305 s), matching local M4 Max retired-instruction
  deltas (+1.06% steps, +0.64% search) with no baseline update needed.
- Updated `.lf/scratch/tour.yaml` to `db2cebc3e9`.
- Filed one follow-up Task locally in the `engine` wave: `8a5d96`
  (`task_8a5d96278617448f8cf2461f4ce7c899`, pending Linear sync via
  `lf task sync 8a5d96`) to replace `CastPermissionData` cost booleans with a
  named `PlayCostData` enum. Left shared-engine performance follow-ups with
  existing Tasks (`MTG-490`, `MTG-664`, `MTG-721`).
- Kept settled defaults (`pay_life` additive boolean on `0.Y.x`, live
  condition evaluation on `CastSpellsAsThoughFlash`/`ControllerHas`,
  `GrantKey.donor`, `AdditionalCost::Gift` on `KickerChoice`, consecutive
  timestamps for `ExchangeControl`, and `TargetsTogether`).
- Delivery (`deliver` / `ci-fix`) refreshes the expanded-catalog conformance
  receipts (`conformance/semantic-kernel-w17-v6/` and `conformance/academy/`),
  which are the only two failing CI checks on `db2cebc3e9` (catalog/state
  digest mismatch with identical 174-command terminal witness).
- Questions 1–4 remain open for confirmation or reversal on
  `.lf/scratch/ship-review.page.html`.

## MTG-707 sync with MTG-731

Keep the HOB 4 plan, review pages and tour at their active scratch paths.
The MTG-731 versions remain in main at `ab834416e6`. Keep both Tasks' decision
notes here.

## MTG-707 conformance receipts

Keep the existing corpus versions and name the three new receipts
`hob-4-adventures` so the prior recordings stay addressable. The Rust
inventory and Academy's revision-zero witness reproduced the failed head's
digests. The new catalog changes all 14 Rust trace and terminal state
digests. Their command counts and outcomes match. Academy retains the
174-command tape, offers, presentation events and winner, with semantic
events renumbered by catalog definition ID.

## MTG-707 Academy UI CI

Keep the saved Replay browser proof and use its position counter to wait for
each seek. The failed run reached the following human decision while capturing
the bot's search table. Both themes pass with each seek awaited.

## MTG-697 publish sync

Main owns the shared `scratch/` paths. The Scene publication plan and tour
are in `.lf/scratch/mtg-697-review/`, with their original versions in
`589be020fc`. Use the recorded v1 layout for timing and exercise both
layouts in the packed preparation and self-play tests.

The sync with `145eab78b0` keeps the MTG-707 plan at the shared path and
retains both Tasks' decisions here.

The sync with `467329fd19` keeps main's shared review files and combined
conformance receipts alongside the Scene publication notes.

## MTG-705 sync with HOB 4

Keep the HOB 3 review pages and tour at their active scratch paths and link
to the HOB 3 plan from the incoming HOB 4 plan. The HOB 4 review pages and
tour remain in main at `145eab78b0`.

Keep one trigger-doubling static with HOB 4's scope and HOB 3's optional
condition. Preserve the learned program for an unconditional controller
predicate. Use the shared target relation for partner checks and keep the
activation cost check within candidate selection.

## MTG-734 sync with MTG-707

Keep the Academy retirement plan, concept review and tour at the working paths.
The HOB 4 versions remain in main at `145eab78b0`. Keep both Tasks' decision
notes here. The five retired schemas duplicated main's additions to the live
Experience v1 schema (`pay_life` and `cant_attack`). Keep those additions in
Experience v1 and keep the obsolete schemas deleted. Retain main's frozen HOB
4 conformance receipts.

## MTG-660 sync with MTG-707

Keep MTG-660's plan and reviews at the active scratch paths and both sets of
decisions in this log. Main at `145eab78b0` retains the HOB 4 review files.
Reuse the shortened Academy Command sequences and regenerate their witnesses
and the conformance receipts against the combined engine and catalog.

The MTG-697 sync with `df32d944ee` keeps MTG-660's plan and reviews at the
shared paths and preserves both Tasks' decision notes here.

## MTG-705 sync with MTG-660

Keep the HOB 3 review pages and tour at their working paths and link to
the HOB 3 plan from the current MTG-660 plan. The HOB 4 handoff remains at
its recording revision. Generate the combined receipts from the engine
and regenerate the Academy openings from MTG-660's shorter Command
sequences.

---

# MTG-754 (8cfbd7) decisions and assumptions

Headless kickoff choices, marked for review in `.lf/scratch/plan.md`:

1. **JSONL ledger + `syn` AST guard in `rules_tests`** (`managym/tests/fixtures/external_scenarios.jsonl` + `managym/tests/rules/external_scenarios_ledger.rs`), mirroring `cr_examples_ledger.rs` rather than a Markdown report or separate Cargo test binary.
2. **No new card definitions in `managym/cards/src/`.** Mined engine rules scenarios live in `managym/tests/rules/external_*.rs` and use existing catalog cards plus scenario-local COW mutations on `s.game_mut().state[object]` so definition IDs and Academy fixtures stay untouched.
3. **Three timeless ledger statuses (`pass` with optional `repaired`, `fail` with `task` + `why`, and `needs`)**, keeping the ledger durable as filed bug Tasks later land and un-ignore tests.
4. **Cheap-fix bar:** fix localized single-owner `managym/src/flow/` bugs inline (~≤100 LOC, zero `managym-state`/schema/API changes); file broader divergences as Wave `coverage` Tasks with faithful `#[ignore = "<TASK-ID>: <reason>"]` tests.
5. **Pinned source commits (2026-12-04 HEAD):** XMage `2fa03deedc0950efa2a41563ea01c86823962524`, Forge `068513f95dba4820cd02d9c7c96581559f364fda`, Phase `9afbeabdbb819761a01ea3b4b3267247befe4f8d`; expected outcomes strictly follow Wizards Comprehensive Rules `2026-11-06` and Oracle rulings.

## MTG-754 pass 3

Used scenario-local stand-ins for unavailable cards and reused the Adaptive
Automaton, legend-rule and Radiant Grace card tests. The mined Phase Aura
tests contribute entry and attachment behavior. The projection-build count
concerns Phase's implementation. The Forge witness casts an enchantment copy
from exile and checks that both newly exiled cards can be cast through the
token's own permission.

Pass start `4d97e1ad09`. Formatting, both ledger guards, ten new rules tests
and all three referenced card tests passed. The diff verifier passed in
97.837 seconds, including 336 active rules tests.

## MTG-754 pass 4

Use the pinned CR 716.3a for Adventures. The My Precious test exercises both
cast faces at upkeep and main phase, with and without a payable sacrifice.
Use Omniscience for Forge's hand-cost scenario and a fixture spell for its
graveyard exile and cast permission. The other stand-ins isolate the upstream
single-target X spell, optional modal instruction, and targeted discard.
Reuse the convoke, Powerstone, library Adventure and kicker tests.

Pass start `a23afe1507`. Formatting, both ledger guards and all four
referenced card tests passed. The diff verifier passed in 28.569 seconds
with 343 active rules tests, 3 conformance tests and 40 vector tests.
Two pre-existing rules ignores remain. Pass 5 covers replacements and final
checks against the complete ledger.

## MTG-754 pass 5

Use a land with a scenario-local Island check, an enchantment that sets
nonbasic lands to Mountains or animates Forests, and one spell to return both
graveyard permanents together. Use Pyroclasm with a scenario-local death
replacement for the Phase mass-damage cases. Reuse Wilt-Leaf Liege, Wolfbat,
Combustion Technique and the Doubling Season loyalty check. Record Forge's
Solemnity and Phase's optional Abundance draw as needs.

Pass start `59c8d12362`. The scenario commit is `f35474320d`.
Clippy found redundant conversions in the earlier first-strike fixture, fixed
in `3ece03cdd2`. The final verifier receipt covered the pass-start diff in
27.276 seconds. Strict Clippy with dependencies stops at pre-existing
`managym-state` warnings. Strict Clippy on the rules target passes with
`--no-deps`. The deathtouch audit remains a failing pre-existing ignore,
and the earthbend audit passes when explicitly run.

## MTG-754 sync with MTG-697

Keep the MTG-754 working notes and merge the MTG-697 publication notes from
main at `5660c4d58a`. The earlier HOB 3 notes remain in main's history.

## MTG-754 realign after concept review (headless)

Adopted every recommended answer from `concept-review.page.html` before any
code: (1) drop the `mechanic` field, group by rule section; (2) ignored tests
are the record of failures; (3) `MTG-<n>` only, sync before committing an
ignore; (4) 60–85 counts tested rows. Also: tests filed in `cr_NNN_*.rs`,
one shared guard helper, pins only in the README, passes in catalog order.
All reversible; listed under "Design choices made for review" in the plan.

## MTG-754 sync with MTG-660

Keep MTG-754's plan and concept review at the active scratch paths and preserve
both Tasks' decision notes. The MTG-660 plan and concept review are available
at `df32d944ee`. Check the incoming CR 508.8 witnesses when selecting combat
scenarios so the ledger can reuse tests where they cover the same behavior.

## MTG-754 combat pass

Forge's `PlayerMustAttackTest.java` requires attack costs for both scenarios.
Those rows use `needs`. Its pinned `CombatExplainerTest.java` supplies five
testable attack-legality scenarios. Reuse the native structured attacker test
that enumerates both legal Juggernaut declarations with both declaration orders.
The Phase engine paths at the pin start with `crates/engine/`.

The seven new fixtures use catalog creatures and put keyword and power changes
directly at the first-strike priority window. A legal mana float keeps that
window observable with native trivial-decision skipping enabled.

Pass start `87a2b9798b`. The diff verifier passed in 28.815 seconds with 314
rules tests (two pre-existing ignores), 3 conformance tests, 40 vector tests
and 5 context-doc tests. Rust formatting passed. All three referenced card tests
passed in a single nextest run (45.95 seconds to build, 0.043 seconds to run).

## MTG-754 trigger, last known information, state-based action and priority pass

Pass start `42f8ecf207`. The new rows use catalog cards where they already
express the scenario. The resolution, batch-entry and cleanup tests use
scenario-local effects where the upstream card is absent. One fixture can
witness both branches when the same response changes the outcome, as with
live versus last known toughness and a pump's live versus returned source.
The two untested Forge untap scenarios require casting during a library
search and Panglacial Wurm. All selected runnable scenarios passed.

The diff verifier passed in 30.918 seconds with 324 rules tests including
both guards (two pre-existing ignores), 3 conformance tests, and 40 vector
tests. Formatting and all five reused card tests passed. The card checks
built in 8.23 seconds and ran in 0.104 seconds.

## MTG-754 realign after the built-ledger concept review (2026-12-04)

- Kept `optional-draw-replacement`: managym already has mandatory draw
  replacement (`ReplacementEffect::DrawInstead`), so only the optional form is
  missing. Renamed only `blocking-additional-creatures` → `multi-blocking`.
- Took review option 2a: move the three scenario helpers from `rules/mod.rs`
  into `tests/support/` in this PR.

## MTG-754 compression

Use a catalog card when its printed ability exercises the rule named by the
ledger row. Maro supplies the hand-size characteristic and Shivan Dragon
supplies the self-pump. For effects absent from the catalog, change only
the relevant ability. Fund both copies of An Unexpected Party with eight
white mana so either payment can cover the second spell's white requirement.

## MTG-754 publication review

Keep the shared decisions from main and the Task's own review notes in this
checkout. The earlier HOB 3 plans and reviews remain at `467329fd19`.
Cite CR 611.3a for the Phase scenario where a static type penalty reaches
later entrants. Its upstream and managym tests both check the entrants'
eventual stats. The existing CR 611.3c test separately checks entry-trigger timing.

## MTG-754 ship-review (headless)

- Fixed one stale `needs` slug in `719712559e`: replaced `attack-costs` with
  `player-must-attack` on Forge's two `PlayerMustAttackTest` rows in
  `managym/tests/fixtures/external_scenarios.jsonl` and the matching example in
  `managym/README.md`, because `StaticAbility::AttackTax` (CR 508.1d/h/i)
  landed in `467329fd19` (HOB 3) after pass 1; only the player-level
  must-attack requirement (*Trove of Temptation*) remains unmodeled.
- Confirmed zero edits under `managym/src/`, `managym/state/`, or
  `managym/cards/` (CI `Detect Changes` skipped `Engine Budget`; zero hot-path,
  allocation, or digest impact).
- Filed zero new Tasks: `cr_608_resolution.rs` audits are already tracked by
  `MTG-227` (failing deathtouch) and `MTG-228` (passing earthbend), and the
  remaining deferred items (`cr_examples.jsonl` `draw-replacement` slug and
  optional guard/ledger extras) are drops.
- Built `.lf/scratch/ship-review.html` and advanced to delivery; questions 1–2
  remain open on the page for confirmation or reversal.

## MTG-734 sync with MTG-660

Keep the Academy retirement plan, concept review and tour at the active
paths. Main at `df32d944ee` retains MTG-660's versions. Keep both Tasks'
decision notes and main's CR 508.8 receipts. Document those receipts beside
the live authority probe and the frozen public-commitment evidence.

## MTG-734 built concept review (`ebc05649d2`)

Open for ship-review, recommended option taken headless:

- Fork gap (finding 1): **1a** ship with the gap stated and the "Play on from
  any recorded decision" Task filed; alternative 1b holds the branch until the
  wider fork lands.
- Pre-SQLite JSON traces (finding 3): recommend **2a**, tag for 0.4.0 in a
  separate Task; alternatives delete now or keep indefinitely.
- At 0.4.0: **3a** rename `recovery` on ordinary observations with the
  compound-choice removal, or 3b keep the released name.

## MTG-734 compression

The plan kept one cloned engine at the current prompt for grouped input and
payment previews. Both use only its native revision and fingerprint, which
the published decision already owns. Use that address for previews and each
compiled step. Keep the clone used inside native preview and the checkpoints
used for checkout conformance.

## QA (2026-12-04)

- Pre-existing, out of scope: every Play on from here observation stores a
  ~55 KB `definition_names` map (584 KB for a 9-event fork on this branch,
  1.18 MB on the base). Ship-review may file it as its own Task. Replay's
  "Finished · You wins" grammar also predates this branch.

## MTG-734 publication sync

Keep the Academy retirement plan, concept review and tour at the active paths
and preserve both sets of decision notes. The HOB 3 originals remain in main
at `7bd946a171`. Keep HOB 3's payment-provenance schema additions in the live
Experience v1 schema and keep the five superseded schemas retired. Retain main's
new frozen conformance receipts.


The subsequent sync with `762d196508` brought in the external rules
scenario tests and their ledger. Keep both sets of notes and the Academy
QA at its working paths. The upstream review pages remain at that revision.
Keep earlier QA screenshots that this review does not replace.

After compression, resuming at a saved human decision makes no Python
engine clone. The resume test refuses any clone during that call and still
compares the frame, native state digest and stored trace history.

The synced 0.3.2 extension passed the public API check. Svelte check,
the static build, 520 Vitest tests, seven Watch, Replay, import and swap
Chromium tests, and the checkout Python and CLI replay smoke passed.
All 14 resume tests passed with the updated assertion. The full browser
matrix and isolated release-wheel smokes remain for CI.
The wider Python run passed 306 checks, including the public package
boundaries, CI selection, compatibility deadlines and recording contracts.
Its only two failures were the stale clone assertion in the two resume
variants fixed above. The checked authored-match parity and authority
receipts also passed after rebuilding the 0.3.2 extension.
The new rules ledger referenced a deleted compound-offer test. Its Forge
508.1d case now points to the surviving grouped combat test, which rejects
attacking with the optional Gray Ogre alone and accepts declaring both
creatures. The final scoped nextest run passed 381 tests with two skipped,
covering Experience v1, rules, interchangeability and semantic conformance.
The final focused Python run passed all 13 checks.


## MTG-734 ship-review (headless)

- Fixed two small items inline in `95c206753f`:
  1. `tests/semantic/test_elemental_world.py:255` (`frame = update["frame"]` →
     `update["recovery"]["frame"]`), which was the sole failure in CI run
     `47495899172` (`Academy Integration / contracts`).
  2. `academy/ui/src/routes/replay/+page.svelte:276` (`"Finished · You wins"` →
     `"Finished · You win"`), surfaced in QA.
- Verified CI `Engine Budget` (run `47495899172`, candidate `b454d9f480` vs
  reference `142f2748d`): PASS, all 4 digests identical, `bench_steps`
  29,986.8 → 29,608.0/s (-1.26%), `bench_search` total 72.589 → 73.396 s
  (+1.11%), worst reply 1.711 → 1.735 s (+1.40%), zero hot-path or allocation
  changes.
- Filed three follow-up Tasks in the `academy` Wave (saved locally; Linear sync
  pending via `lf task sync <id>` because headless `mini-heart` has no Linear
  credential):
  - `d760b6`: *Play on from any recorded decision: watched and imported games,
    either seat* (also named in PR #772's `## Player impact` section).
  - `671270`: *Tag pre-SQLite JSON trace reading for 0.4.0 and track 0.4.0
    Academy wire cleanup*.
  - `fe8e76`: *Narrow open-decklist observation definition_names to cards in
    the match*.
- Dropped path-only route-method matching and `ed2.` bookmark fidelity; left
  `SEMANTIC_DECISION_VERSION` v8→v9 untagged with a one-click `data-lf` filing
  button on `.lf/scratch/ship-review.page.html`.
- Refreshed `.lf/scratch/tour.yaml`, compiled `.lf/scratch/ship-review.html`,
  and advanced to delivery; questions 1–4 remain open on the page for
  confirmation or reversal before merge.

## MTG-758 kickoff choices (headless, 2026-12-04)

- **Keep #771's `external_scenarios.jsonl` schema unchanged** (no new `card` field or `fail` status). Passed over: adding an optional `card` key to the JSONL rows. Single-card witnesses live in `managym/cards/tests/cards/<set>.rs` (`cards::<set>::<fn>`), which `ledger_guard.rs` already validates, and failures stay on `#[ignore = "MTG-<n>: <reason>"]` with filed `coverage` Tasks.
- **Scope upstream tests to substantive rules tests of catalog cards (462 scenarios / 436 new across 135 unique non-basic catalog cards, 7.3% of 1,838).** Passed over: porting Forge `forge/ai/` heuristic tests (103 files), Forge card-DB/deck/UI tests (21 files), Forge `.pzl` puzzles (0/383 self-contained in catalog; closest has 3 unauthored cards and puzzles encode no rule assertions), or ~900 XMage files that test unauthored cards using catalog filler creatures/removal.
- **Allow pure vanilla/removal dummy substitution (`Grizzly Bears` → `Runeclaw Bear`, `Terminate` → `Murder`) inside dedicated catalog-card tests, while recording substantive unauthored interactions (`fuse`, `splice`, `mutate`, `commander`, `multiplayer`, `miracle`) as `needs`.** Passed over: marking every dedicated test that uses `Grizzly Bears` as `needs` (which would have blocked 17 of 71 dedicated files needlessly).
- **Start Pass 1 with recent sets (`hob`, `fra`, `vow`, `tla`, `sos`, `fin`, `tdm`) and their mechanic suites (`Prepare`, `Disturb`, `Waterbend`, `Empower`, `Omen`, `Earthbend`)** rather than alphabetical order, because managym's newest mechanics carry the highest divergence risk and validate the porting workflow first.
- **Pin local upstream reads to gitignored `.cache/external/{xmage,forge}` sparse checkouts at #771's exact commits** (`2fa03deedc0950efa2a41563ea01c86823962524` and `068513f95dba4820cd02d9c7c96581559f364fda`). Passed over: fetching 137+ files over `gh api` or committing any external test files.


## MTG-758 plan concept review (headless, 2026-12-04)

Applied to `plan.md`; each is reversible by editing rows or deleting one script.

- **The external ledger accepts `out-of-scope`.** This reverses the kickoff's "no status variants" line and #771's guard, which panics on it. Reason: the plan had `multiplayer` under `needs` while `cr_examples.jsonl` files 36 multiplayer rows under `out-of-scope`, and its other exclusions (XMage rollback, Forge cache assertions) lived only in scratch, which is deleted before landing. Passed over: leaving excluded methods unrecorded.
- **`scripts/external_census.py` makes "every" checkable.** Passed over: the #771 precedent of an uncommitted provenance check reported in the PR body. The catalog grows by a card batch at a time, so a hand count of 462 is stale at the next merge.
- **One `coverage` Task per root cause**, not per failing scenario.
- **Open for a person at `ship-review`:** whether MTG-758 lands as one PR or one per pass. 436 ported scenarios will exceed the 5k-line ceiling; the plan keeps every pass independently publishable.

## MTG-758 first implementation slice

- Use normalized catalog keys and explicit back-face names for dedicated XMage
  files. The 1,838 non-basic card names and back-face aliases matched the
  kickoff catalog dump. No combined inset title matched a dedicated file at
  these pins. Forge uses the 15 selected files and general XMage topic methods
  are curated in the ledger.
- Include both mixed-scope XMage files in the first slice to exercise every
  status. Use the pinned sources as the coverage inventory. The complete
  hit-rate calculation still needs the subject selection for topic and suite
  tests.
- The Agni Kai substitutions preserve the tested quantities and lifelink.
  Crystal Barricade supplies complete noncombat prevention, Daunting Defender
  supplies one point against the defending Cleric, and Twinflame Tyrant
  doubles the outgoing damage. For the waterbend reduction, two Archmages
  of Runes supply the two generic reductions. Count their two separate cast
  trigger draws alongside the seven from Spirit Water Revival.
- Retain a priority window with an untapped land when testing turn-limited
  effects with native trivial skipping. With the last payer tapped, the
  fixture can advance beyond expiry before inspection.

## MTG-758 Prepare and Disturb choices

- Keep the November 6 rules pin. Preparation is CR 723, and CR 707.10g
  makes the copied disturbed spell and its resolved token double-faced.
  Use Drogskol Armaments to witness the transformed copy when Baithook Angler
  and Double Major are absent. The two stack-stat methods still need the
  specific blue double-faced creatures, and the Maskwood Nexus interactions
  keep their dependencies.
- Use the printed cost predicates as local statics when their source cards
  are absent. Use the existing flicker helper for Cloudshift and the existing
  Volcanic Torrent witness for the free cascade offer. The cast-from-exile
  witness checks the spell's origin and the turn's cast record directly.
  XMage's voluntary manual-payment cancellation is outside the two-player
  rules ledger scope.
- The SOS regressions use native skipping with response windows kept open
  through mana floats. MTG-763 and MTG-764 have Linear issue URLs. Loopflow
  reported the ordering writeback queued because it could not read the
  Linear credential.

## MTG-758 sync onto main

Keep the MTG-758 plan and concept review at their active Graph paths. The
MTG-734 versions remain in main at `60c5947856`, and both Tasks' decision
notes are retained here. The combined ledger keeps main's grouped-declaration
witness for Forge's `testMustAttackRequirement` and all 71 new MTG-758 rows.

## MTG-758 Empower, Omen and FRA choices

- Use the printed entry replacement from Oath of Gideon and the printed
  once-per-turn play permission from Kess in local scenarios. Use The
  Theorist and Ajani Resolute for the nontoken Jace and non-Jace loyalty
  comparisons. Preserve the counters, ability offers, and zone outcomes
  while using their own printed loyalty abilities.
- Crafty Cutpurse needs token-creation redirection to another controller.
  Keep the four-player fixtures for Garruk, Jiang and Master of Barbs out
  of scope under the planned multiplayer boundary. The generated Master
  of Barbs text check is an upstream engine assertion.

## MTG-758 HOB choices

- Use catalog cards for equivalent companions. Where the source's printed
  interaction matters but its card is absent, install that effect in the
  scenario. This covers Pyromancer's repeatable tap ability, Blood Pet's
  sacrifice mana, the Staff wearer's first-target and dies triggers, and
  the simultaneous destruction of artifacts and creatures. Use Giant
  Koi's Islandcycling for the creature-card-in-hand control.
- Keep native skipping enabled. Explicitly complete the mana output choice
  when the native fixture presents it. Retain the standard response window
  for the Azog, Flameshape and Wizard's Staff sequences.
- MTG-766 uses a pre-batch trigger-doubling regression and a passing
  sacrifice control. The issue has an assigned Linear ID. Loopflow reported
  the ordering writeback queued because it could not read the credential.

## MTG-758 VOW and recent-set choices

- Use Glasspool Mimic for the creature-front modal card, Great Ugly-Looking
  Goblin for the sorcery Adventure, and Hero's Downfall for generic creature
  destruction. Preserve the independent Arsonist target choices with Ajani
  as the planeswalker and use a local animated Equipment for the Lizard
  Blades type-layer case. The Scavenger Regent scenario starts after the
  Hideaway choice and models the free cast during the land's activation.
- Brine Comber's bestow case and Cemetery Illuminator's morph case need
  their named mechanics. The ordinary Aura and Adventure cases have active
  witnesses.
- Keep the Mechanist Thopter failure under MTG-767. Its printed animation
  adds Construct where CR 205.1b calls for replacing the creature subtype.
  Changing the card program moves the content digest used by Academy demo
  manifests. Linear assigned the issue and Loopflow queued its ordering
  writeback when the local credential read failed.

## MTG-652 kickoff assumptions (made for review)

- **Engine rules producers vs. card-language `Effect` variants**: Expose the
  three CR 509.3a–d effect routes as `Game` / `ZoneEntry` rules producers
  (`make_creature_block`, `make_attacker_blocked`, `ZoneEntry.blocking` with
  `create_token_blocking` / `create_tokens_blocking` /
  `move_onto_battlefield_blocking`, mirroring `create_token_attacking`), rather
  than adding speculative unused `Effect` variants to `managym-state` before
  authored cards require them.
- **State hash version**: Keep `MATCH_STATE_HASH_VERSION = 42` by omitting
  empty `orphaned_blockers`, `already_blocked`, and `already_blocking` in
  `CanonicalCombat` and `None` `ZoneEntry.blocking`, so ordinary games retain
  byte-identical digests across conformance receipts, Academy fixtures, and
  `Engine Budget`.

## MTG-652 concept review 1 choices (headless, for ship-review)

- Q1 → 1a: effect-added blocks act only after the blocker declaration
  completes. The plan's pre-declaration tracking (`already_blocked`,
  `already_blocking`, offer and Academy slice changes) is dropped. Alternative:
  keep it for symmetry with `already_attacking`. It was passed over because the
  CR leaves the case undefined and no card needs it, and adding fields later
  needs no migration.
- Q2 → 2a: engine verbs plus directed tests, no authored card. Alternative:
  one card per route.
- The kickoff's hash note now covers one field: only `orphaned_blockers` is
  hashed (skip-if-empty), and the version stays 42.

## MTG-652 sync with main

Keep the MTG-652 plan and concept review at their active scratch paths.
The MTG-660 plan and HOB 3 concept review remain in `467329fd19`.

## MTG-652 implementation choices

- Capture effect-created block triggers at the mutation. `process_game_events`
  records predicate matches and counterpart controllers while the event is
  current. Priority setup retains stack placement and target choices.
- Keep `create_token_blocking` as the single new public entry helper. Use
  `PermanentId` at the method boundary and resolve it to an exact `ObjectId`
  in the pending `ZoneEntry`. Engine unit tests use the private batch path for
  cards and multiple tokens. Validate entering pairs on the completed batch
  after control refresh so simultaneous departures have the same outcome in
  either proposal order.
- Use the current CR 506.3e citation for defending-player restrictions on
  entrants. The existing-creature verb keeps the planned live-defender scope.
  Blockerless effects test whether a creature is still attacking and unblocked.

## MTG-652 concept review 2 (realign, headless)

- Q1 make_creature_block on a creature already blocking a different live attacker: took 1a (return false). Alternatives 1b (fix 510.1d damage split + Observation here) and 1c (keep, note for first card) passed over. Ship-review decides.
- Q2 orphaned_blockers in the match-state hash: took 2a (keep version 42, skip-if-empty) conditional on identical Engine Budget digests; otherwise bump (2b). Ship-review decides; irreversible once replays record against it.

## MTG-652 compression

The declaration gives each blocker one attacker. Keep the existing attacker order and each attacker’s blocker order. Its first blocker carries the blocked transition. The existing one-live-attacker limit and version 42 hash decision still apply.

## MTG-652 publication sync

Keep the block-trigger plan, QA and tour at the active scratch paths. Main
at `60c5947856` retains the Academy retirement versions. Keep both Tasks’
decision notes.


## MTG-652 ship-review (headless)

- All 27 PR #773 CI checks passed on `076ce28c45`.
- Verified paired CI `Engine Budget` (run `47499510211`, job `145610182162`,
  candidate `076ce28c45` vs reference `142f2748d`): PASS, all 4 digests
  identical (`bench_steps` 27,006.5 → 26,184.2/s [-3.04%], `bench_search` total
  80.996 → 83.186 s [+2.70%], worst reply 1.914 → 1.960 s [+2.41%]). Per-seed
  deltas are uniform (+2.63% / +2.84% / +2.69%) with zero trajectory shifts,
  reflecting cumulative `main` drift since `142f2748d` (PR #772 already
  measured -1.26% / +1.11%) plus small combat/entry additions; MTG-652 adds 0
  bytes to `GameState` (`CombatState` is boxed), removes nested `Vec`
  allocations from `BlocksAssigned`, and deletes Scene's temporary blocker
  `HashSet`.
- No code or copy issues found to fix inline; no deferred findings cleared the
  bar for speculative backlog Tasks (multi-block kept as a one-click `data-lf`
  action on the page).
- Kept the three headless defaults (Q1 → 1a single live attacker per blocker,
  Q2 → 2a `MATCH_STATE_HASH_VERSION = 42` with skip-if-empty
  `orphaned_blockers`, Q3 → 3a post-declaration effect routes), all marked open
  for Jack Heart on `.lf/scratch/ship-review.page.html`.
- Refreshed `.lf/scratch/tour.yaml` at `076ce28c45`, compiled
  `.lf/scratch/ship-review.html`, and advanced to delivery.

## MTG-758 sync with MTG-652

Keep the catalog census plan and concept review at their active scratch paths.
Keep both sets of decision notes. The MTG-652 plan and concept review remain
in main at `0f43790005`.

- Pass 8–9: the Valakut coverage Task c4e93d is MTG-768 (identifier assigned; Linear push still queued on a credential error). Witness and ledger row cite it.
- Pass 8 stand-ins: Splendid Reclamation for Scapeshift, since the scenario depends on simultaneous entry and not on sacrifice. Ravenous Giant stands in for Bloodgift Demon and Crude Bent Blade for Diabolic Edict. Mirkwood Pathmaker, a land-count CDA, stands in for Nightmare's Swamp count, and Luminous Rebuke for Terminate.

- Pass 11: XMage `AlteredEgoTest.copyXCreature` expects a 3/3 (X of the copied Endless One is 0). CR 107.3m (2026-11-06) says an entering object's replacement that refers to X reads the X chosen for the spell that became it, so Altered Ego cast with X=3 copying an X creature gets 3 + 3 counters. The witness asserts the CR result (6/6) and the row's summary records that the CR supersedes XMage. Revisit only if an Oracle ruling says otherwise.

## Pass 12 topic selection (MTG-758)

Older topic methods were selected by probing every non-`single/` XMage test
method whose name contains a catalog face name (`.cache/mtg-758-probe/topic.py`).
Rows were added where the named catalog card is the scenario's subject. Excluded
as filler: substring hits on generic words (`redirect`, `unsummon`, `retrieve`,
`disenchant`, `unravel`, `splinter`, `copyartifact`, `boltbend`) and methods whose
subject is an unauthored card that only borrows a catalog card (Borg Queen
assimilate, Falkenrath Gorger madness, Soulfire Grand Master with Searing Blood,
Tamanoa/Spirit Link damage batches with Ajani's Pridemate and Arc Trail, expend
mentor with Gnarlid Colony, Unsettled Mariner with Felidar Cub). XMage AI
variants of Etali share the manual scenario's witness. Reversible: add rows
later if review wants the filler methods recorded as needs.

## MTG-758 ship-review (headless)

- Fixed one small doc drift inline in `b3c244ba77`: updated `.lf/qa/external-scenarios.md`
  from "six lines" to "seven lines" (and added the stale-row check under `Break it`)
  to match `scripts/external_census.py` and `managym/README.md` after `9ceaa00641`.
- Updated PR #778's body with the full hit-rate and divergence breakdown requested by
  concept-review finding `b2` and the Task brief: 71 / 1,838 (3.9%) dedicated XMage
  files (4 subjects with only `out-of-scope` rows), 135 / 1,838 (7.3%) kickoff
  estimate including topic methods, why the per-card rate is low, 0 divergences fixed
  here, all 5 filed `coverage` Tasks (`MTG-763`, `MTG-764`, `MTG-766`, `MTG-767`,
  `MTG-768`), and the 2 CR-over-XMage rulings (*Altered Ego*, *Muldrotha*).
- Verified zero edits under `managym/src/`, `managym/state/`, or `managym/cards/src/`.
  CI `Detect Changes` skipped `Engine Budget` (run `47509720902`, job `145642055178`),
  confirming zero hot-path, allocation, or digest impact. Remaining PR #778 CI checks
  were still running at ship-review; merge remains gated on green CI.
- Filed zero new Tasks: all 5 divergences already have `coverage` Tasks with
  reproducing ignored witnesses, stale-row detection shipped in `9ceaa00641`, and
  the neighbouring `needs` slug pairs / manual topic selection stay dropped.
- Built `.lf/scratch/ship-review.html`, refreshed `.lf/scratch/tour.yaml` at
  `b3c244ba77`, and advanced to delivery; questions 1–2 remain open on
  `.lf/scratch/ship-review.page.html` (1: landing as one 48-file PR vs splitting
  XMage/Forge; 2: keeping the 2 CR-over-XMage rulings and generic dummy substitutions).

## MTG-766 kickoff (headless)

- Chose to precompute `#[serde(skip)] additional_triggers: Option<usize>` on
  `TriggerSourceSnapshot` during `snapshot_trigger_sources` and
  `graveyard_departure_sources` (gated by `StaticKinds::trigger_doubler` inside
  a single `BoardScan`), reusing the sole `Game::additional_trigger_times`
  evaluator while the pre-batch board is intact.
- Passed over snapshotting active `AdditionalTriggers` grantors into a parallel
  `TriggerDoublerSnapshot` list evaluated post-batch: that would duplicate
  `StaticScope` matching (`Attached`, `AttackingYou`,
  `AttackingEnchantedPlayer`, `Asker::Source` predicates) and still require
  pre-batch evaluation of `AdditionalTriggers.condition`. Reversible inside
  crate-private `managym/src/flow/triggers.rs` if future event-filtered doublers
  (e.g., *Teysa Karlov*, *Gandalf the White*) need event-dependent matching.
- Kept `attached_permanent_or_departed` in `managym/src/flow/statics.rs` so
  direct non-batch `move_object` + `process_game_events` callers and existing
  unit tests retain their live fallback when `additional_triggers` is `None`.

## MTG-766 concept review (headless, plan stage)

- Reversed the kickoff's choice to keep `attached_permanent_or_departed` and the
  `lki.permanent` fallback in `additional_trigger_times`. With the count frozen
  on look-back snapshots they are a second, fixture-only answer to the same
  rule. Assumption: no gameplay departure bypasses `commit_event_batch` (plan
  root cause 4; every non-batch `move_object` under `managym/src` is in a test
  module). The sacrifice control witness is the check. Reversible, crate-private.
- Forge precedent read from `master`, not the census pin; Phase precedent not
  established.

## MTG-766 concept review (headless, built, `d7c985e3c0`)

- Both review targets met; advanced. Phase precedent read from its default
  branch through the GitHub API (`types/events.rs`, `LatchedTriggerDoubler`):
  it latches doublers before the instruction, as XMage and Forge expect.

## MTG-766 ship review (headless, pass 1)

- PR #780 (`3c5dca30d2`) passed all 27 CI checks (run `47516109589`), including
  `Engine Budget` (PASS, all 4 digests unchanged; +6.18% search total / +4.61%
  worst reply / -3.12% steps vs `142f2748d` on AMD EPYC, matching `main`'s
  inherited `91fa97c740` delta of +6.65% / +5.61% / -4.57% on AMD EPYC).
- Dropped all four outside findings (`f1` event-filtered doublers, `f2` eager
  counting on doubler boards, `f3` standalone lethal-combat / mixed-batch tests,
  `f4` Python QA omissions) and advanced to delivery.

## MTG-768 kickoff (headless)

- Probed `managym/state/src/ability.rs`, `managym/src/flow/triggers.rs`,
  `managym/src/flow/resolution.rs`, and `managym/cards/src/fra.rs`
  (`roiling_canopy`): `Except::Triggering` already exists and is wired through
  trigger-time (`frame.is_none()`) and resolution-time (`frame.is_some()`)
  intervening-if evaluation, interchangeability walking, ability descriptions,
  and catalog tokens. No new `managym-state` variant or engine change is
  needed.
- Chose to construct `ObjectSelector::Each { except: Some(Except::Triggering), .. }`
  directly in `managym/cards/src/zen.rs` (matching `fra::roiling_canopy`)
  rather than adding a new helper constructor to `managym/state/src/ability.rs`
  for only two cards in the catalog, avoiding a workspace-wide recompile and
  keeping the diff scoped to `managym/cards/` plus content-digest fixtures.
  Reversible at any time if more cards adopt the pattern.
- Chose to also align Valakut's `TriggerCondition::EntersTheBattlefield`
  subject from `TriggerSubject::another_you_control` to
  `TriggerSubject::you_control` (matching Oracle text "Whenever a Mountain you
  control enters" and `fra::roiling_canopy`), so Valakut triggers on itself if
  a continuous effect gives it the Mountain subtype as it enters while leaving
  ordinary non-Mountain entry unchanged. Reversible in one line in `zen.rs`.

## MTG-768 concept review of the plan (headless)

- Engine path verified in source: `excluded_objects` resolves `Except::Triggering`
  through `permanent_object`, which returns `None` once the entering Mountain
  has left. XMage (`OtherThanEnteringPredicate`, 5) and Forge (`GE6` then
  `!TriggeredCard GE5`) give the same outcomes.
- Assumed the "Valakut is itself a Mountain" witness should use
  `tla.energybending` instead of a forced modification, and that "Valakut
  enters as a Mountain" needs no test until Prismatic Omen exists (CR 611.2c
  keeps Energybending from reaching it). Both reversible in the test file.
- No irreversible question. Nothing blocks implementation.

## MTG-768 ship review (headless, pass 1)

- PR #782 (`85bc791c2c`, CI run `47523218864`) passed 25 checks including
  `Engine Budget` (job `145683962186`, PASS, all 4 deterministic digests
  identical; −3.04% steps / +4.94% search total / +4.07% worst reply vs
  `142f2748d` on Intel Xeon 6975P-C, matching merge-base `main` `6819b1f63e`
  at −3.31% / +4.05% / +2.72% on the same runner class; residual +0.27 pp steps /
  +0.89 pp search total sits inside 0.69% ABBA sample spread, with zero edits
  to `managym/src/` or `managym/state/`).
- Diagnosed the 1 failing CI test in `Integration (ubuntu-latest, model)` (job
  `145683962161`): `tests/model/test_decision_memory.py::test_decision_memory_distinguishes_previously_colliding_bindings[numeric_binding]`.
  Confirmed unrelated to Valakut (`catalog_tables` vocabulary is `sorted(set(pairs))`
  and bit-for-bit identical to `main` `6819b1f63e` at 6,738 embedding rows;
  `numeric_binding` has a `2.384e-7` float32 residual on macOS ARM64 against
  `atol=1e-7` after `6819b1f63e` shifted `torch.manual_seed(221)`'s draw, and
  Linux x86_64 rounding on `westus2` dipped below `1e-7`). Filed `infra` Task
  `198217` (`task_198217d5c76043589322a515f4b482c5`) for a durable fix; PR #782's
  CI check is left to rerun / `ci-fix` in delivery.
- Dropped the other five outside findings (`f2` manual receipt chain already
  tracked by `MTG-753`; `f3` `TriggerSubject::you_control` tracked by ledger row
  `withPrismaticOmen`; `f4` mana-tap unfolding matches `fra.roiling_canopy`;
  `f5` response-target unfolding covered by QA; `f6` Academy browser table
  untouched).
- Refreshed `.lf/scratch/tour.yaml` at `85bc791c2c`, compiled
  `.lf/scratch/ship-review.html`, and advanced to delivery; Question 1
  (confirming `TriggerSubject::you_control`) remains open on the page.

## MTG-296 concept review 1 (plan)

- Assumed the ability-text gap ("another" missing from the generic `TargetClause` sentence) stays out of MTG-296 and goes to `ship-review` as a deferred finding, since rewording moves recorded offer labels. Reversible: fold it in if a person wants the text fixed with the rule.
- Assumed a failing sole-creature Diaochan test means an engine fix in this Task (CR 115.3), not a narrower test.

## MTG-296 ship-review (headless)

- Built `.lf/scratch/ship-review.page.html` and compiled `.lf/scratch/ship-review.html`; updated `.lf/scratch/tour.yaml` to `ef9fad122e`.
- Filed deferred finding `f1` (generic `TargetClause` description in `managym/src/agent/ability_description.rs` omitting `"another"`) as Task `0b8f4b` in wave `engine` (saved locally, pending Linear sync due to credential read error on `mini-heart`). Dropped `f2` (`target_is_source` stack/player fallback — CR 115.5 covers stack self-targeting, no catalog card reaches it) and `f3` (pre-existing QA harness rough edges already documented in `.lf/qa/engine.md`).
- Zero production engine/state/catalog bytes changed (`ptk.rs` and `target_authority_tests.rs` are `#[cfg(test)]`), so zero hot-path, allocation, or digest impact. Base `main` (`6819b1f63e`, run `47521577125`, job `145678943126`) passed `Engine Budget` against `142f2748d6` with 4/4 identical digests (`29,926.8 -> 28,937.2/s` steps, `72.729 -> 75.673 s` search total, `1.723 -> 1.770 s` worst reply). PR #784 (`ef9fad122e`, run `47524504970`) has 7 checks passed and 0 failing, with `Rust Tests`, `Engine Budget`, and remaining jobs still in progress (deferred to CI). Advancing to deliver.

## MTG-296 sync with main

- Kept the active MTG-296 plan, review pages and tour at their existing paths. The MTG-768 versions remain in main history, and this shared log retains both Tasks’ decision notes.

MTG-756 uses two split plies, a four-of-sixteen-world probe, the MTG-720 full tree's 114-Command confirmation allocation, and 24 fresh four-leg deals. The preregistration freezes the contrasts and cost matching before scoring.

MTG-756 uses Etude 0.5.3 for admission and the repository lock for execution. For the first width-64 submission, the scoped R2 prefix and the shared launcher's full run list were both empty. The client used an empty local records directory for that verified state, avoiding the unrelated experiments in the named bucket.

MTG-756 resume (2026-12-05 14:30 UTC): calibration `evals-7a3e01cc60e2` and the seed-40931 mirror-backup retry `evals-e865289d38c8-2` are queued behind other experiments on shared mini-r2. When calibration finishes, run `.cache/mtg756/timing.py` on it, pick the S2 world count whose mean-time ratio to loose is inside [0.90, 1.10] (closest, less work on ties), then queue `JACE_PHASE=confirmation JACE_OPPONENT=loose JACE_WORLDS=<n>` from a committed revision. Queue with `--source .cache/mtg756/retry-source` because the full records dir triggers `tournament_conflict` against the failed screen. The local .venv was emptied at 14:10 UTC and rebuilt with `uv sync --locked --extra artifacts --extra evaluation --extra mlx --extra dev`.

MTG-756 review-and-publish treats the timings and four-deal screens as a reviewable report, not a finished strength comparison. Calibration and the diagnostic retry were still queued at review. Leave the decision to iterate at experiment-review and preserve the frozen study settings.

MTG-756 L4 placement (2026-12-05 16:21 UTC). Use the frozen loose-flat opponent for the champion replication as well as width 64. Treat the request for open slots as permission to share existing Colab L4s within the USD 20 ceiling. At `a95282eee5`, Etude 0.5.3 quoted a new rental for each width, with no price until assignment. The third listed Colab machine, `3ae718653764`, was still starting with an unobserved CU rate. Resume with a fresh quote and the live experiment run list. CUDA calibration must supply each width's match before fresh confirmation on the same L4 hardware.
