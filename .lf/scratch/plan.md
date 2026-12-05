# MTG-744: Fix eager Scene GRU critic CUDA BF16 collection-vs-learner parity at w160l8

- **Base revision:** `5f44ebdc4834886f0618a8a5c3abe1e1e563fdea` (`main` at kickoff); frame-aware merge base `31a2adc5c3` (merged at `1cbca20804`). Current `origin/main` `879aee0a37` changes the Torch runtime, `test_scene_self_play.py` and `docs/training.md` (MLX training retired, EMA warmup) — sync before Pass 3 work.
- **Wave:** `ml-research` (verified playing strength & reliable architectures at declared cost)

---

## User-visible outcome

Eager `ScenePolicy` with the packed GRU program encoder (`encoder="gru"`, and shared paths used by `"transformer"` and `"separate-gru"`) computes consistent critic values and legal log-probabilities between rollout collection (`CollectionScope` / `SceneInference`) and learner updates (`Learner` / `ScenePolicy.forward_distribution`) under CUDA `bf16` at equal weights — on the small (64/4/2), frontier (160/8/8) and grouped (160/5/8) controls, **with card frames off and on**, across printing-cache warmth, learner minibatch composition, and before and after fused Adam updates — without regressing Scene training throughput or breaking existing checkpoints.

Downstream Scene training studies (MTG-697, MTG-699, MTG-737, and future Blackwell/L4 runs) stop failing their `0.002` CUDA BF16 collection-vs-learner parity gates intermittently.

---

## Named CUDA controls

| Control | Width / heads / depth | SDPA width | MLP hidden | Init seed |
|---|---|---|---|---|
| small | 64 / 4 / 2 | 16 → 24 | 256 | 509 |
| frontier | 160 / 8 / 8 | 20 → 24 | 1280 | 609 |
| grouped | 160 / 5 / 8 | 32 → 40 | 800 | 699 |

Each gated in both card-frame layouts. Record width, heads, depth, layout, step, row identities and weight digests beside every maximum.

## What the work has taught

**Pre-implementation review (`e85fcf182b`).** "w160l8" named two networks (gate both 160-wide controls); the causal story was over-attributed; graph-wide `embedding_bag` breaks CPU bit-exactness (residual `1` + two `2^-24` messages), so message/readout reductions stay on `index_add`; the oracle must regroup rows and keep the final warm response; precision switches are restored by the context that mutates them; timing must be paired and order-alternated; checkpoint exactness needs a cross-revision fixture. Kept: grouped cuDNN printing encode (per-printing is 26.5× slower), collection cache scoped to `CollectionSession.scope`, no public option.

**Candidates shipped so far:** A ordered program-span pooling (`ec0fa7e995`), B cuDNN TF32 off scoped to BF16 stages and restored by `runtime.scoped` / `torch_forward_context` (`18acdd2843`), C float32 final critic MLP (`f8acd8e1aa`).

**Blackwell probe (`dfb732b853`, [evidence](mtg-744/blackwell.md), [maxima](mtg-744/blackwell-maxima.tsv)).** Matched weights, 27 comparisons per cell. Frames off: A+B+C passes all three controls (max 0.00177). Frames on: frontier 0.00252527 (3/27 over, worst step 0) and grouped 0.00317407 (4/27 over, worst step 1); small passes (0.00169513). Both maxima are post-cast decision 8, cold cache, five-row learner batch `[13, 3, 8, 1, 15]`. Legal log-prob max 0.000108 across all arms. Repeat drift on A+B+C: 0 for logs, 4.77e-7 for values (base 0.015625). The single arms do not show all three are necessary.

**Concept review 2 (`294ff589d4` vs `31a2adc5c3`, `.lf/scratch/concept-review.html`).** All six earlier review targets met for what they measured. The remaining failure is in `encode_nodes` (`scene_policy.py:357-372`): fixing printings and then program states left the frontier node gap (0.01296616); identical prepared batches removed it. CPU replay of the saved tables: all 17 nodes of decision 8 have identical inputs, kind and destination in both batches; both `index_add` calls have unique destinations for that decision — so it is **not** a scatter-ordering race. What differs is the batch size feeding each per-kind `ProjectionLayer` (object-with-frame rows 216 vs 66, 55 features; player 32 vs 10; turn 16 vs 5) and the norms — i.e. batch-shape-dependent GEMM/LayerNorm kernel selection in BF16. Not yet measured on CUDA. A graph-wide reduction rewrite and a frame-specific precision flag are both poor first experiments.

Upstream change: card frames are on the merged base, so the old exclusion ("frames inherit the fix") is contradicted; both layouts are in scope.

## Source of truth

- `manabot/backends/torch/scene_policy.py`: Scene forward, `pool_programs` span reduction, `encode_nodes`, float32 critic.
- `manabot/backends/torch/precision.py` + `runtime.scoped` + `placement.torch_forward_context`: one owner for BF16 stage switches, restored on exit including exceptions.
- `tests/training/test_scene_self_play.py`: the permanent collection-vs-learner oracle (three controls × layouts, regrouped batches, cache states, steps 0/1/3).

## Affected surfaces and consumers

- Internal only; nothing in `PUBLIC_MODULES`.
- v11 `ActorCritic` BF16 runs inherit B (v11 packed-GRU control: −2.17% median, faster in all six pairs).
- Evaluation via `placement.torch_forward_context` gains a restore.
- Docs: `manabot/backends/README.md` (precision section; lines ~534–538 currently over-promise batch-composition consistency) and `docs/training.md` (`### Reduced precision`).

## Operational boundary

- **Parity (CUDA BF16, eager Scene GRU):** legal log-prob and critic value `<= 0.002` on all three controls × both layouts, cold/partial/warm caches, same/five-row/one-row learner batches, Adam steps 0, 1, 3. Within-mode drift reported separately.
- **Throughput:** paired, order-alternated, warmed, synchronized phase timing on one allocation, with spread and peak memory; ranges spanning zero are "inconclusive". Controls: frontier frames-on (new), small learner, v11 packed GRU. Full-game throughput and process-cold startup are unmeasured and reported as such.
- **GPU budget:** Task total ≤ USD 1.50 on `bench-rp-pro6000` short runs; spent ≈ USD 0.17 (estimated; settled bill pending). Confirm deletion after each run. Pass 2 launcher home: `.runs/mtg744/launcher`.
- **Local host:** small shapes, single process, < 2 GiB RSS.

## Security and privacy

No auth, credentials, telemetry or deployment paths change. Rentals use Doppler-injected Etude/RunPod credentials without printing them. `lf security-review` not required.

## Exclusions

- Scene Transformer modernization (MTG-737), Inductor compile (MTG-697), MLX Scene (MTG-700).
- Per-printing encoding (26.5× slower).
- Public API changes; graph-wide message/readout reduction rewrites (would break CPU checkpoint exactness).
- A card-frame-specific precision flag or any new public Scene option.

## What goes

- Atomic `index_add` in `pool_programs` (done), BF16 autocast on the final value MLP (done).
- Before shipping: the temporary arm runner and copied baseline methods (`.lf/scratch/mtg-744/scene_probe.py`, `scene_blackwell.py`, `base_methods.py.txt`) leave the diff; captures, checksums and receipts stay recorded at the revision that produced them.
- Must survive: `SceneGraph` fields and `shuffle_scene`; checkpoint format; CPU float32 outputs of existing checkpoints bit-for-bit across revisions (both layouts); `float32`/`tf32` semantics; `PUBLIC_MODULES` and package boundaries.

## Demo & acceptance check

Local:
```bash
uv run --no-sync --extra dev pytest -qs \
  tests/training/test_scene_self_play.py tests/training/test_precision.py \
  tests/model/test_scene_programs.py tests/model/test_scene_faces.py \
  tests/model/test_scene_vector.py tests/model/test_scene_checkpoint.py \
  tests/model/test_scene_multiplicity.py tests/test_package_boundaries.py
uv run --no-sync python scripts/public_api.py check
```
CUDA (Blackwell):
```bash
uv run --no-sync --with pytest==9.0.2 python -m pytest -qs \
  tests/training/test_scene_self_play.py -k 'train_mode_collection_and_learner_agree and cuda'
```
Passes for all three controls × both layouts, printing per-control maxima with digests.

---

## Passes

1. **Done** — local oracle + A/B/C (`cc6d306aa5`, `18acdd2843`, `ec0fa7e995`, `f8acd8e1aa`); [verification](mtg-744/verification.md).
2. **Done** — matched-weight Blackwell probe + timing + receipts (`dfb732b853`, `294ff589d4`); frames-on counterexamples at 160/8/8 and 160/5/8.

### Pass 3 (next): attribute and fix the node-encoding error, then gate

Delivers a candidate that clears both frames-on controls; teaches which operation inside `encode_nodes` is batch-shape sensitive.

1. Sync onto `origin/main` (`879aee0a37`); carry scoped precision onto the new Torch runtime and self-play test.
2. One Blackwell run (≤ USD 0.50) using the retained captures (`frontier-frames-1-ABC.pt`, fetch from the Pass 2 Etude run's `out/` via `.runs/mtg744/launcher`): record per-kind `ProjectionLayer` outputs (both linears), `column_norm`, `printed_norm`, `text_norm` streams for decision 8 in the 16-row and 5-row batches; substitute one aligned stream at a time and rescore the whole decision. Recreate the grouped step-1 case from its recorded digest before attributing both failures to one op.
3. Fix only where substitution removes the failure. Recommended first try: float32 around the per-kind column projection (and/or its norm) under CUDA BF16 autocast, shared weights, CPU arithmetic unchanged. Gate in the same run: all three controls × both layouts, all caches, singleton batch, steps 0/1/3.
4. Same allocation: paired timing adding a frames-on frontier pair, repeating small learner and v11 controls (fixture currently forces frames off at `scene_probe.py:501`).
5. Retire the probe from the diff (keep receipts/checksums in `blackwell.md`); keep the regression in `test_scene_self_play.py`.
6. Repair the cross-revision checkpoint fixture: write with the frame-aware base `31a2adc5c3`, reopen with the candidate, identical native rows, both layouts; keep historical digests and name the native revision that reproduces the old command (`verification.md:23` now fails at `PackedScenes.from_tables`).
7. Reconcile `manabot/backends/README.md` precision text and `docs/training.md` with the arithmetic actually shipped.

If substitution finds nothing causal in `encode_nodes`, or the fix needs a graph-wide reduction change, stop and block for the exactness decision instead of widening.

### Pass 4 (if needed): release check

Local demo suite, public API, package boundaries, final receipts and rental deletion confirmed.

## Review targets

The next review passes when:

1. A Blackwell replay names the operation inside `encode_nodes` whose aligned substitution removes the frames-on critic failure, on both the 160/8/8 step-0 and 160/5/8 step-1 cases.
2. The shipped candidate passes `<= 0.002` critic and legal log-prob on all three controls × both card-frame layouts, cold/partial/warm caches, same/five-row/one-row batches, steps 0/1/3, with digests recorded — and the permanent test encodes it.
3. Paired timing on the final candidate includes frames-on frontier, small learner and v11 packed GRU, with spread and peak memory; any consistent slowdown is reported against the no-regression criterion.
4. A cross-revision CPU checkpoint fixture (frame-aware base writer → candidate reader, both layouts) matches bit-for-bit, with a working reproduction command.
5. The temporary probe code is gone from the diff; `manabot/backends/README.md` and `docs/training.md` describe only what the gate established; the branch is synced with `origin/main`.

## Deferred findings

- Persisting detached cache vectors for learning — Drop: kept scoped (would cut encoder gradients / go stale).
- Additional seeds per control and a held-out strength panel — Drop for this Task: parity is a fixed-weight execution property; one seed per control establishes the counterexamples.

## Open questions (for a person; defaults taken)

- **Exact CPU reproduction of existing checkpoints across revisions?** Default yes; keeps message/readout reductions on `index_add`.
- **Zero within-mode drift as a separate requirement?** Default: reported, not gated (observed 4.77e-7).
- **Acceptable cost if the final fix still slows small-model learning in every pair** (Pass 2: +0.65% median, +0.40%..+1.75%)? Default keeps "no measurable regression"; a consistent slowdown is reported for a person to accept, not relaxed silently.

## Done when

- On CUDA BF16 (Blackwell), eager `ScenePolicy` with `encoder="gru"` passes collection-vs-learner parity (`<= 0.002` critic value and legal log-prob) on small, frontier (160/8/8) and grouped (160/5/8), with card frames off and on, across empty/partial/warm caches, regrouped learner batches, and before/after fused Adam steps; within-mode drift reported.
- Paired before/after CUDA timing shows no measurable regression for Scene (including frames-on) and v11 BF16, or the slowdown/inconclusive result is recorded within the cap.
- All local Scene, precision, checkpoint (cross-revision, both layouts), stacking, permutation, public-API and package-boundary checks pass.
- No orphaned rentals remain; GPU receipts and costs recorded.
