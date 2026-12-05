# MTG-744: Fix eager Scene GRU critic CUDA BF16 collection-vs-learner parity at w160l8

- **Base revision:** `5f44ebdc4834886f0618a8a5c3abe1e1e563fdea` (`main` at kickoff); frame-aware base `31a2adc5c3`. Pass 3 synced to `879aee0a37` at `0e0055e996`.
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

**Candidates:** A ordered program-span pooling (`ec0fa7e995`), B cuDNN TF32 off scoped to BF16 stages and restored by `runtime.scoped` / `torch_forward_context` (`18acdd2843`), C float32 final critic MLP (`f8acd8e1aa`), and float32 node column projections inside CUDA BF16 autocast (Pass 3).

**Blackwell probe (`dfb732b853`, [evidence](mtg-744/blackwell.md), [maxima](mtg-744/blackwell-maxima.tsv)).** Matched weights, 27 comparisons per cell. Frames off: A+B+C passes all three controls (max 0.00177). Frames on: frontier 0.00252527 (3/27 over, worst step 0) and grouped 0.00317407 (4/27 over, worst step 1); small passes (0.00169513). Both maxima are post-cast decision 8, cold cache, five-row learner batch `[13, 3, 8, 1, 15]`. Legal log-prob max 0.000108 across all arms. Repeat drift on A+B+C: 0 for logs, 4.77e-7 for values (base 0.015625). The single arms do not show all three are necessary.

**Node attribution (`d980c3dd40`, [evidence](mtg-744/blackwell.md#node-column-attribution)).** The saved frames-on frontier pair reproduced bit-for-bit, including the 0.00252527 critic error. Aligning the first object-column linear's output made both the critic and legal log-probs exact. The grouped replay reached a different fused Adam step-1 digest and errored by 0.00159788, within the bound. Its player and object projection substitutions reduced the error by over an order of magnitude. The original 0.00317407 grouped failure and the candidate's CUDA gate and timing remain open.

Upstream change: card frames are on the merged base, so the old exclusion ("frames inherit the fix") is contradicted; both layouts are in scope.

## Source of truth

- `manabot/backends/torch/scene_policy.py`: Scene forward, `pool_programs` span reduction, `encode_nodes`, float32 critic.
- `manabot/backends/torch/precision.py` + `runtime.scoped` + `placement.torch_forward_context`: one owner for BF16 stage switches, restored on exit including exceptions.
- `tests/training/test_scene_self_play.py`: the permanent collection-vs-learner oracle (three controls × layouts, regrouped batches, cache states, steps 0/1/3).

## Affected surfaces and consumers

- Internal only; nothing in `PUBLIC_MODULES`.
- v11 `ActorCritic` BF16 runs inherit B (v11 packed-GRU control: −2.17% median, faster in all six pairs).
- Evaluation via `placement.torch_forward_context` gains a restore.
- Docs: `manabot/backends/README.md` and `docs/training.md` describe the precision used by the candidate.

## Operational boundary

- **Parity (CUDA BF16, eager Scene GRU):** legal log-prob and critic value `<= 0.002` on all three controls × both layouts, cold/partial/warm caches, same/five-row/one-row learner batches, Adam steps 0, 1, 3. Within-mode drift reported separately.
- **Throughput:** paired, order-alternated, warmed, synchronized phase timing on one allocation, with spread and peak memory; ranges spanning zero are "inconclusive". Controls: frontier frames-on (new), small learner, v11 packed GRU. Full-game throughput and process-cold startup are unmeasured and reported as such.
- **GPU budget:** Task total ≤ USD 1.50 on `bench-rp-pro6000` short runs. Both rentals were deleted and cost about USD 0.33 in total by the launcher estimates. Their maximum unsettled charges sum to USD 1.38983334. Check settlement before another launch. Launcher home: `.runs/mtg744/launcher`.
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
- Before shipping: temporary arm runners and copied baseline methods in `.lf/scratch/mtg-744/` leave the diff. Captures, checksums and receipts remain tied to the revisions that produced them.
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

3. **Done** — `d980c3dd40` attributed the frontier failure. The grouped replay's different digest prevented the probe's conditional gate. Candidate `a59a1cf721` puts the shared column projection in float32 under CUDA BF16. The exact checkpoint check covers both frame layouts.

### Pass 4 (next): gate and time the committed column change

1. Confirm budget in `.runs/mtg744/launcher`. Carry forward the Pass 3 frontier fixture and the two grouped digests. Rerun the original grouped seed and step-1 capture if the stored digest can be recovered or reproduced. Preserve the discrepancy if the original weights remain unavailable.
2. Run the actual candidate against the retained frontier entry and the six-control acceptance matrix. Run the permanent CUDA tests in `tests/training/test_scene_self_play.py`, including the projected dtype check. Preserve all maxima and within-mode repeat drift with digests. Do not condition the acceptance matrix on reproducing the original grouped digest.
3. On that allocation time the baseline against the committed candidate. Restore baseline node arithmetic alongside the other baseline methods so the arms differ on column precision. Include the frames-on frontier, small learner and v11 controls. Record spread, peak memory, deletion, and cost.
4. Remove temporary attribution, parity and timing runners once the evidence is retained. Stop for review if a new counterexample requires graph-wide reduction changes or CPU checkpoint exactness to be relaxed.

## Review targets

The next review passes when:

1. A Blackwell replay names the operation whose aligned substitution removes the frames-on critic failure on both historical pairs. The frontier is attributed. The original grouped step-1 digest and failure remain an unresolved review item if the weights cannot be recovered.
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
