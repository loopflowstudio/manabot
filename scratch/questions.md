# MTG-677 open choices (headless defaults, for ship-review)

Taken from the concept review (2026-12-03); each uses the recommended answer and is reversible until providers are written against it.

1. **Search contract is batched only** (`evaluate(ObservationBatch)` + `observation_layout()`); the scalar `evaluate(view)`/`fork` loop is deleted. Alternative: keep it for future non-tensor providers (LLM sessions). None exists today; `managym.policy` is unpublished. Hardest of these to change once providers exist — confirm at ship-review.
2. **Confidence-skip is the prior floor leaving one action**; no separate `max(prior) ≥ 0.98` gate, `max_actions`, sequential halving or keep-top-2 unless the sweep earns them.
3. **A finished probe stage survives a later deadline**; a deadline before the first stage still fails. Revises today's discard-all rule.
4. **Paired-deal strength runs on a rented GPU only.** If the launcher stays unreachable (`~/.etude/server` → `mini-heart.local` did not resolve at kickoff), the report publishes laptop latency and offline prefix scoring and marks strength pending.
5. **Cross-game pooling goes through `play_pairings`** as many roots in one `rollout_values` call; no separate arena.
6. Snapshot-only `VectorEnv` loads use `VectorEnv` (`std::thread::scope`), not `rayon`.
7. CUDA bf16 measurements use an 8-aligned checkpoint (`tla_aligned_bf16/screen-ep2@40901` 5×32 or `w384l8`); `w160l8@40902` (8×20) is MLX-only.
8. **Provisional Academy defaults are 16 probe worlds and a 0.01 prior floor.** Keep the highest prior if the floor would empty the simplex. Let the sweep choose measured defaults.
9. **Academy offer analysis uses `read(view)`.** Preserve its viewer-safe raw estimates while search moves to the batch contract. Hosted policy identity pins the artifact and automatic device policy before download. Search evidence records the actual loaded evaluator and precision.
10. **Paired search uses compact physical-prior worlds.** The vector arena shares the teacher's world preparation and uses the NumPy physical draw already used by the MLX teacher on every device. It evaluates the declared budget in one pass, so paired strength measures the completed configuration. Probe deadlines remain part of the Academy experience.
11. **Use the hosted w64 checkpoint for the laptop recommendation.** Its measured workload supports retaining the 16-world probe and 0.01 floor. Compare 16×12 and 64×12 on the same 12 held-out open-deck deals once an aligned checkpoint passes admission. The two planned aligned pins failed before launch. See the report for their identities and errors.
