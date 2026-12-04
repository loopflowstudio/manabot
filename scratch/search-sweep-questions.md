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

From concept review 2 (2026-12-03 03:26), headless defaults taken for pass 4:

12. **Academy presets replaced now** from laptop latency plus the rescored agreement table (incl. β 0.01/0.02, α 0.002), citing `search_sweep.md`. Alternative: hold until paired strength exists; passed over because the current presets are unmeasured at this engine's budgets.
13. **Revises 10:** arena finalists draw open-deck worlds from Academy's `physical_search_worlds`, so strength measures the search Academy runs. Nothing has been played under the teacher's sampler.
14. **`prior_floor` is a `LocalSearchConfig` field** (default 0, omitted when 0). Becomes hard to change once a rental records registrations — confirm at ship-review.
15. **Apple Silicon without MLX uses CPU, not MPS;** MLX joins `play-runtime` under the darwin-arm64 marker.
16. **Publish with strength pending** behind admission Task `2fb07f` if it has not landed by ship time.

Pass 4 choices from the rescore and implementation:

17. **Show Quick (16×12) and Thorough (128×12)** at alpha 0.02 and beta 1. Both matched the deep target's mode at every sampled position and use the regularization frozen for strength evaluation. The 64-world arm remains a GPU finalist.
18. **Use the registered Etude compute class to identify pooled seats.** Default-zero floor settings serialize exactly as they did before. Arena action draws share Academy's sampler, and the audited teacher keeps its historical draw stream.
19. **Share complete-offer encoding between raw choice and offer analysis.** A single widened action capacity per analysis batch preserves the next choosers' legal offers.

From concept review 3 (2026-12-03, at `bc25c4cad`), headless defaults for pass 5:

20. **Pooled arena seat records `sampling: "physical_deal"`** (new literal value, required for pooled seats, refused by the teacher; default stays `compatible_prior`). Alternative: keep `compatible_prior` and rely on the source digest — passed over because the stored name would then mean two samplers. Frozen once the GPU run records registrations — confirm at ship-review.
21. **Pin Academy/arena equivalence with one parity test**, not a shared helper or a `SearchConfig.prior_floor` field.
22. **Built-in "Search N" random-playout bot rename filed as its own Task** (`d6e1ed`).

23. **CPU target parity allows a `1e-7` absolute tolerance.** The two float32 preparation paths differed by about `9e-10` on Quick's target. World digests, branch seeds, searched offers and the sampled action compare exactly.

From concept review 4 (2026-12-03, at `2ae72c761`), no findings; two ship-review choices with recommended defaults:

24. **Keep `sampling: "physical_deal"`** as the stored spelling; it freezes when the GPU run records its first registration. Alternative: rename before the rental.
25. **Publish now with strength pending behind MTG-681** (reaffirms 16). Alternative: hold the PR until the 24 matches run.

26. **Keep the teacher's NumPy hand distribution with the MLX belief backend.** MLX is its only consumer after the arena adopted Academy's physical-deal sampler. The teacher source digest now includes that implementation file.

From QA (2026-12-03):

27. **Closed decklists disable Search in setup and clear a chosen search**, rather than choosing Open automatically when a preset is picked. The server already refuses Search on closed lists. Alternative: switch decklists to Open when Search is chosen. Passed over because that is a hidden side effect on another control.

28. **Size Academy's rollout action axis to fit the root's complete offers.** The rollout keeps this layout across plies. A later position that exceeds the widened layout raises the native capacity error.

From the performance pass (2026-12-03):

29. **Use the incumbent full-support depth-12 laptop positions for software comparisons.** Require a repeatable 3% larger-budget rollout gain before replacing legal softmax. The depth-40 budget and strength comparisons are separate measurements.

30. **Hold the paired arms at Quick's budget and vary beta alone.** Both arms
    use 16 worlds, depth 12, alpha 0.02 and a 0.01 floor against the same raw
    width-64 policy. The latency comparison uses the paper's alpha and beta,
    rounds up worlds per legal offer, and times the full budget after an
    interactive attempt hit the decision ceiling.

31. **Use the shared jobs prefix for rental inputs.** The first RunPod
    worker received the source and corpus but its per-experiment storage
    prefix gave the checkpoint a missing URL. It was cancelled before play.
    The retry uses the shared prefix and a USD 4 reservation under the
    original USD 5 experiment ceiling.

32. **Declare the two measured beta arms directly in the paired schedule.**
    Arbitrary budgets belong to offline prefix scoring. The CPU parity check
    selects Quick by its full registered settings from the actual schedule.

33. **Keep the Wave rename and ML research graph outside this PR.** The two
    Wave commits remain in branch history. Publish the search changes and
    their QA evidence against the current `main`.

34. **Compare the champion at 256 rows per forward on both arms.** The first
    L4 run completed all nine compact timings and ran out of memory in the
    padded 1,000-row warmup. Keep the full search budget and the normal
    compact Flame measurements. Reduce the forward batch only in the matched
    comparison and use a fresh job address to preserve the first run.

35. **Use three timed pairs for the champion.** The five-pair comparison
    reached its 30-minute limit. Use the untimed trace pass as warmup and
    save each comparison as it finishes. The positions, rollouts, depth,
    precision, and 256-row cap stay the same.

36. **Keep Command tracing opt-in per rollout.** The matched comparison records
    each vector step in slot order, including the historical `-1` for inactive
    slots. Timed runs use the same decision function with tracing disabled.

37. **Recommend the measured full-support budget for offline GPU search.**
    The L4 timings support a latency estimate for this preset. The paired
    playing-strength estimates apply to the width-64 Quick-budget beta arms.

38. **Keep the measured per-offer presets.** Existing `worlds` budgets map to
    rollouts per searched offer in Custom. A separate `rollouts` target rounds
    up after pruning, so changing offers can never give one a different
    number of paired worlds.

39. **Keep the benchmark's native time totals comparable.** Read all step
    and encode seconds from the profiler, including snapshot loading. Nest
    the load's native timings under the load phase for the Flame chart.
