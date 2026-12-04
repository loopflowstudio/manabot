# MTG-697 questions and findings

## MTG-697 kickoff probes and assumptions (2026-12-03)

### Local probe evidence (`50dd3c8fa9`, M4 Max CPU, Torch 2.15.0)
- **Catalog & rollout dimensions** (`tla_frontier` 134-deck open-decklist corpus, `streams=4, 599 rows`, 16-row chunks):
  - Vocabulary: `4,128` words, `1,727` printed definitions, `2,982` unique printed programs (`p50=46`, `p95=149`, `max=1,155`, `921` programs `> 64` tokens).
  - Per decision: `nodes mean=63.5 (p50=63, p95=86)`, `edges mean=8.0 (E/N=0.13)`, `offers mean=2.9`.
  - Per 16-row chunk: `unique_cards mean=46.1`, `card_gru_steps p50=622, max=622`, `rt_gru_steps p50=68, max=624`.
  - Zero-index repeat rates: `edge_label==0: 88.2%`, `edge_literal==0: 70.4%`, `edge_span==0: 60.4%`, `printed_text==0: 6.2%`.
- **Host preparation (`prepare_rows`, M4 Max):** `0.173 ms/row` inference, `0.269 ms/row` learner (`bind_rows=0.177`, `prepare_card_batch=0.105`, `pack_nodes=0.008`). `cProfile` over 1,280 rows recorded 2.3M Python calls (`prepare_nodes`: 63% including 4,590 per-scene `read_numeric` calls; `prepare_card_batch`: 28% including `prepare.py:pack()` looping 622 steps in Python). Note `damped_policy.py:350-360` times `admitted.rows` inside `track("Forward and loss")`, so RunPod EPYC's ~5.1× slower single-thread CPU accounts for ~1.35 ms/row of Scene's reported `1.71 ms/row` learner forward.
- **Batch amortization (`16` vs `64` rows, M4 Max CPU):** `unique_cards` stays `37 → 37`; `card_gru` drops `0.422 → 0.104 ms/row` (4.06×), total learner fwd+bwd drops `3.71 → 1.34 ms/row` (2.77×), inference fwd drops `0.879 → 0.365 ms/row` (2.41×).
- **Killed optimization:** Hoisting `self.source`/`self.target` to `[N, D]` in `SceneBlock` would compute `63.5` rows instead of `8.0` (`E/N=0.13`), increasing matmul FLOPs ~8×. Dropped.
- **`torch._dynamo.explain`:** `encode_program_tokens` breaks at `packed_gru` (`nn.GRU`); `encode_batch + readout` has zero non-SDPA graph breaks, but `SceneBlock.forward` passing `lengths: tuple[int, ...]` would trigger per-batch tuple guards under `torch.compile(dynamic=True)` unless replaced with `num_games: int` and a bucketed `max_nodes: int` upper bound.

### Reversible choices made for `ml-review`
1. **Rust `_ScenePreparer` with contiguous dtype slabs** (`managym/src/scene/prepare.rs`) over pure Python/NumPy optimization in `manabot/scene/input.py`, keeping column layout dynamic so MTG-698 merges cleanly.
2. **Leave shared `damped_policy.py` untouched** (no learner-side prefetcher change) unless Pass 2 L4 profiling shows host prep remains >5% of active update time, avoiding a shared-training CUDA+MLX obligation.
3. **Fresh paired L4 equal-time comparison** (2 Scene + 2 v11 seeds, `checkpoint_every=25`, 134-deck TLA frontier corpus, 64 held-out TLA deals via `tla_trophy_deals` = 256 crossed games/pair) over reusing R11 v11 controls (50-update spacing, cross-host variance). Defaulting matched batching to `streams=16, rows=16` for 1:1 MTG-609 continuity unless Pass 1+3 shows a wider matched setting (`streams=64, mb=64`) is decisively better for both families.
4. **Budget ceiling:** `≤ USD 18` total across Passes 1–4 (inside the USD 25 autonomous limit).

## MTG-697 realign after concept review `7ab41bf4e` (2026-12-03)

Headless run took the review's recommended answers (reversible until scoring): (1) 64 deck-disjoint held-out pairs (indices 0..73 minus 5, 6, 8, 15, 26, 27, 30, 35, 38, 49) for every panel; (2) 16-stream recipe is the only strength arm, wider settings are throughput probes; (3) equal time anchored on v11 u200/u400, one-sided 5% window, dense raw milestones. Surfaced in plan "Open questions for review".

## Sync onto main

Kept the MTG-697 plan, review, and probe notes. The earlier MTG-609 scratch notes remain in the predecessor task's Git history.

## Pass 1a verification

- Started from `d3115ac63`. Shipped the strength declaration and CPU scorer as one reviewable pass. The next pass owns the same-host harness and CUDA evidence.
- `verify_plan.py run --base d3115ac63aa462086f9be9be5511ed55d00eeeba` passed 221 focused checks in 11.393 seconds. Ruff, the public API check, and `etude check` also passed. Directed Scene checkpoint, train-mode parity, self-play, and package-boundary checks passed 58 tests in 16.26 seconds. CUDA parity was skipped on the Mac.
- Local Etude smoke with two streams completed one Scene update and published raw u1 (`0704416370a57361ee08607187a9087e0c97bb8ecdcc0d65ba3db1c7dcf202f3`). The experiment worker reopened it on Torch CPU and verified four of four Command replays for held-out deal 0 against `native-v4`. This was a wiring check outside the strength panels.
- The checkout's Etude 0.5.1 can check and train locally. The launcher database requires 0.5.3 or later. `uv run --no-sync --with 'etude-sdk[s3,eval]==0.5.3' etude` read the L4 on-demand listing without changing the project lock. The read-only quote against `r2://manabot/jobs` hung and was stopped after about two minutes. L4 placement is unverified. Spend was USD 0.
