# MTG-788 Design: Targeted State Re-Injection & De-Noised Value Calibration

**Exploration record:** [explore.html](explore.html) · [feedback-fable.md](feedback-fable.md) · [feedback-astra.md](feedback-astra.md)  
**Prior evidence:** [tla_frontier_snapshots.md](../../experiments/reports/tla_frontier_snapshots.md) · `origin/jack-heart/better-v` commit `1a9d996c4` (`experiments/reports/value_calibration.md`, `experiments/value_calibration.py`)  
**Scope boundary:** Matchup / card-file / cross-set curriculum lives in `MTG-787`. This task owns **state-level re-injection and value/tactical diagnostics** inside a fixed deck population; composition with `MTG-787` comes later once each axis proves out.

## 1. Settled Direction & Trade-Offs

We build an **additive series** in Python (zero Rust changes: `VectorEnv.slot_metadata(mask)`, `batch.clock_readings["game-turn"]`, and `RestoreOptions.shuffle_libraries` already exist in `managym`). Every training arm is real `w384l8` self-play judged primarily on **512-game held-out H2H win rate** against a matched fresh control, paired with a lean, real-game value-resolution lens ported from `1a9d996c4` that explains *where* `V` actually changed (never substituting proxy scores for H2H).

### Why we cut the Round 3 2×2 and redesigned Lever A (Fable + Astra review catches)
1. **Independent shuffles for `V` targets (not CRN):** Sharing one shuffled library across siblings lowers variance of *action differences* (`Q(A) - Q(B)`) but **raises** variance of the *mean* (`V` target) because all siblings repeat the same draw luck, and positive half-covariance breaks split-half `GapMSE`. Lever A uses **independent** `RestoreOptions.shuffle_libraries(sibling_seed)` per sibling.
2. **Critic must train on ALL restart roots (fixing unanimous-root bias):** Under `filter_scope="actor_critic"` (`damped_policy.py:285`), a unanimous `K=4` group (`[1, 1, 1, 1]`) has RLOO advantage `0.0` and is dropped by the top-25% `|A|` filter. `V` then trains *only* on roots where siblings disagree (`[1, 1, 1, -1]` → `75%`), biasing a true `90%` state toward `~71%` and worsening the existing `+9.5 pp` hellbent underconfidence.
3. **Full outcome credit on restart rows (`value_lambda=1.0`):** `replace_root_targets` writes the sibling mean to root rows only (~10 of 16,384 rows); non-root restart rows currently decay terminal outcomes at decision-clock `value_lambda=0.8` (~1.2% weight 20 decisions back). Restart trajectories must carry `value_lambda=1.0` outcome targets (or explicitly separate restart critic `value_lambda=1.0` from fresh `0.8`) so restarted games densely supervise `V`.
4. **Uniform bank sampling (not `critic_residual` PLR on fixed hidden hands):** `shuffle_libraries` keeps the opponent's hidden hand fixed. Because `1a9d996c4` proved the largest residuals include irreducible hidden-hand bombs/sweepers, `critic_residual` PLR replays extreme hidden hands and lets `V` memorize them. Sample uniformly over observable board-filtered roots.
5. **Test contested midgame alongside late game:** Dec 1 (`1a9d996c4`) showed late game is already `46%` of decisions (`Brier 0.108`, `0.025` in the last decile), while contested midgame (`T2–7`, `15% ≤ p32 ≤ 85%`) had `r = 0.426` and `19.0 pp` de-noised RMSE. Step 0 measures `GapRMSE` by progress decile on our `w384l8` parent for `$0`, and Wave 1 tests both **late restarts** and **contested midgame restarts**.
6. **Defer sidecar Pairwise-CE forks (Lever B), 120-board sharp-combat bank (1B), online CRN `GapMSE` (1C), combined 2×2 arm, and backward schedule (Piece 4) until Wave 1 reads out:**
   - Naive `16–32 roots × 2 moves × N=4–8` is `128–512` continuation games/update against `~90` fresh games (~10× over budget), `N=4–8` labels have `~20 pp` SE (making unclipped BCE outside `collection_kl`/`tau` fire huge gradients on coin flips), and per-decision `DeclareAttacker` requires whole-declaration handling for lethal.
   - A single-seed 2×2 cannot resolve 2–3 pp interactions against ~2.2 pp 512-game SE and ~3 pp seed variance.

## 2. First Increment — What to Build

### Piece 1 — Lean Real-Game Value Lens (ported from `1a9d996c4:experiments/value_calibration.py`)
- **Offline multi-rollout value probe (`manabot/eval/value_lens.py` or `experiments/value_lens.py`):**
  - Samples `32–64+` independent held-out roots (one per game, stratified across game-progress deciles and observable T2–7 contested states).
  - Uses **independent pilot draws** (`N_pilot = 16`) to define the contested slice (`15% ≤ p_pilot ≤ 85%`) separately from **independent scoring halves** (`p_A, p_B`, `16 + 16` independent `shuffle_libraries` + policy seeds) so selection noise never biases `GapMSE = E[(V - p_A)(V - p_B)]`.
  - Reports: split-half `GapRMSE`, correlation `r`, big-miss rate (`|V - p32| > 20 pp`), sign-flip rate (`<35%` vs `>65%`), progress-decile curve (`0–100%` game-weighted), and conditional slices from `1a9d996c4` (ahead-on-board vs hellbent opponent, behind-on-board + ahead-in-hand).
  - Supports caching parent-policy `p32` rollouts to compare critics on identical roots, plus optional self-policy continuations when a candidate diverges significantly from the parent.
  - Note: engine turns count half-turns; convert to full turns via `(turn + 1) // 2` everywhere.
- **Online training telemetry (zero extra games):**
  - Log game-weighted **normalized-progress (`0–100%`)** critic error on fresh completed games (never raw elapsed-turn single-game Brier, and never split-half `GapMSE` on correlated siblings).
  - Log snapshot accounting on every update: `unique_roots`, `roots_reaching_critic_loss`, `unanimous_groups`, `fresh_learner_rows`, and `snapshot_learner_rows`.

### Piece 2 — Redesigned Lever A (`SnapshotBank` + `targets.py` + `damped_policy.py`)
- **Observable board filter (`manabot/training/rollout/snapshots.py`, `collection.py`):**
  - Populate `CaptureDecision` with observable board fields read via `vector.slot_metadata(mask)` right before capture: `full_turn = (meta.turn + 1) // 2`, `min_life = min(meta.life)`, `life_diff`, `board_counts`, `action_kind`, `phase`, plus policy entropy from the current wave.
  - Add a serializable `BoardFilter` on `CapturePolicy` (zero lookahead / zero survivorship bias: e.g., late/low-life `full_turn >= 6 or min_life <= 10`; contested midgame `2 <= full_turn <= 7` and observable non-blowout board/life range).
- **Independent sibling shuffles + uniform bank draw (`snapshots.py`):**
  - Add `sibling_branch_mode: Literal["none", "independent_shuffle"] = "none"` on `SnapshotConfig`. When `"independent_shuffle"`, each sibling `i` in a `K`-branch group receives its own deterministic seed `RestoreOptions.shuffle_libraries(seed_i)` drawn from the bank RNG.
  - Add `"uniform"` draw mode (no `critic_residual` PLR prioritization over fixed hidden hands) and keep `horizon=None` (true terminal rollouts), `replay_fraction=0.20`, `fresh_floor=0.80` (20% episode starts; verify actual row share via logged `fresh_learner_rows`).
- **Unbiased critic training on all restart roots + full outcome targets (`targets.py`, `damped_policy.py`):**
  - Keep **all** restart root rows (including unanimous `K=4` groups with RLOO `A = 0`) in critic training even when `filter_scope="actor_critic"`, without forcing them into actor selection.
  - Support `restart_value_lambda: float | None = None` (set to `1.0` in Wave 1 arms) so non-root rows in restarted complete games carry full terminal outcome supervision instead of decaying at `value_lambda=0.8`.
  - Note on `K=1` vs `K=4`: `K=1` bypasses `replace_root_targets` completely; Wave 1 holds `K=4` fixed across restart arms (and leaves `K=1` ablations for Wave 2 if restarts win).

## 3. Verification & Experiment Ladder

### Headless local verification (before any GPU spend)
- Unit tests covering:
  1. `BoardFilter` serialization, resume digest compatibility, `(turn + 1) // 2` conversion, and zero-lookahead filtering via `slot_metadata`.
  2. Independent sibling `RestoreOptions.shuffle_libraries` seeds (distinct per sibling, deterministic across resume).
  3. Unanimous `K=4` root retention in critic training under `filter_scope="actor_critic"` (verifying `roots_reaching_critic_loss == unique_roots * K`, actor filter unchanged).
  4. `restart_value_lambda=1.0` applied only to snapshot-sourced trajectories while fresh trajectories keep `value_lambda=0.8`.
  5. Piece 1 split-half `GapMSE` estimator invariance (zero bias on synthetic Bernoulli/Gaussian truth, independent pilot vs scoring halves).
- Local `etude train` smoke on CPU (`workers=1`, `streams=4`) + `uv run python scripts/public_api.py check` (keeping exploratory snapshot/lens additions off `PUBLIC_MODULES` until settled).

### Step 0 (`$0`, local / `mini-r2`) — Baseline Lens Read
- Mint one fresh current-`main` TLA+FDN `w384l8` u400 parent with `checkpoint_learner=True` (~$0.90 once, because retained `tla_fdn_champion@65501` lacks `learner.safetensors` and predates `MTG-736`'s vocab expansion, while `fra_vow_curriculum` shifts the deck population).
- Run Piece 1 on the u400 parent checkpoint, split by progress decile (`0–100%`) and contested `T2–7`. Record baseline `GapRMSE`, `r`, hellbent bias, and late-decile error before launching Wave 1. (If late-decile `GapRMSE` is already near zero, record that upfront prediction.)

### Wave 1 — Clean 4-Arm Warm-Adam Screen (200 updates each, `w384l8`, `complete-games`)
All arms fork warm-Adam from the same current-`main` TLA+FDN u400 `learner.safetensors`, pin u401 LR and `tau`, and score **raw** checkpoints (since EMA `0.999` over 200u is still `~82%` parent) at matched updates (`u100`, `u150`, `u200`) and matched active GPU time:
1. `control-a` (seed `S`) — 100% fresh self-play
2. `control-b` (seed `S + 1`) — 100% fresh self-play (measures real seed noise floor)
3. `late-restarts` — 80% fresh / 20% terminal `K=4` independent-shuffle restarts on observable late/low-life boards (`full_turn >= 6 or min_life <= 10`), uniform draw, all restart roots in critic, `restart_value_lambda=1.0`
4. `midgame-restarts` — same clean setup targeting observable contested midgame boards (`2 <= full_turn <= 7`)

**Evaluation (`$0` on `mini-r2`):**
- **Primary:** 128 held-out deals × 4 crossed legs (`512` games/point) H2H vs `control-a` (and `control-b`), pooled over `u100`/`u150`/`u200` with deal-clustered bootstrap CIs; `native-v4` secondary.
- **Diagnostic:** Piece 1 split-half `GapRMSE`, contested `r`, and progress-decile/hellbent slices on the exact same held-out roots.

### Follow-Up Waves (deferred, not built in Increment 1)
- **Wave 2:** Confirm any Wave 1 winner on a second training seed; sweep `K`, replay mix, or `value_lambda` on fresh rows; optionally build and time a properly budgeted, evidence-weighted **Lever B** (forced whole-declaration lethal/combat pairs inside the clipped/damped objective, starting by timing one real `branch_credit` batch).
- **Wave 3:** From-scratch 400u backward-schedule comparison (`fresh` vs `fixed` vs `T>=8 → 6 → 4 → 0%` at matched cumulative replay exposure) if Wave 1 restarts prove out.

## 4. Ordered Implementation Slices (for `kickoff` → `implement`)
1. **Slice 1 (Piece 1 — Value Lens):** Port `1a9d996c4`'s split-half multi-rollout value decomposition (with independent pilot + scoring halves, progress-decile & conditional slices) into a clean module + CLI/eval entry point + unit tests.
2. **Slice 2 (Piece 2 — Board Filter + Independent Shuffles + Uniform Draw):** Extend `CaptureDecision` via `slot_metadata`, add `BoardFilter`, `sibling_branch_mode="independent_shuffle"`, and `"uniform"` draw mode to `SnapshotConfig`/`BatchPlan` + unit & resume tests.
3. **Slice 3 (Piece 2 — Unbiased Restart Critic & Telemetry):** Keep unanimous restart roots in critic loss under `actor_critic`, add `restart_value_lambda`, and log `unique_roots`, `roots_reaching_critic_loss`, `fresh_learner_rows`, and progress-aligned online critic error + unit tests.
4. **Slice 4 (Experiment Declaration & Smoke):** Add `experiments/state_reinjection.py` (u400 TLA+FDN parent job + Wave 1 4-arm warm-Adam screen + Piece 1 + 512g H2H eval jobs), verify local CPU smoke and `public_api.py check`.

## 5. Delete — Do Not Maintain
- Do not add or maintain `critic_residual` PLR heuristics for this experiment, online CRN split-half `GapMSE`, or a 120-board sharp-combat policy-dependent bank.
- Keep `SnapshotConfig`'s existing `signal` / `group_size` behavior intact for existing tests and frozen `experiments/tla_frontier_snapshots.py` (no breaking API edits on `PUBLIC_MODULES`).
