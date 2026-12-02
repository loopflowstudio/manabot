# MTG-659 (PR 2): Offline Hand Prediction Over Public Facts vs. Own-Decision Keyframes

PR 2 of the `belief-and-search` Track 2 belief/memory plan, stacked on PR 1 (`MTG-558`, minimal viewer-safe public fact log at `50fa91531`).

## User-Visible Outcome & Done When

Derived from `.lf/wave/belief-and-search/GOAL.md` (*viewer-safe opponent hand and deck belief models, public between-decision event streams, and hidden-world search that improve playing strength and decision inspection*):

We answer PR 2's kill-gate question on identical strong `w160l8` closed self-play replays (with `heuristic` as the weak-tell control):

1. Does conditioning `OpponentHandPredictor` on history improve held-out multiset hand NLL per unknown card over current-observation `none`, both globally and on the four pre-registered tactical slices (`open_mana_response`, `suspicious_combat`, `missed_land_or_screw`, `explaining_away`), while beating matched-stratum `history_shuffled` controls?
2. Does **`keyframes_plus_log`** (reused own-decision `O_1..O_t` keyframes + lightweight `_public_groups` header/role-definition/pass/scalar P-frames with zero intermediate `ObjectEncoder` calls) beat **`own_decisions`** and tie **`per_step_boards`** (`4-query raw objects` and `Factored w64l2 ObjectEncoder` with role-tag scatter-add and pairwise nonlinear `(Blocker, Blocked)` ordinal messages)?

**Done when:**
- Internal typed Python wrapper `manabot/belief/public_history.py` cleanly wraps `managym._managym._public_groups` with exact zero-leakage cursor slicing and O(1) zero-`ObjectEncoder` role-definition resolution, verified by focused unit tests.
- Five cleanly forked Torch-only history arms (`none`, `own_decisions`, `keyframes_plus_log`, `per_step_boards_query`, `per_step_boards_factored`) live in `manabot/backends/torch/history.py` behind one small `HistoryArm` interface so any losing arm can be deleted whole in PR 3 without touching the others.
- `experiments/offline_hand_belief.py` generates/reuses identical closed `w160l8` (`LARGE_40902 u2000`) and `heuristic` journals, fits all five arms on identical training roots, and scores all arms on identical held-out roots with exact multiset NLL per unknown card, matched-stratum `history_shuffled` controls, all four pre-registered tactical slices, and paired game-bootstrap 95% intervals.
- `experiments/reports/offline_hand_belief.md` has its opening question/prediction/judgment/cost-cap paragraph committed **before** any scored run, and is finalized with full `w160l8` + `heuristic` results and a clear PR 3 recommendation (whether PR 3 can drop intermediate `PublicBoard` cuts in Rust).
- `uv run python scripts/public_api.py check` and `tests/test_package_boundaries.py` pass with `tests/public_api.json` unchanged.

## Acceptance Check (Demo)

End-to-end headless smoke check verifying all five arms, all four tactical slices, history-shuffled controls, and paired game-bootstrap intervals on identical closed games:

```bash
uv run --no-sync python -m experiments.offline_hand_belief run \
  --policy heuristic --games 24 --held-out-games 8 --steps 40 \
  --device cpu --seed 0 --out /tmp/mtg659-smoke
```

Expected output:
- Plays/reuses 24 train + 8 held-out closed TLA trophy games once into `/tmp/mtg659-smoke/heuristic/`.
- Trains all 5 arms (`none`, `own_decisions`, `keyframes_plus_log`, `per_step_boards_query`, `per_step_boards_factored`) on the identical extracted trajectories.
- Prints a global + turn-bucket + 4-tactical-slice table showing `physical`, each arm's exact multiset NLL/card, each arm's `history_shuffled` NLL/card, paired game-bootstrap 95% CIs (`arm - none`, `arm - history_shuffled`, `keyframes_plus_log - own_decisions`, `keyframes_plus_log - per_step_boards_*`), and sampled-hand materialization rate.
- Writes `/tmp/mtg659-smoke/heuristic/scores.json` with exact finite numbers and 100% schema integrity.

Full scored benchmark (committed report in `experiments/reports/offline_hand_belief.md`):
- Same command (or Etude L4 CUDA job under `$15` cap) on `--policy w160l8` (600–1,200 train games, 128 held-out games, 2,000 steps/arm) and `--policy heuristic` (1,200 train games, 128 held-out games, 2,000 steps/arm).

## Source of Truth

- **Public between-decision stream:** PR 1's `managym._managym._enable_public_facts` and `_public_groups` (`managym/src/agent/public_facts.rs`, `managym/src/agent/public_facts/groups.rs`, `managym/src/python/observation_batch.rs`).
- **Closed game replays:** `managym.recording.GameRecord` JSONL shards replayed through `manabot.belief.deck_gameplay.replay_closed_game`, generated from TLA trophy pools (`experiments/data/mtg409/pools-v2/corpus.json`, train fit vs. held-out splits) using:
  - Strong policy: `LARGE_40902.player(2000)` (`tla_trophies_colab_500k_v2/w160l8@40902` u2000, `dim=160, layers=8, heads=8`, 27,688,498 bytes, sha256 `26ff27b7...`, verified cached in `~/.etude/cache/` and loading cleanly via `load_checkpoint` on HEAD).
  - Weak-tell control: `managym.Heuristic(max_actions=64)`.
- **Targets & multiset likelihood:** Existing `manabot.belief.hand_prediction` (`HandConditions`, `HandInputs`, `hand_conditions`, `physical_hand_nll`, `hand_likelihood`, `draw_hidden_hands`).

## Key De-Risking Findings (Verified by Probes)

1. **`w160l8` checkpoint loads cleanly on HEAD (inference compatibility path):**
   - `experiments/collection_overlap.py:5` noted `LARGE_40902 u2000` fails strict resume training, **not** inference loading. Probed directly on HEAD (`50fa91531`): `LARGE_40902 u2000` (`dim=160, layers=8, heads=8`), `V2_MEDIUM_40901 u400` (`heads=5`), `V2_MEDIUM_40902 u400`, and `MEDIUM_40901 u400` are all cached in `~/.etude/cache/<sha256>-<size>` and load cleanly with `load_checkpoint`.
2. **MPS `live_tokens=True` crashes with PyTorch NestedTensor assert:**
   - Probed directly on M4 Max (`torch 2.15.0`, `mps: True`): `live_tokens=True` raises `RuntimeError: NestedTensorImpl storage must be either CUDA, CPU, XPU or privateuseone but got mps:0`.
   - Fix baked into design: select `live_tokens=True, bucketed_shapes=False` on CUDA/CPU and `live_tokens=False, bucketed_shapes=True` on MPS automatically by device.
3. **Real `w160l8` closed-game census & journal generation throughput (32/32 finished on held-out TLA pools):**
   - Decisions (both seats): median **138**, p90 **241**, max **393** (~69 own decisions/seat).
   - `_public_groups`: median **145.5** groups, p90 **222**, max **301**; stored boards median **126.5**, p90 **190**, max **264**; roles median **155**, p90 **259**, max **383**; passes median **395.5**, p90 **589**, max **752**.
   - Local M4 Max MPS speed for `w160l8` inference (batch=32): **9.40 s/game** (CPU `live_tokens=True` 8 threads: **24.23 s/game**). At 600–1,200 games, local MPS would take ~1.5–3 hours just for `w160l8` journal generation, whereas a single Etude CUDA L4 (`rp-l4-s2` / `colab-l4`, ~$0.60–$0.70/hr, `live_tokens=True`) runs both journal generation (~10–15 min) and all 5 arms × 2 policies (~20–30 min) for **< $2 total** (well below the $25 limit). We therefore make `experiments/offline_hand_belief.py` runnable both locally via CLI (for smokes and local repro) and as an Etude CUDA L4 job (`training_jobs()`, `--max-usd 10`).
4. **Zero-`ObjectEncoder` O(1) role-definition resolution verified:**
   - Probed against `ObservationSpans` (`manabot/policy/spans.py`) on live `_public_groups` output: every 1-based `roles["object"]` coordinate maps directly via `ObservationLimits` (`2`, `cards_per_player`, `permanents_per_player`, `stack_objects`) to `semantic_cards`, `agent_permanents['definition']`, `opponent_permanents['definition']`, or `stack['definition']` (17/17 object roles + 1/1 player role resolved with 0 misses), plus `power`, `toughness`, `tapped`, `owner`, and `object_kind` in pure NumPy microseconds.
5. **Exact zero-leakage cursor slicing of end-of-game `PublicGroupSlice`:**
   - In `managym/src/agent/public_facts/groups.rs:156`, a group starts at `first_fact` (a commitment or `Passed`) and is extended only by strictly consecutive `Passed` facts up to `last_fact`. Storing one end-of-game `PublicGroupSlice` per seat per game (~0.63 MB/seat → ~1.5 GB RAM for 1,200 games) and slicing at each root's pre-action `cursor_d` (dropping groups with `first_fact >= cursor_d` and truncating any boundary group with `first_fact < cursor_d <= last_fact` to passes with `fact_id < cursor_d`, recomputing `passers` and `last_step`) is **bit-for-bit identical** to calling `_public_groups(env, layout, viewer, since=0)` live at decision `d`—and guarantees zero future leakage. We will enforce this with an explicit equivalence unit test.
6. **Tactical slice coverage verified on 16 held-out TLA games (3,088 eligible roots):**
   - `open_mana_response`: 28.8%, `suspicious_combat`: 6.0%, `missed_land_or_screw`: 53.0% (narrowed below to early/mid turns 3–6 to isolate genuine land shortage/screw rather than late-game flood), `explaining_away`: 33.6%. All four slices have strong statistical support.

## Architecture & Design

### 1. Internal Typed Wrapper (`manabot/belief/public_history.py`)

Strictly internal (outside `PUBLIC_MODULES`, no `__all__`, zero `torch`/`mlx`/`manabot.backends` imports):

- Enums mirroring `managym/src/agent/public_facts.rs` and `groups.rs`:
  - `PublicGroupKind(IntEnum)`: `PLAY_LAND=1`, `STACK=2`, `DECLARE_ATTACKERS=3`, `DECLARE_BLOCKERS=4`, `CHOICE=5`, `PASS_RUN=6`.
  - `PublicRole(IntEnum)`: `SUBJECT=1`, `TARGET=2`, `PAID=3`, `ATTACKER=4`, `BLOCKER=5`, `BLOCKED=6`.
  - `PublicChoice(IntEnum)`: `NONE=0`, `SEARCHED=1`, `SCRIED=2`, `SURVEILLED=3`, `KEPT=4`, `MULLIGANED=5`, `REVEALED=6`, `COST_PAID=7`.
- Typed immutable dataclasses:
  - `PublicGroupHeaders`: 1D read-only NumPy arrays (`kind`, `actor`, `passers`, `first_step`, `last_step`, `turn`, `choice`, `amount`, `amount2`, `definition`, `first_fact`, `last_fact`, `board`).
  - `PublicGroupRoles`: CSR `offsets` (`[G+1]`), raw `object` (`[R]`, 1-based coordinate), `role` (`[R]`), `ordinal` (`[R]`), plus O(1) NumPy-resolved `definition` (`[R]`, int32), `owner` (`[R]`, int8), `object_kind` (`[R]`, int8: player/card/permanent/stack), `power` (`[R]`, float32), `toughness` (`[R]`, float32), `tapped` (`[R]`, uint8), and pre-matched ordinal pair index arrays (`blocker_pairs`: `[E_blk, 3]` `(group, blocker_role_idx, blocked_role_idx)`, `attacker_pairs`: `[E_atk, 3]` `(group, attacker_role_idx, target_role_idx)`).
  - `PublicGroupPasses`: CSR `offsets` (`[G+1]`), `step` (`[P]`), `seat` (`[P]`).
  - `PublicGroupSlice`: `cursor`, `viewer`, `game_over`, `won`, `tail_closed`, `lands_played` (`[B_pub]`), `headers`, `roles`, `passes`, `board_scalars` (`[B_pub, 16]` float32 public summary: viewer/opp life, hand count, library count, total lands, untapped lands, creature count, attacking count, stack count, `lands_played`, turn/active seat — read directly from `ObservationSpans` with zero `ObjectEncoder` calls), and `boards: managym.ObservationBatch`.
- Entry points:
  - `enable_public_facts(env: managym.Env) -> None`
  - `read_public_groups(env: managym.Env, space: ObservationSpace, viewer: Literal[0, 1], *, since: int = 0) -> PublicGroupSlice`
  - `truncate_public_groups(slice_: PublicGroupSlice, cursor: int) -> PublicGroupSlice` (exact zero-leakage boundary truncation).
- Shared offline trajectory extraction (same module or sibling `manabot/belief/hand_history_data.py` — keep in `public_history.py` if compact, or split cleanly if >400 lines):
  - `TacticalTags` (frozen dataclass of 4 booleans per root: `open_mana_response`, `suspicious_combat`, `missed_land_or_screw`, `explaining_away`, plus `opp_untapped_lands` and `opp_total_lands` for stratum-matched history shuffling).
  - `SeatHistoryTrajectory`: one seat's complete own-decision `ObservationBatch` (`[D_seat]`), each own decision's pre-action `cursor` (`[D_seat]`), the seat's end-of-game `PublicGroupSlice`, and its sampled `HandHistoryRoot` entries (`own_decision_index`, `decision_index`, `turn`, `cursor`, `conditions`, `target`, `tags`).
  - `extract_game_history(game, space, *, game_key, rng, roots_per_seat=8, skip_trivial=True) -> GameHistory | None`: replays one closed game **once**, capturing both seats' own-decision batches, per-decision cursors (via incremental `_public_groups` cursor tracking), viewer-safe `TacticalTags`, and end-of-game `PublicGroupSlice` before reading privileged opponent hands.

### 2. Five Cleanly Forked Torch History Arms (`manabot/backends/torch/history.py`)

Design discipline (per MTG-609): **one top-level arm dispatch (`create_history_hand_predictor(arm, space, config)`), zero nested `if arm == ...` inside forward paths.** Each arm is a self-contained `nn.Module` subclass implementing `encode_seat_roots(encoder, seat_traj, root_indices, card_definitions) -> Tensor | None` (`[R, K, D]` with `K = 4, D = 64`), so any arm can be deleted whole in PR 3.

Shared pieces:
- **`ObjectEncoder` helper (`manabot/backends/torch/policy.py`, NOT in `__all__`):** add two clean internal methods on `ObjectEncoder` (leaving `ActorCritic` and `tests/public_api.json` 100% untouched):
  - `embed_raw_objects(obs: Prepared[Tensor]) -> tuple[Tensor, Tensor, Tensor | None]` (returns pre-attention `state.objects`, `state.validity`, `state.definitions` from `_gather_object_embeddings`).
  - `encode_objects_with_delta(obs: Prepared[Tensor], object_delta: Tensor) -> tuple[Tensor, Tensor, Tensor | None]` (adds `object_delta` onto pre-attention `state.objects` before `_attend_objects`, so `per_step_boards_factored` injects role tags + pairwise ordinal messages before the 2 `GameObjectAttention` layers!).
- **`TransformerHistoryAggregator(d_model=64, nhead=4, num_layers=2, num_slots=4)`:** shared `full → K=4` causal sequence aggregator with learned recency/turn-delta embedding and `K = 4` learned readout queries attending over all history tokens strictly preceding each root (`last_fact < root.cursor` or `own_idx <= root.own_idx`). One forward pass per seat produces `Z_r: [4, 64]` for **all** sampled roots of that seat simultaneously!
- **`HistoryHandHead(width=64)`:** extends `HandHead` so each candidate card queries `Z_t: [B, 4, 64]` via 1-layer cross-attention (`z_card: [B, C, 64]`) plus pooled `z_global: [B, 64]`, with **zero-initialized output projection** so every history arm initializes to the exact physical-deal distribution at step 0. When `Z_t is None` (`none` arm), it runs the exact baseline `HandHead`.

The five arms (all `D = 64`, `K = 4`, `w64l2` `ObjectEncoder` on `O_t`):

1. **`none` (`NoneHistoryArm`):**
   - Returns `Z_t = None`. Uses only `O_t` through `ObjectEncoder(w64l2)` + `HandHead`.
2. **`own_decisions` (`OwnDecisionsArm`):**
   - Encodes the seat's own natural decision observations `O_1..O_max` once through the shared `ObjectEncoder(w64l2)` (bounded to last `MAX_KEYFRAMES = 64` own decisions before each root; median full game has ~69/seat).
   - Pools each keyframe's objects with 4 learned `AttentionReadout` queries (`[4, 64] -> [64]`) + turn/recency features, then runs `TransformerHistoryAggregator` with causal mask `j <= root.own_decision_index` → `Z_t: [R, 4, 64]`.
   - Zero between-decision stream, zero `_public_groups` reads.
3. **`keyframes_plus_log` (`KeyframesPlusLogArm`) — I-frame + P-frame synthesis:**
   - **I-frames:** Exact same reused own-decision `O_1..O_max` keyframe tokens as `own_decisions` (zero extra `ObjectEncoder` calls; each anchored at its `cursor_j`).
   - **P-frames:** For every public group `g` strictly before `root.cursor` (handling boundary group pass truncation cleanly without leakage!):
     - Header MLP over `(kind, actor, choice, first_step, last_step, passers, turn, amount, amount2, revealed_definition, pass_count, board_scalars[board])`.
     - Role encoder over `roles` using shared `SemanticCardEncoder` `definitions[role.definition]` + `role_emb` + `owner_emb` + `object_kind_emb` + `[power, toughness, tapped]` — **zero `ObjectEncoder` calls on commit boards**.
     - **Pairwise nonlinear ordinal messages** on `(Blocker, Blocked)` and `(Attacker, Target)` matched-ordinal pairs: `MLP([e_src, e_dst, e_dst - e_src])`, pooled into the P-frame token.
   - Chronologically interleaves I-frame and P-frame tokens by fact timestamp (capped to most recent `MAX_TOKENS = 256` tokens before the root if a rare marathon game exceeds 256), adds `IFRAME`/`PFRAME` type embeddings, and runs `TransformerHistoryAggregator` → `Z_t: [R, 4, 64]`.
4. **`per_step_boards_query` (`PerStepQueryBoardArm`) — 4 action-conditioned queries over raw object embeddings:**
   - Encodes every commit board `b` (strictly before `max_root.cursor`) via `ObjectEncoder.embed_raw_objects(prepared_boards)` (**no `GameObjectAttention` layers** on intermediate commit boards).
   - For each group `g` on board `b`:
     - Scatter-adds `role_emb[role]` onto the raw board objects at `roles.object - 1` (remapped via `object_map` when bucketed on MPS).
     - Computes **pairwise nonlinear ordinal messages** on `(Blocker, Blocked)` and `(Attacker, Target)` pairs from those raw board object embeddings (`MLP([h_src, h_dst, h_dst - h_src])`) and scatter-adds onto both endpoints.
     - Forms **4 action-conditioned queries** from the group header + pooled ordinal messages + `lands_played`, cross-attends over the role-tagged raw objects (`[N_obj, 64]`), projects `[4, 64] -> [64]`, and runs `TransformerHistoryAggregator` → `Z_t: [R, 4, 64]`.
5. **`per_step_boards_factored` (`PerStepFactoredBoardArm`) — Factored `w64l2` `ObjectEncoder` ceiling:**
   - Exact same pre-attention role-tag scatter-add + pairwise nonlinear `(Blocker, Blocked)` / `(Attacker, Target)` ordinal messages as `per_step_boards_query`, **then** passes the role-tagged commit board through the 2-layer `GameObjectAttention` stack (`ObjectEncoder.encode_objects_with_delta`), pools with the same 4 action-conditioned queries, and runs `TransformerHistoryAggregator` → `Z_t: [R, 4, 64]`.

**Training minibatch structure (critical speed win):**
- Sample `games_per_step = 4` independent games (1 seat per game, up to 4 roots per seat = 16 roots/step, `prefixes_per_row = 2`, matching `HandBeliefTraining` effective batch size = 32 prefixes/step).
- Each sampled seat encodes its history sequence **once** and shares it across its 4 roots via causal masking in `TransformerHistoryAggregator` (~4× fewer board encodings per step with zero future leakage and 4-game minibatch diversity).
- Exact same loss as `hand_prediction_fit.py`: hidden-hand-size-weighted Rao-Blackwellized random-prefix cross-entropy, AdamW (`lr=1e-3, wd=1e-4`), grad clip 1.0, matched step count across all 5 arms.

### 3. Pre-Registered Tactical Slices & Controls (`manabot/belief/public_history.py` + `experiments/offline_hand_belief.py`)

Computed strictly from viewer-safe state up to decision `t` (never peeking at opponent's hand):

- **`open_mana_response`:** During viewer's turn (or on the immediately following turn), opponent has `>= 2` untapped lands and passed priority at least once with `>= 2` untapped lands while holding `>= 1` hidden card.
- **`suspicious_combat`:** On the current board or within the last turn's `DeclareAttackers`, opponent attacked with a creature into a strictly bigger untapped legal viewer blocker (`blocker.power >= attacker.toughness and blocker.toughness > attacker.power`, respecting `flying`/`reach`) while opponent held `>= 1` untapped land and `>= 1` hidden card.
- **`missed_land_or_screw`:** Opponent has taken `3 <= opp_turns <= 6` turns, holds `>= 2` hidden cards, and either `lands_played == 0` on opponent's most recently completed turn (read from `PublicGroupSlice.lands_played`) or `opp_total_lands < opp_turns`.
- **`explaining_away`:** Turn `>= 5`, opponent holds `>= 2` hidden cards, and opponent had open-mana pass activity (`>= 2` untapped lands) at least 2 turns earlier (`t_open <= turn - 2`), so multi-turn history strictly older than the immediately preceding decision constrains what remained unplayed in hand.

**Matched-stratum `history_shuffled` control:**
- Keeps actual `O_t`, true deck, known cards, and physical availability **fixed**.
- Swaps **only `Z_t`** with `Z_{t'}` from a *different held-out game* in the same `(turn_bucket, opp_land_bucket, hidden_size_bucket)` stratum (falling back cleanly to `(turn_bucket, opp_land_bucket)` then `turn_bucket` then any other game when sparse).
- Reports paired game-bootstrap 95% CIs (1,000 game resamples) for every slice + global + turn buckets:
  - `arm - physical`
  - `arm - none`
  - `arm - history_shuffled` (isolates genuine game-specific history signal!)
  - `keyframes_plus_log - own_decisions`
  - `keyframes_plus_log - per_step_boards_query`
  - `keyframes_plus_log - per_step_boards_factored`

### 4. Choices Made for Review (Headless Kickoff)

Recorded in `scratch/questions.md` as reversible choices:
- **Keyframes in `keyframes_plus_log`:** Use strictly viewer's own decision observations `O_1..O_t` (zero extra `ObjectEncoder` calls) rather than adding synthetic `TurnEnd` `ObjectEncoder` frames, because `PublicGroupSlice` already supplies `board_scalars` + `lands_played` at every turn boundary in O(1) NumPy. (Alternative passed over: adding ~15–20 public `TurnEnd` `ObjectEncoder` calls/game.)
- **Temporal aggregator for PR 2:** Shared 2-layer causal Transformer + `K=4` learned readout queries (`full → K` ceiling) across all history arms so PR 2 isolates input/step representation quality cleanly before PR 3 compares `SlotGRU` recurrence. (Alternative passed over: GRU in PR 2.)
- **`w160l8` policy generator:** Use pinned `LARGE_40902.player(2000)` (`tla_trophies_colab_500k_v2/w160l8@40902` u2000, the 500k-game champion anchor). (Alternative passed over: `V2_MEDIUM_40901 u400`.)
- **Full benchmark execution target:** Support both local CLI (`cpu`/`mps`/`cuda`) and an Etude L4 CUDA `TrainingJob` (`--max-usd 10`, expected cost ~$1.50–$2.50) so full 1,200-game `w160l8` + `heuristic` runs finish in ~35–45 minutes on L4 rather than ~3–4 hours on local MPS.

## Affected Surfaces and Consumers

- **New internal modules (no `PUBLIC_MODULES` / `tests/public_api.json` changes):**
  - `manabot/belief/public_history.py` — typed wrapper over `_public_groups`, O(1) role-definition lookup, zero-leakage cursor slicing, tactical slice tagger, shared game history extractor.
  - `manabot/backends/torch/history.py` — five cleanly forked Torch history arms (`none`, `own_decisions`, `keyframes_plus_log`, `per_step_boards_query`, `per_step_boards_factored`), `HistoryHandPredictor`, `train_history_steps`, `evaluate_history_arms`.
  - `experiments/offline_hand_belief.py` — journal generation/reuse (`w160l8` + `heuristic`), 5-arm training & held-out scoring CLI + Etude job definition.
  - `experiments/reports/offline_hand_belief.md` — pre-committed question/prediction/judgment/cost-cap paragraph before scoring, finalized with empirical tables and PR 3 verdict.
  - `tests/belief/test_public_history.py` — unit tests for wrapper, O(1) role resolution, exact cursor-truncation equivalence against live `_public_groups`, zero future leakage, tactical tags, and all 5 Torch arms (forward/backward, zero-init physical parity, causal masking, history-shuffle invariance of `O_t`).
- **Small internal addition to existing module:**
  - `manabot/backends/torch/policy.py` — add `embed_raw_objects` and `encode_objects_with_delta` on `ObjectEncoder` (not in `__all__`; `ActorCritic` and `PolicyInference` untouched).
- **Unchanged consumers verified:**
  - `experiments/hand_belief.py`, `manabot/backends/torch/hand_prediction.py`, `manabot/belief/hand_training.py`, `tests/public_api.json`, `tests/test_package_boundaries.py`.

## Absent and Error States

- **Public facts disabled on `env`:** `read_public_groups` propagates `managym.AgentError` ("public facts are not enabled for this game").
- **Empty history (turn 0 / before first public fact or own decision):** All history arms handle `G = 0` or `M = 0` gracefully without NaN, returning exact zeros for `Z_t` (matching `none` / physical deal).
- **`ObservationCapacity` overflow on any own decision or public commit board:** `extract_game_history` counts and skips inadmissible games/roots cleanly without truncating rows.
- **Foretold / face-down exile / retained selection / infeasible hypothesis roots:** Skipped via `hand_conditions(...) is None`, identical to `extract_hand_trajectory`.
- **Sparse tactical slice or stratum in `history_shuffled`:** Stratification falls back monotonically `(turn, lands, hand_size) -> (turn, lands) -> turn -> any_other_game`; slices with `< 2` games report `n/a` CI instead of crashing.
- **Missing local corpus or `w160l8` checkpoint:** Explicit actionable error naming `manabot.data fetch` / Etude cache lookup (checks `~/.etude/cache/<sha256>-<size>` before downloading).
- **MPS vs. CUDA attention layout:** Never enable `live_tokens=True` on MPS; use `bucketed_shapes=True, live_tokens=False` on MPS and `live_tokens=True, bucketed_shapes=False` on CUDA/CPU.

## Operational Boundary

- **Memory:** 1,200 games × 2 seats × (~0.63 MB public boards + ~0.35 MB own-decision boards) ≈ **2.4 GB RAM**; easily fits in 48 GB (L4) and 128 GB (M4 Max).
- **Sequence bounds:** Cap history prefix per root at `MAX_KEYFRAMES = 64` own decisions and `MAX_GROUPS = 256` public groups (p90 full-game `w160l8` is 222 groups, ~120 own decisions total / ~60 per seat, so >95% of roots suffer zero truncation; report exact truncation share in the experiment output).
- **Compute / cost cap:** Full scored run (`w160l8` + `heuristic`, 5 arms each) capped at **USD 10** on Etude L4 (`--max-usd 10`, estimated ~$1.50–$2.50 actual), or USD 0 locally on M4 Max.
- **Reproducibility:** Deterministic RNG streams spawned from `--seed`; exact same `games.jsonl` and extracted roots shared across all 5 arms.

## Security and Privacy

No auth, credentials, telemetry, outbound user data, or deployment changes. The sole trust invariant is **viewer safety & zero future leakage**: neither `PublicGroupSlice`, `TacticalTags`, nor any history arm may read opponent hidden hand/library cards or future facts (`fact_id >= root.cursor`). Verified by dedicated unit tests. `lf security-review` is not required.

## Exclusions

- No MLX backend parity in PR 2 (Torch-only; deferred to PR 3 after CUDA/offline gate passes).
- No `SlotGRU` recurrent online compression, `VectorEnv` batching, or search-root caching (PR 3).
- No `ActorCritic` integration or RL training (PR 4).
- No Rust engine changes unless an actual bug in `_public_groups` is discovered.
- No deletion of legacy `DecisionLog`, `MemoryStore`, or `policy_history` (held for `0.(Y+1).0`).

## What Goes

- Replaces PR 1's completed `scratch/plan.md` with this PR 2 plan (PR 1's census and verification remain in PR 1's git history).
- No production modules or tests removed in PR 2; the clean top-level arm fork ensures losing history arms are deleted whole in PR 3.

## Passes

### Pass 1: Typed Public History Wrapper, Zero-Leakage Slicing & Trajectory Extractor
- Build `manabot/belief/public_history.py` (`PublicGroupKind`, `PublicRole`, `PublicChoice`, `PublicGroupSlice`, O(1) role-definition & board-scalar extraction, `truncate_public_groups`, `TacticalTags`, `extract_game_history`).
- Add `tests/belief/test_public_history.py` proving:
  1. Exact equivalence between `truncate_public_groups(end_of_game_slice, cursor_d)` and live `read_public_groups(env, space, viewer, since=0)` across every decision of a real TLA game (proving zero future leakage).
  2. 100% role-to-definition resolution on real TLA games including spells, lands, attackers, blockers, and targets.
  3. Clean handling of empty turn-0 slices, capacity overflows, and package boundary tests (`tests/test_package_boundaries.py`).
- **What this proves:** The public stream transport is viewer-safe, leak-free, and fast enough for all 5 arms before any neural code is written.

### Pass 2: Clean-Forked Torch History Arms & `ObjectEncoder` Hooks
- Add `embed_raw_objects` and `encode_objects_with_delta` to `ObjectEncoder` in `manabot/backends/torch/policy.py` (verifying `scripts/public_api.py check` stays 100% clean).
- Build `manabot/backends/torch/history.py` with the 5 cleanly forked arms (`none`, `own_decisions`, `keyframes_plus_log`, `per_step_boards_query`, `per_step_boards_factored`), shared `TransformerHistoryAggregator`, `HistoryHandHead`, whole-game batched `train_history_steps`, and matched-stratum `history_shuffled` evaluation.
- Extend `tests/belief/test_public_history.py` to test every arm on:
  - Step-0 exact physical-deal parity (zero-init head projection).
  - Forward + backward gradient flow through every parameter (including pairwise nonlinear `(Blocker, Blocked)` ordinal MLPs and role embeddings).
  - Strict causal masking (mutating future groups/keyframes produces bit-exact identical logits at earlier roots).
  - Empty-history handling and `history_shuffled` keeping `O_t` fixed.
  - Smoke overfitting on a tiny synthetic tell (e.g., combat/open-mana tell) showing non-`none` arms separate from `none` and `history_shuffled`.

### Pass 3: Offline Benchmark Harness, Pre-Committed Report Opening & Local Smoke
- Build `experiments/offline_hand_belief.py` supporting:
  - Journal generation & disk reuse for both `w160l8` (`LARGE_40902 u2000`, resolving `~/.etude/cache` or Etude input) and `heuristic`.
  - Training and scoring all 5 arms on identical replays, reporting global + turn-bucket + 4-tactical-slice NLL/card, `history_shuffled` controls, paired game-bootstrap 95% CIs, truncation rates, materialization rates, and wall-clock/encoding timings.
  - Both local CLI (`run`) and Etude CUDA L4 `training_jobs()` declaration.
- Commit the opening paragraph of `experiments/reports/offline_hand_belief.md` (question, numeric prediction, refuting result / PR 3 decision criterion, tactical slice definitions, strongest confounds, and $10 cost cap) **before** running the scored benchmark.
- Run the Acceptance Check smoke (`--policy heuristic --games 24 --held-out-games 8 --steps 40`) and `tests/test_public_api_contract.py` + `tests/test_package_boundaries.py`.

### Pass 4: Scored `w160l8` + `heuristic` Benchmark & Final Report
- Run the full scored benchmark on both `w160l8` and `heuristic` (via Etude CUDA L4 under `--max-usd 10`, or local M4 Max MPS fallback if L4 is unavailable).
- Record exact cost, commit SHA, Etude run ID, global + turn + 4-tactical-slice tables, `history_shuffled` deltas, paired bootstrap CIs, and explicit PR 3 verdict (whether `keyframes_plus_log` ties `per_step_boards` so PR 3 can drop intermediate `PublicBoard` cuts in Rust) in `experiments/reports/offline_hand_belief.md`.
- Run full focused validation suite (`pytest tests/belief/test_public_history.py tests/belief/test_public_facts.py tests/belief/test_hand_prediction.py tests/test_public_api_contract.py tests/test_package_boundaries.py`, `scripts/public_api.py check`, `ruff`).
