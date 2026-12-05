# MTG-787 Design: Curriculum Training & Cross-Set Format × Archetype Modeling

**Wave:** `self-play` (cross-set deck-belief model touches `manabot/belief/` & `manabot/backends/torch/deck_hypothesis.py`; keep `belief-and-search` interfaces intact).  
**Exploration record:** [explore.page.html](explore.page.html) ([compiled](explore.html), Rounds 1–2).  
**Shape:** **Additive series** split into parallel keystones:
- **This PR (`MTG-787`, pure Python):** Durable design doc (`docs/curriculum-and-archetypes.md`) + **Slice 1 (Keystone A)** — Multi-format `OpponentDeckHypothesizer` with both **B1** (`K`-prototype mixture) and **B2** (`Color-Profile × M=8 Macro-Strategy`), `infer_archetype`, and the `E0` offline cross-set benchmark harness (`experiments/cross_set_deck_belief.py`) + unit/parity tests. Zero Rust changes; fast CI; immediately unlocks `E0`.
- **Parallel Child Task (`Slice 2 / Keystone B`):** Native weighted/paired `RootRoster` (`group_weights`, `same_group_prob`, live `set_group_weights`) + internal `manabot/training/curriculum.py` (`DeckCell`, `CurriculumStage`, `DeckSchedule` with 10-update linear blending & exact `Counts` resume) + `SelfPlay` continuous integration + `E1`/`E2` declarations.
- **Follow-up Experiment & Integration Tasks:** `E0` offline bake-off (iterate on B2 until `B2 ≈ B1`), `E1` asymmetric 75/25 screen, `E2` `jace`-style nested pools / color-pair ramp, `E3` 2D axis screen, and **Slice 6** North Star integration (`CompetencyGate` + multi-format live `DeckBeliefTraining`). Compute negotiated with the H-100 scheduler (`session_fbc7465573144668badf89cd5aa442f9`).

## Direction & Trade-offs

**Chosen direction — Vision B (Factored Format × Archetype Model & Cell-Gated Curriculum):**
- Recorded direction: target Vision B; *"build both [B1 and B2], with the hope of getting b2 to work as well as b1"*; *"first invest in getting the archetype factoring really strong (probably using the closed decklist predictor system, either offline or from RL) and try to use a relatively simple schedule as a first experiment before jumping all the way into some sort of automated learning progress."*
- **Why not Vision A alone:** keeps deck belief per-set with no cross-set archetype transfer onto new card files (`FIN`, `HOB`). We still take A's weighted/paired `RootRoster` and simple `DeckSchedule` as Increment 2.
- **Why not Vision C now:** online surprise bandits over noisy Magic value residuals risk repeating `tla-plr-vine-rloo`'s regression (`44.9%`); automated learning-progress gating waits until simple schedules (`E1–E3`) beat flat `joint-4set`.
- **Why not Vision D now:** zero-shot deck synthesis for partial sets (`FIN`/`HOB`) and belief-conditioned RL policy inputs tightly couple checkpoints and risk synthetic-deck drift. Both remain clean future extensions on top of a proven `Format × Archetype` model.

## Empirical Ground Truth (`#794` & `deck_belief`)

- `fra_vow_curriculum` (`experiments/reports/fra_vow_curriculum.md`, ~$4.73): `FDN → +VOW → +FRA → +TLA` (4×100u, `w384l8`) showed positive transfer and zero forgetting (`46.3% FDN / 44.4% VOW / 44.8% FRA / 36.1% TLA` vs `native-v4`), while zero-shot `TLA` from `FRA+VOW` plateaued at `16.9%` and jumped to `36.1%` (`70.6%` H2H) after just `25` effective `TLA` updates.
- Three confounds in `#794` to remove: (1) `RootRoster::pair` draws groups uniformly (`1/G`) and independently per seat (`75%` cross-set games, starving `TLA` to `25u` vs `FDN ~208u`); (2) stage boundaries restarted jobs and clamped `lr`/`tau` flat; (3) no simultaneous `joint-4set` control.
- **Early simultaneous-4set benchmark already running (2026-12-05, `session_3d1aae4b62754294a2418a1cf3565e0d`):** `fra_vow_curriculum/uniform-4set@40902` (branch `jack-heart/fra-vow-uniform-4set`, commit `25f9428e7c`, `main@7ecaa35`, `colab-l4-4x-s2`, `~$0.85` CU, `fvc3-*` evals) trains `w384l8` to `u400` with 25% each `FDN/VOW/FRA/TLA` via independent per-seat draws (`group_sizes=(14899, 9633, 5158, 7859)`). This closes confound #3 early at `u400`, while `E1` cleanly isolates matched-format (`same_group_prob=1.0`), asymmetric `75/25`, and continuous `DeckSchedule` at `u800`.
- `OpponentDeckHypothesizer` (`experiments/reports/deck_belief.md`) already beats 64-component Full-Corpus EM on all 21 cells (`-0.082` nats/draw uniform, `-0.075` live, `100%` feasible materialization) using `SemanticCardEncoder` with key-bound per-card residuals. Four frozen 17Lands trophy corpora (`37,549` train decks: `FDN` 14,899, `VOW` 9,633, `TLA` 7,859, `FRA` 5,158) are already in `experiments/data.manifest.json`.

## What to Build

### Increment 1 (Keystone A): Cross-Set `Format × Archetype` Deck Predictor (`E0`)

Upgrade `OpponentDeckHypothesizer` from a single static `Format` to a **multi-format, archetype-factored** predictor while preserving single-format checkpoint compatibility:

1. **Multi-format card-file conditioning:**
   - `SemanticCardEncoder` and keyed residuals (`id_in`, `id_out`, `id_bias`, `copy_id`) index the union vocabulary of definition keys; every forward/sample call takes an active `FormatCards` mask (`F`), projecting `card_in_F`, `card_out_F`, and per-format Dirichlet backoff `prior_F = (seen_copies[F] + α * sem_freq_F) / (seen_total[F] + α)` strictly inside `F`.
   - On an unseen set (`seen_copies[F] = 0`, `keep_F = 0`), predictions flow cleanly through `SemanticCardEncoder(programs[F])` + the cross-set archetype latent `z`.
2. **Two archetype latent architectures (built and compared head-to-head in `E0`):**
   - **B1 — Unconstrained `K`-Prototype Mixture (`K = 16` or `32`):** `ArchetypeHead` maps `(revealed @ card_in_F, gameplay_vec)` → posterior `q(z | e) ∈ Δ^K` over shared archetype embeddings `E_arch [K, D]`, with auxiliary prediction heads onto format-invariant deck statistics (5-color pip shares, land count, mean MV, creature share) + load-balance entropy penalty so `z` does not collapse to set IDs.
   - **B2 — Factored `Color-Profile × Macro-Strategy` (`z = (c, m)`):** Factors color profile `c ∈ Δ^5` (inferred from revealed mana pips/lands, 100% transferable across all Magic) from `M = 8` learned macro-strategy prototypes `m ∈ Δ^M` (aggro, tempo, midrange, control, ramp, spells, sacrifice/graveyard, synergy). Goal: iterate on B2's conditioning/regularization until **B2 matches B1 on zero-shot `TLA` NLL** while guaranteeing non-color strategic transfer and clean cell interpretability.
3. **Deck-level archetype labeling:** Given any complete deck `(deck, F)`, `infer_archetype(model, deck, F)` returns `(posterior, dominant_archetype_id)` so Increment 2's curriculum controller can partition any format's decks into `(format_id, archetype_id)` cells.

### Increment 2 (Keystone B): Native Weighted Roster & Simple Continuous `DeckSchedule` (`E1–E3`)

Keep exploratory curriculum APIs **off `PUBLIC_MODULES`** (`manabot.training.decks` and `manabot.training.rollout.collection` stay patch-clean):

- **Native `RootRoster` (`managym/src/agent/vector_env.rs`):**
  - Extend `RootRoster` with `group_weights: Vec<f64>` (empty = uniform `1/G` back-compat) and `same_group_prob: f64` (`1.0` = matched-format `VOW vs VOW`, `0.0` = independent cross-set).
  - Add live `VectorEnv::set_group_weights(&mut self, weights: Vec<f64>)` so subsequent fresh games use updated weights without restarting streams or breaking `IterationSchedule`.
- **Internal `manabot/training/curriculum.py` (no `__all__`):**
  - `DeckCell(format_id: str, archetype_id: str, decks: tuple[Deck, ...], entry_ids: tuple[str, ...])`
  - `CurriculumStage(name: str, weights: Mapping[tuple[str, str], float], blend_updates: int = 10, min_updates: int = 100, max_updates: int | None = 100)`
  - `DeckSchedule(cells: tuple[DeckCell, ...], stages: tuple[CurriculumStage, ...], same_group_prob: float = 1.0)`
  - Pure function `active_group_weights(schedule: DeckSchedule, state: CurriculumState, update: int) -> tuple[float, ...]` computes linear `jace`-style weight interpolation over `blend_updates` inside one continuous `self_play` run.
  - `Counts` stores optional `curriculum: CurriculumState | None` (omitted via `exclude_if` when `None`) for exact Etude continuation resume.
- **Nested card-pool builder (`manabot/training/curriculum.py`):**
  - `nested_card_pools(pools: Sequence[Pool], sizes: tuple[int, ...] = (90, 180))` constructs color-balanced nested subsets of cards/decks (Ryan Saxe's `jace` `90 → 180 → full` progression) for `E2`.

### Increment 3 (North Star — Intent-Level, Earned After `E0–E3`)

- **`CompetencyGate` (`manabot/training/curriculum.py`):** Replaces fixed `min_updates == max_updates` with intrinsic per-cell readiness signals that do not saturate against `native-v4`: (a) per-cell win rate vs lagged EMA anchor (`u - 50`) stabilizing, (b) per-cell critic explained-variance / calibration floor, and (c) co-trained `OpponentDeckHypothesizer` per-cell Rao-Blackwell NLL slope flattening.
- **Asymmetric unlock & retention:** Advancing stages blends over `10` updates to `75%` newly unlocked frontier cells / `25%` prior retention (tuned by `E1`).
- **Multi-format live `DeckBeliefTraining`:** `DeckHypothesisBuffer` stores per-game `format_id` alongside trajectories so one continuous multi-set self-play run co-trains the factored `Format × Archetype` hypothesizer without perturbing RL weights or RNGs.
- **Future bridge (Vision D hook, out of scope here):** Conditioning the trained `Format × Archetype` generator on `SemanticCardEncoder` programs of partial sets (`FIN`, `HOB`) to synthesize starter decks when no 17Lands corpus exists.

## Constraints & Failure/Recovery

- **Patch-clean `main`:** Do not add fields or methods to `UniformDecks` or `open_collector`'s published signature until settled; pass optional internal `DeckSchedule` into `SelfPlay` (`manabot/training/loops/self_play.py`, internal). Verify with `uv run python scripts/public_api.py check`.
- **RL–belief decoupling:** `DeckBeliefTraining` keeps its private optimizer and forked RNG; RL policy weights remain bit-identical whether belief co-training is enabled or not.
- **Engine & capacity hygiene:** Keep `recover_capacity=True` whenever `FDN` is in the pool; keep `skip_trivial=True` everywhere; never run full-size (`256`-stream `w384l8`) updates on the laptop (measure local fixtures at tiny shapes only; run `E1–E3` on rented GPU).
- **Exact resume:** Saving `(stage_index, stage_entered_update, prev_weights)` in `Counts` guarantees resumed runs compute identical group weights for every update.

## Delete — Do Not Maintain

- **Job-chaining & frozen-`lr`/`tau` stage transitions** (`experiments/fra_vow_curriculum.py:284-295`): replace with single-run `DeckSchedule` + continuous `IterationSchedule` in all new curriculum experiments (keep frozen `fra_vow_curriculum.py` untouched as historical evidence).
- **Flat single-format union assumption** in multi-set deck belief: do not concatenate sets into one unmasked `Limited.of_boosters(["fdn", "vow", "fra", "tla"])` axis (which leaks illegal cross-set cards into proposals).
- **Keep as eval-only baseline:** `manabot/belief/deck_mixture.py` (`ArchetypeMixture` EM) stays as an offline density control in `E0`; do not extend EM for cross-set training.

## Demo & Verification

- **Demo 1 (`E0` Offline Cross-Set Archetype Proof):** Train `flat-semantic`, `B1`, and `B2` on `FDN + VOW + FRA` (`29,690` train decks) and run zero-shot evaluation on held-out `TLA` (`873` decks, `0` TLA decks seen):
  - Command: `uv run --extra artifacts python -m experiments.cross_set_deck_belief --train-sets fdn,vow,fra --eval-set tla --arms flat,b1,b2`
  - Expected result: both `B1` and `B2` beat `flat-semantic` on `TLA` zero-shot IWAE NLL across `K = 0..20` AND beat a color-identity-only ablation within color pairs; `B2` comes within `≤ 0.01` nats/draw of `B1` while aligning `VOW`/`FRA`/`TLA` decks of the same macro-archetype into matching prototypes.
- **Demo 2 (Slice 2 Weighted Roster & Continuous Schedule Parity):**
  - Command: `uv run python -m pytest tests/training/test_curriculum_schedule.py tests/env/test_weighted_roster.py -q`
  - Expected result: matched-format (`same_group_prob=1.0`) produces `0%` cross-set pairings; `75/25` weights match empirical draw frequencies within binomial tolerance; 10-update linear blend reproduces bit-identical draws across Etude stop-and-resume; `uv run python scripts/public_api.py check` passes clean.

## Ordered Slices & Experiment Ladder

1. **Slice 1 — Multi-format `OpponentDeckHypothesizer` + B1 & B2 (`E0` code + offline bake-off, <$1):** Implement format masking, per-format frequency priors, B1 (`K`-prototype) and B2 (`Color-Profile × Macro-Strategy`), and run `E0` (`FDN+VOW+FRA → zero-shot TLA`). Iterate on B2 until `B2 ≈ B1`.
2. **Slice 2 — Native weighted/paired `RootRoster` + internal `DeckSchedule`:** Rust `group_weights` / `same_group_prob` / `set_group_weights` + `manabot/training/curriculum.py` + `SelfPlay` continuous integration + exact resume tests.
3. **Slice 3 — `E1` Asymmetric Expansion Screen (~$8–10, 2 seeds, `w384l8`, u800):** `joint-4set` (25% each from u0) vs `uniform-expanding` vs `asymmetric-75/25` (`FDN → +VOW → +FRA → +TLA`, 10u blend, matched-format). *Go/No-Go:* proves whether expanding + asymmetric retention beats flat 4-set at matched active time.
4. **Slice 4 — `E2` Intra-Set Progression Screen (~$6–8, 2 seeds, `w384l8`, u600 on `TLA`):** `flat-full` vs `jace-nested-pool` (`90 → 180 → full`, 10u blend) vs `color-pair-ramp` (`2 → 5 → 10` pairs). *Go/No-Go:* proves whether intra-set narrowing accelerates learning or raises ceiling.
5. **Slice 5 — `E3` 2D Axis Screen (~$8–12, 1–2 seeds, `w384l8`, u800 across 4 sets):** `joint-flat` vs `set-axis-only` vs `archetype-axis-only` (using Slice 1's winning B2/B1 labels) vs `joint-2D (set × archetype)`. *Go/No-Go:* decides whether North Star needs 2D expansion or 1D set expansion.
6. **Slice 6 — North Star Integration (earned after E0–E3):** Wire winning `Format × Archetype` hypothesizer into multi-format `DeckBeliefTraining` + intrinsic `CompetencyGate` over the proven expansion axis.
