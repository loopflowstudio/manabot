# MTG-787 Plan: Cross-Set Format × Archetype Deck Belief (`E0`)

**Wave:** `self-play`. **Exploration record:** [explore.page.html](explore.page.html) (Vision B chosen).
**Scope of this PR (Keystone A — software PR, no remote GPU launches):**
Generalize `OpponentDeckHypothesizer` across member card files, add B1
(`prototypes`) and B2 (`color_macro`) archetype bottlenecks with `DeckStats`,
implement `experiments/cross_set_deck_belief.py` (`E0`) with Etude
`training_jobs()` / `report()` ready for 1-slot `--rent colab-g4-s8` execution
(`workers=1`, `threads=1`), commit the pre-run opening paragraph of
`experiments/reports/cross_set_deck_belief.md`, and add a cross-set section to
`docs/belief-and-memory.md`. Verified locally via offline/CPU unit tests,
`public_api.py check`, and `--smoke`; remote `E0` runs queue on `colab-g4-s8`
after merge once `mini-heart` returns online.
**Sibling Task (Keystone B):** Child Task `b3846c` owns weighted/paired
`RootRoster`, continuous `DeckSchedule`, and `E1`/`E2` RL curriculum screens in
its own checkout; nothing here duplicates it.

## Settled Direction

- Target Vision B; build both B1 and B2 in `E0`, aiming for B2 to match B1 on
  zero-shot `FDN+VOW+FRA → TLA` NLL.
- Invest first in strong archetype factoring via `OpponentDeckHypothesizer`
  (offline `E0` before live multi-format RL co-training in Slice 6); keep
  `DeckBeliefTraining` and RL training loops untouched in this PR.

## Review targets

The implementation steer in `.lf/prompts/20261205-153051-hA1BBE-steer.md`
supersedes earlier defaults and the pre-run draft protocol where they conflict.

- **Pass 2:** Require an explicit member index whenever there is more than
  one member, including every Torch scoring, sampling, recording and
  archetype entry point. Assert zero target copy total after ingestion in
  every zero-shot arm. Apply member dropout (`0.2`, matched across learned
  arms) only during training. A dropped member uses the same semantic-only
  path as a truly unseen member, with no ID residuals (including on shared
  basics) or empirical counts affecting predictions. Keep stored counts and
  other members unchanged.
- **Pass 3:** Keep land in the 13-column profile but drop it from the macro
  auxiliary loss. Center the seven non-land targets on source-train means,
  scale by reference standard deviations, and return diagnostic predictions
  to the original units. Keep B1/B2 objectives aligned. Add `aux-only` (plain
  linear statistics readout without codes or feedback), scoring with feedback
  disabled, and a residual-only fit (`stats_weight=0`). Test initialization
  loss scale and gradient isolation.
- **Passes 3–4:** Report basic/nonbasic ordered NLL and first-draw CE, using
  the same reveal shuffles and sampled orders. The IWAE loss decomposes into
  the expected basic and nonbasic losses under likelihood-weighted orders
  plus the KL of those weights to equal order weights. Report that correction
  separately so the contributions sum to the aggregate. Report
  within-guild B2 minus color, revealed-only partial-deck R² versus a prefix
  summary shrunk toward source means, marginal usage and per-row sharpness
  entropy, and set-NMI beside a k-means benchmark on true summaries. Use four
  seeds and show per-seed paired deltas. Save and evaluate step 2000 on source
  validation and, for TLA tuning, a fixed ~900-pool subset of unused TLA train
  pools. Reserve the 873 TLA held-out pools for final scoring only.
- **Pass 4:** Keep `format` in every rotation fold. Use fixed `format`, `b1`,
  `b2` and target-native, with no repeated `flat`. Update the pre-run report
  and docs before frozen-corpus scoring. Keep cost caps and the no-launch
  boundary. The smoke does not certify the runtime of the expanded experiment.
- **Post-E0 only:** Stats-bilinear card logits, a color-by-macro contingency
  target, booster rarity priors, and token dropout.

## Probe Findings (Verified 2026-12-05)

1. **Four-set union format & catalog:** `Limited.of_boosters(["fdn", "vow", "fra", "tla"])`
   yields `1,180` unique cards (`width=2062`) with **0 missing catalog programs**
   in `hypothesis_catalog()`. Members are strict subsets (`outside_union=0`):
   `fdn` `286`, `vow` `272`, `fra` `295`, `tla` `347` (5 basics each; 20 total
   overlaps across the four sets).
2. **Corpus fit (all 41,720 decks):** Every `train` and `held_out` trophy deck
   in all four frozen corpora (`fdn` `14,899/1,655`, `vow` `9,633/1,070`, `fra`
   `5,158/573`, `tla` `7,859/873`) fits `Limited.of_boosters([set])` with
   **0 off-booster decks and 0 format issues**.
3. **`managym.card_definitions_json()` schema:** `len(defs) == 2062 == cards.width`,
   indexed directly by `cards.columns`. Every non-land (`1,109/1,109`) carries
   `mana_cost` (`cost: [W, U, B, R, G, C, generic]`, `mana_value`, optional
   `hybrid` on 36 cards, optional `monocolored_hybrid` on 1 card, optional `x`
   on 16 cards). Every `mana_value == 0` card (`71/71`) is a `Land`.
4. **Auxiliary loss scale across the 4 corpora:** Color pip KL vs uniform is
   `0.876 nats` (mean deck pip entropy `0.734`), whereas raw 8-column macro
   variance is `0.00486` (`land` std `0.012`, `creature` `0.056`, `spell`
   `0.059`, `mv_1..5p` `0.066–0.088`). Without reference scaling, raw MSE on
   macro stats would be ~180× smaller than color KL and ~750× smaller than
   `deck_loss`. Scaling each macro residual by fixed `MACRO_SCALES` puts color
   and macro losses on the same `~1.0` scale with zero dataset fitting.
5. **Pinned `main` baseline for parity test:** On `_small_format()` (`8` cards),
   `torch.manual_seed(12345)`, `OpponentDeckHypothesizer(fmt, sem_dim=8, card_dim=16, hidden_dim=32, context_dim=16, dropout=0.0)`
   after 3 recorded decks produces:
   - `identity = "8880d7b18b499bd278be0262132e31a004cbf75f39cf6d342ed6aecc36573a7f"`
   - `next_card` probs = `[0.27922943, 0.32653415, 0.06719028, 0.06834687, 0.06762227, 0.06860965, 0.05444936, 0.06801800]`
   - Single-format parity holds bit-for-bit by keeping `seen_copies: (C,)`,
     `seen_total_copies: ()`, `format_to_trunk = None`, `archetype_head = None`,
     and omitting empty `members` / `None` `archetypes` from serialized metadata
     and `identity` headers, consuming zero extra RNG draws in `__init__`.
   - **Reproducible post-sync anchor for Pass 2:** The original probe did not retain
     its deck rows. Before changing the Torch model, built the checkout's engine
     at `b2c13c8be4` and repeated this seeded constructor with one Torch thread.
     Use the exact count fixture from
     `test_checkpoint_round_trip_and_key_rebinding_for_inserted_card`: an int32
     `[3, 8]` array with columns 0 and 1 set to 4, without the test's later
     parameter overrides. Query an int32 `[1, 8]` zero reveal with capacities
     all 4. Identity
     `b91fec8c98db0455fc6de12bce870d4f826164827213e92bcf258aacfc62500d`;
     probabilities `[0.30835548, 0.36963880, 0.05303968, 0.05402451,
     0.05339321, 0.05426004, 0.05355512, 0.05373323]`. A default save → load →
     save produced identical bytes (SHA-256
     `1c7bc07c1d9d890a60a5f1aacbcb75d338b3f9ce0d413af409829720eef7f37f`).

## Outcome & Demo

- **Outcome:** One `OpponentDeckHypothesizer` handles both single-format
  (byte-identical to `main`) and multi-format union training with per-member
  priors, self-describing format vectors, and B1 (`prototypes`) / B2
  (`color_macro`) archetype bottlenecks that expose `infer_archetype` for
  Keystone B's `E3` curriculum cells; `experiments/cross_set_deck_belief.py`
  declares `colab-g4-s8`-ready Etude jobs (`workers=1`, `threads=1`) and passes
  local CPU `--smoke` end to end, with pre-run `experiments/reports/cross_set_deck_belief.md`
  and `docs/belief-and-memory.md` updated. No remote GPU jobs are launched in
  this PR.
- **Concrete headless acceptance check (demo):**
  ```sh
  uv run --extra artifacts python -m experiments.cross_set_deck_belief --smoke
  ```
  Trains `flat`, `format`, `color`, `b1`, `b2`, and `tla-native` on a small
  64-deck/set deterministic fixture (20 steps on CPU, ~0.6–1.0 GiB peak RSS,
  `< 60s`), prints the `arm × K` IWAE nats/draw table with paired bootstrap
  deltas vs `format` and archetype label-quality rows, and exits 0.

## Source of Truth & Affected Surfaces

### Canonical types & modules (all internal — zero `PUBLIC_MODULES` edits)

1. **`manabot/belief/deck_stats.py`** *(new, Torch-free, NumPy only, no `managym.academy` import; add to `_TORCH_FREE_IMPORTS` in `tests/test_package_boundaries.py`)*
   - `STATS_NAMES`: 13 format-invariant columns:
     `("pip_w", "pip_u", "pip_b", "pip_r", "pip_g", "land", "creature", "spell", "mv_1", "mv_2", "mv_3", "mv_4", "mv_5p")`.
   - `COLOR_DIM = 5`, `MACRO_DIM = 8`.
   - `MACRO_SCALES: tuple[float, ...] = (0.015, 0.06, 0.06, 0.075, 0.075, 0.075, 0.075, 0.075)`
     (fixed format-invariant reference scales giving unit-variance macro MSE).
   - `DeckStats(names: tuple[str, ...], table: np.ndarray)` (`float32 [C, 13]`):
     built by `deck_stats(cards: FormatCards) -> DeckStats` from
     `managym.card_definitions_json()` indexed by `cards.columns`.
     - Pips: `mana_cost["cost"][:5]` + `0.5` per color in `hybrid` and
       `monocolored_hybrid`; `0` for `Land`; fallback to `color_override` if no
       pips.
     - Types: `land` (`"Land"`), `creature` (`"Creature"`), `spell`
       (`"Instant"` or `"Sorcery"`).
     - Curve: non-land cards only, `mv <= 1 → mv_1`, `2 → mv_2`, `3 → mv_3`,
       `4 → mv_4`, `>= 5 → mv_5p`.
   - `summarize(stats: DeckStats, decks: np.ndarray) -> np.ndarray` (`float32 [N, 13]`):
     - `pips`: normalized to sum to 1 over total deck pips (uniform `0.2` if a
       deck has 0 colored pips).
     - `land, creature, spell`: divided by `max(1, deck_total)`.
     - `mv_1..mv_5p`: divided by `max(1, nonland_total)` (sums to 1 over non-lands).
   - Absent/error states: raises `ValueError` if `decks.shape[-1] != len(stats.table)`.

2. **`manabot/belief/deck_hypothesis.py`** *(Torch-free)*
   - `MemberFormat(StrictModel)`: `name: str`, `format_identity: str`,
     `keys: tuple[str, ...]` (nonempty, unique). Helper
     `member_format(name: str, fmt: Format) -> MemberFormat` builds it from
     `format_cards(fmt)`.
   - `ArchetypeSettings(StrictModel)`:
     `color: bool = False` (a 5-way color-profile simplex),
     `prototypes: int = Field(default=0, ge=0)` (learned prototypes; they
     explain supervised stats columns color does not: pips plus seven non-land
     macro columns when `color=False`, the seven non-land macro columns when
     `color=True`); validator requires `color or prototypes >= 2`.
     The three arms are `(False, 16)` (B1), `(True, 0)` (color only) and
     `(True, 8)` (B2), with no `kind` discriminator and no `M = 1` special value.
     Below, `K` and `M` both mean `prototypes`.
     `stats_weight: float = Field(default=0.25, ge=0.0)`,
     `balance_weight: float = Field(default=0.01, ge=0.0)`.
   - `OpponentDeckHypothesizerMetadata` gains:
     - `members: tuple[MemberFormat, ...] = Field(default=(), exclude_if=lambda v: not v)`
     - `archetypes: ArchetypeSettings | None = Field(default=None, exclude_if=lambda v: v is None)`
     - Validator checks unique member names and that every `member.keys` is a
       subset of `self.keys`.
   - `SampledDeckBatch(known, residual, capacities, gameplay, members)` frozen
     dataclass returned by `DeckHypothesisBuffer.sample_batch(..., member_masks=None, balance_members=False)`.
     When `balance_members=False` and `member_masks is None`, RNG draws match
     `main` identically.
   - `save_buffer_npz` / `load_buffer_npz`: persist `game_members` (`int32 [G]`)
     when any `g.member != 0`; `load_buffer_npz` defaults missing `game_members`
     to zeros so older continuation buffers remain readable. The file also
     stores `member_names`; restoring into a trainer whose member names differ
     raises instead of silently re-indexing games (the index means nothing
     without the names, the same rule as key-bound card tables).
   - `rebind_keyed_array(..., axis: int = 0)` supports card-axis rebinding on
     both `[C, ...]` and `[F, C]` buffers.
   - `DeckHypothesisModel`, `LearnedDeckBelief`, and `DeckBeliefTraining` remain
     unchanged.

3. **`manabot/belief/deck_gameplay.py`** *(Torch-free)*
   - `GameTrajectory` gains `member: int = 0` (default `0`; existing positional
     and keyword callers unchanged).

4. **`manabot/belief/deck_eval.py`** *(Torch-free)*
   - Add `PairedDelta(nats_per_draw: float, ci95: tuple[float, float])` and
     `paired_bootstrap_delta(arm_losses, baseline_losses, residual_cards, pool_ids, *, draws=2000, seed=0) -> PairedDelta`
     matching `experiments/deck_belief_scores.py`'s pool-level bootstrap.

5. **`manabot/backends/torch/deck_hypothesis.py`**
   - `ArchetypeLabels(color: np.ndarray | None, prototypes: np.ndarray | None)` frozen dataclass (each present exactly when its setting is on).
   - `OpponentDeckHypothesizer.__init__(fmt, *, members: Sequence[MemberFormat] = (), archetypes: ArchetypeSettings | None = None, ...)`:
     - Validates every `member.keys` is a nonempty subset of `self.keys` and
       names are unique.
     - Single-format (`not members`): keeps `seen_copies (C,)`,
       `seen_decks_with_card (C,)`, `seen_total_copies ()`, `seen_total_decks ()`,
       `self.format_to_trunk = None`, `self.member_mask = None`.
     - Multi-format (`F = len(members)`): registers `member_mask [F, C]` (bool,
       in `_DERIVED_BUFFERS`), `seen_copies [F, C]`, `seen_decks_with_card [F, C]`,
       `seen_total_copies [F]`, `seen_total_decks [F]`, and zero-initialized
       `self.format_to_trunk = nn.Linear(card_dim, hidden_dim)`.
     - Archetype module (`self.archetype_head = None` when `archetypes is None`;
       constructed AFTER all base layers so single-format RNG init is unchanged):
       - Registers derived `deck_stats_table [C, 13]` (in `_DERIVED_BUFFERS`).
       - **B1 (`prototypes`, `K`):** `arch_proj: Linear(hidden_dim, K)`,
         `arch_to_trunk: Linear(K, hidden_dim)` (zero-init weight & bias),
         `stats_head: Linear(K, 12)` reading `weights = softmax(arch_proj(h))`
         directly (non-zero gradient from step 0, exact zero-init trunk residual).
       - **B2 (`color_macro`, `M`):** `color_proj: Linear(hidden_dim, 5)`,
         `color_to_trunk: Linear(5, hidden_dim)` (zero-init); when `prototypes > 0`,
         `macro_proj: Linear(hidden_dim, M)`,
         `macro_to_trunk: Linear(M, hidden_dim)` (zero-init), and
         `macro_stats_head: Linear(M, 7)` reading ONLY `m = softmax(macro_proj(h))`
         (exact zero gradient between color loss and macro head). With `prototypes == 0`,
         macro residual and macro losses are omitted (pure color-only).
   - `card_tables(drop_mask=None)` returns a named dataclass `CardTables`
     (`card_in`, `card_out`, `bias`, `copy_table`, `sem_freq_logp`, `format_vec`):
     - Multi-format `sem_freq_logp [F, C]`: `log_softmax` of `sem_freq_head(sem)`
       masked to `member_mask[F]` (`-inf` outside).
     - Multi-format prior: per-member `eff_copies / eff_total` with per-member
       `keep_frac_f = (keep * mask_f).sum(-1) / mask_f.sum(-1)`; an unseen
       member (`seen_total_copies[f] == 0`) reduces exactly to `sem_freq_p[f]`.
     - `format_vec [F, card_dim]`: mean over `member_mask[F]` of `sem_to_in(sem)`
       (no `id_in` residual, so valid for unseen sets).
   - Shared `forward_trunk(revealed, sampled, remaining, *, gameplay_vec, tables, member)`
     used by both `forward_logits` and `infer_archetype`, returning `(h, arch_out)`.
   - Keyword-only `member` parameter (`None` → member `0` only with at most one
     member; required otherwise; raises `ValueError` if out of `[0, F)` or
     non-zero on single-format model) on
     `forward_logits`, `next_card`, `sample`, `order_bound_losses`, `record_decks`.
   - `infer_archetype(model, known, remaining, *, member=None) -> ArchetypeLabels`:
     the archetype read from a *partial* deck (`known` revealed counts,
     `remaining` unseen slots; `remaining=0` scores a complete deck), in
     eval/inference mode with `sampled=0`. Raises `ValueError` if
     `model.archetypes is None`. A complete deck's color and macro profile is
     not a model output: it is `summarize(deck_stats(cards), decks)` exactly.
     Curriculum cells for decks we build (`E3`) come from `summarize`; only
     learned prototype ids (and any archetype of a hidden deck) need the model.
   - Legality has one owner per arm: a multi-member model intersects
     `capacities > 0` with `member_mask[member]` inside `forward_logits`, so
     callers pass union-axis capacities unchanged; the member-less `flat` arm
     gets member-legal capacities from one experiment helper.
   - The archetype readout reads `h` after `block1` and its zero-init residual
     is added before `block2`, so the later trunk can condition on it. It is an
     auxiliary readout with feedback, not an information bottleneck (the trunk
     still carries `h`); docs and the report say "archetype readout".
   - `identity` & checkpoints: when `not members` and `archetypes is None`,
     `identity` header and parameter dict are byte-identical to `main`. When set,
     `identity` includes `members`/`archetypes` metadata; `load_deck_hypothesizer`
     rebuilds `members=metadata.members, archetypes=metadata.archetypes` directly
     from the header and rebinds `[F, C]` keyed buffers along axis `1`.

6. **`manabot/backends/torch/deck_hypothesis_fit.py`**
   - `rao_blackwell_loss(..., member=None)` returns a named `LossBreakdown`
     dataclass (`total`, `deck`, `freq`, `stats`, `color`, `macro`, `balance`,
     `proto_entropy`).
     - Multi-format `freq_loss`: averaged over seen members (`seen_total_copies > 0`)
       using `torch.where(member_mask, sem_freq_logp, 0.0)` so `-inf * 0` never
       produces `NaN`.
     - Archetype targets computed directly on device from the complete deck
       `full_deck = revealed + sampled + unseen` via `deck_stats_table`:
       - `color_loss = kl_div(log_p_color, target_pips)` (batchmean; skipped on
         zero-pip rows via mask).
       - `macro_loss` is MSE on the seven source-train-centered, standardized
         non-land macro targets (same objective for B1 and B2).
       - `balance_loss = log(P) + sum(mean_p * log(mean_p))` for `P > 1`
         (`K` in B1, `M` in B2).
   - `create_deck_hypothesis_trainer` gains keyword-only `members=()`,
     `archetypes=None`, `balance_members=False` (leaving `DeckBeliefTraining`
     untouched); `ingest_trajectories` and `train_steps` pass `member` through
     and report auxiliary loss keys when active.

7. **`experiments/cross_set_deck_belief.py`** *(new)*
   - Offline `E0` experiment with both CLI (`--smoke` / local run) and Etude
     `training_jobs()` / `report()`.
   - Corpora loaded via `manabot.data.load_manifest()` + `ETUDE_INPUTS_DIR` /
     local manifest paths (same pattern as `experiments/fra_vow_curriculum.py`).
   - Arms:
     - `flat` (display "Pooled prior"): unmodified single-format model
       (`members=()`, `archetypes=None`) on the 4-set union axis with
       member-legal capacities. A **reference, not the control**: its pooled
       prior `(seen_copies + α·sem_freq_p) / (seen_total + α)` leaves all cards
       of an unseen set sharing `≈ α / 1.19M` of the mass against basics seen
       in three sets, so it is expected to score near or worse than `Uniform`
       on held-out `TLA` for a normalization reason unrelated to archetypes.
     - `format` (display "Per-set prior"): 4-member union
       (`members=(fdn, vow, fra, tla)`), per-member prior + format vector.
       **This is the control** for the archetype question.
     - `color` (display "Color profile"): `format` + `ArchetypeSettings(color=True)`.
     - `b1` (display "Prototypes"): `format` + `ArchetypeSettings(prototypes=16)`.
     - `b2` (display "Color × macro"): `format` + `ArchetypeSettings(color=True, prototypes=8)`.
     - References on the exact same held-out reveal shuffles: `Uniform`,
       `Full-Corpus EM (64)` (fitted on target set train split), and
       `target-native` `OpponentDeckHypothesizer` (trained on target set train
       split alone).
   - Training settings per arm (matched across all arms): 4 seeds (`0, 1, 2, 3`),
     `steps=4000`, `batch_size=128`, `prefixes_per_row=2`, `trajectory_fraction=0.0`,
     `balance_members=True`, `CosineAnnealingLR(lr=1e-3 → 1e-4)`, `card_dropout=0.15`.
   - Scoring: IWAE nats/draw (`perms=8`, `seed=0`) at `K ∈ {0, 4, 8, 12, 16, 20, 28}`
     on held-out target set (`TLA`: 873 pools) AND in-distribution held-out
     splits (`FDN`/`VOW`/`FRA`), paired pool-bootstrap deltas of each archetype arm
     vs `format` and share of the `format → native` gap closed (`format` vs
     `flat` is reported once, as the cost of the pooled prior); plus label
     quality for `b1`/`b2` (set-NMI, effective prototype count `exp(H)`,
     cross-set prototype summary correlation against unseen `TLA`, and
     macro & color $R^2$ against `summarize` **at each reveal count `K`**:
     at a complete deck the target is a deterministic function of the input,
     so only the partial-deck curve measures inference).
   - Etude bundling (`--rent colab-g4-s8`, `threads=1`, `workers=1`,
     `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, 1-slot tuck-in on a packed
     8-slot G4; verified locally via `training_jobs()` inspection + `--smoke`
     without launching remote jobs in this PR): `e0-tla` runs the 5 arms +
     `tla-native` and review controls (4 seeds) in one `TrainingJob` (`max_hours=2.0`,
     `max_usd=Decimal("1.50")`); `e0-rotate` runs the 3 remaining held-out sets
     (`fdn`, `vow`, `fra`) for `format` + `b1` + `b2` + native (4 seeds) in one
     `TrainingJob` (`max_hours=2.5`, `max_usd=Decimal("1.50")`). Avoids 28×
     `managym` build overhead and stays comfortably under USD 3.00 total.
   - Etude `report()`: overview panel shows `deck_belief/loss` and held-out
     `eval/held_out_nats`; auxiliary archetype diagnostics (`stats_loss`,
     `color_loss`, `macro_loss`, `balance_loss`, `proto_entropy`) grouped after
     core panels.

8. **`docs/belief-and-memory.md`**: add a concise cross-set format × archetype
   deck-belief section after `E0` lands.

## Boundaries & Security

- **Host memory & runtime:** This PR runs ONLY local `pytest`, `public_api.py`,
  and `--smoke` (`64` decks/set, `20` steps, `16` held-out decks, CPU, expected
  peak RSS `~0.6–1.0 GiB`, `< 60s`) — **no remote GPU launches in this PR**.
  Post-merge, full `E0` queues as a 1-slot tuck-in on `--rent colab-g4-s8`
  (`threads=1`, `workers=1`, `max_usd <= $3.00` total across `e0-tla` +
  `e0-rotate`, `max_hours <= remaining G4 lease`; avoid `colab-g4-s4` and sparse
  G4 rentals).
- **Package & API boundaries:** `manabot/belief/*` stays Torch-free and never
  imports `managym.academy` or `manabot.backends.*` (`tests/test_package_boundaries.py`).
  Zero edits to `PUBLIC_MODULES` (`uv run python scripts/public_api.py check`).
- **Frozen evidence:** `experiments/deck_belief.py`,
  `experiments/reports/deck_belief.md`, and `experiments/fra_vow_curriculum.py`
  are untouched. Published `E0` data files live in `experiments/data/cross_set_deck_belief/`,
  uploaded via `manabot.data publish` and kept untracked in git
  (`tests/infra/test_experiment_data_untracked.py`).
- **Security:** No auth, secrets, network listeners, or untrusted user input are
  introduced; `lf security-review` is not required.

## What Goes (Exclusions & Non-Goals)

- Do **not** build a marginalized `K`-way latent with `K` forward passes.
- Do **not** extend `manabot/belief/deck_mixture.py` across sets.
- Do **not** modify `DeckBeliefTraining` or live self-play co-training (Slice 6).
- Do **not** add a new standalone `docs/curriculum-and-archetypes.md` file.
- No existing files or tests are deleted.

## Passes (Riskiest First)

### Pass 1 — Complete in `4aa280ba7e`

Paired `flat`, Uniform, EM and native scoring runs locally with member-balanced replay and Torch-free deck summaries. At TLA K=0 on 16 synthetic held-out pools, `flat` scores 6.800 vs Uniform 5.849 (+0.950, paired 95% CI +0.932 to +0.969). See the post-sync parity anchor for Pass 2.

### Pass 2 — Member Axis on `OpponentDeckHypothesizer` & Parity Gate
- Add `MemberFormat`, `member_format`, `ArchetypeSettings` (schema), and
  optional metadata fields on `OpponentDeckHypothesizerMetadata`.
- Generalize `OpponentDeckHypothesizer` (`member_mask`, `[F, C]` stats,
  per-member `sem_freq_logp` & prior, `format_vec` + zero-init `format_to_trunk`,
  keyword-only `member`, `[F, C]` key rebinding on load).
- Update `rao_blackwell_loss`, `create_deck_hypothesis_trainer`,
  `ingest_trajectories`, `train_steps` for multi-member training with safe
  `-inf * 0` masking.
- Wire the `format` arm into `experiments/cross_set_deck_belief.py`.
- **Gate (`tests/belief/test_cross_set_decks.py`):**
  1. Single-format model reproduces the post-sync parity anchor above using
     the same native catalog, and round-trips checkpoint bytes.
  2. Multi-member model assigns exactly `0` probability outside `member_mask[f]`;
     unseen member logits are finite and bit-identical when perturbing `id_in`,
     `id_out`, `id_bias`, `copy_id` on cards outside that member; checkpoint
     save/load round-trips `[F, C]` stats and rebinds inserted cards.

### Pass 3 — Archetype Bottlenecks (B1 & B2) + `infer_archetype` + Label Diagnostics
- Add B1 (prototypes), B2 (color × macro prototypes) and color-only
  heads, shared `forward_trunk`, `ArchetypeLabels`, and `infer_archetype`.
- Add complete-deck `DeckStats` KL + standardized MSE + batch-usage balance
  losses to `rao_blackwell_loss` (`LossBreakdown`).
- Wire `color`, `b1`, `b2` arms and label-quality diagnostics (set-NMI,
  `exp(H)`, within-set $R^2$, cross-set prototype correlation) into
  `experiments/cross_set_deck_belief.py`.
- **Gate (`tests/belief/test_cross_set_decks.py`):**
  1. `infer_archetype` given 8 revealed cards of a mono-red fixture deck
     (32 remaining) concentrates color mass on red after a short fit;
     `ArchetypeSettings(color=True)` emits zero macro/balance loss.
  2. B2's `macro_proj`, `macro_stats_head`, and `macro_to_trunk` receive `None`
     gradient from `color_loss.backward()`, and `color_proj`/`color_to_trunk`
     receive `None` gradient from `macro_loss.backward()`.
  3. Full verification suite:
     - `uv run --extra dev pytest tests/belief/test_deck_hypothesis.py tests/belief/test_cross_set_decks.py tests/test_package_boundaries.py tests/training/test_training_run_record.py -q`
     - `uv run python scripts/public_api.py check`
     - `uv run --extra artifacts python -m experiments.cross_set_deck_belief --smoke`

### Pass 4 — Etude Declaration Verification, Pre-Run Report, & Docs (No Remote Launch)
- Verify `experiments/cross_set_deck_belief.py`'s `training_jobs()` and
  `report()` declarations in unit tests (`workers=1`, `threads=1`,
  `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, valid corpus `Input` specs,
  `max_usd <= $1.50` per job, local smoke config) plus an offline local
  `uv run --extra artifacts etude train` smoke pass into a temporary
  `ETUDE_TRACK_DIR` (no GitHub push or remote rental).
- Add the pre-run opening paragraph of `experiments/reports/cross_set_deck_belief.md`
  (question, arms, measures, confounds, USD 3.00 cap, `colab-g4-s8` 1-slot
  tuck-in plan) and the short cross-set section in `docs/belief-and-memory.md`.
- **Gate:** Full local verification passes (`pytest`, `public_api.py check`,
  `--smoke`, local `etude train` smoke in temp `ETUDE_TRACK_DIR`), zero remote
  jobs launched, zero untracked `experiments/data/` files.

## Documentation Written (Pre-Implementation)

Edited in place before code:
- `docs/belief-and-memory.md` (added Track 6: Cross-Set Format × Archetype Deck Belief with intended Python API example, `--smoke` check, design invariants, and scope boundary).
- `experiments/reports/cross_set_deck_belief.md` (committed pre-run `E0` opening paragraph with question, measures, expectation, confounds, and USD 3.00 cost cap, plus arm/corpus tables and local/Etude commands).
- `experiments/README.md` (added `cross_set_deck_belief` table row and usage note).

## Post-Merge Execution & Curriculum Ladder (Intent Only)

- **Immediate post-merge (`E0` execution):** Once this PR merges and `mini-heart`
  is back online on Tailscale, queue `e0-tla` directly onto `--rent colab-g4-s8`
  (green-lit by H100 scheduler `session_fbc7465573144668badf89cd5aa442f9`),
  use the fixed TLA train dev slice for any B2 tuning, inspect the final TLA
  held-out table, run `e0-rotate`, publish raw scores via
  `manabot.data publish`, and fill in `experiments/reports/cross_set_deck_belief.md`
  and `experiments/ledger.tsv`.

| Step | Asks | Needs | Pool & budget |
|---|---|---|---|
| `E1` | Expanding `FDN → +VOW → +FRA → +TLA` (75/25 new/retained) vs uniform expansion vs flat 4-set (`u400–u600` first screen, matched-format games) | `b3846c` | `colab-g4-s8` (coordinate 6-run launch with H100 scheduler; `mini-r2` evals at 0 CU) |
| `E2` | On `TLA`, nested pools (`90 → 180 → full`) or color-pair ramp (`2 → 5 → 10`) vs flat (`u600`) | `b3846c` | `colab-g4-s8` (coordinate launch; `mini-r2` evals) |
| `E3` | Set axis vs archetype axis vs joint (`u800`, 4 sets) | `b3846c` + this PR's `infer_archetype` | `colab-g4-s8` (coordinate launch; `mini-r2` evals) |
| Slice 6 | Multi-format live `DeckBeliefTraining` + competency-gated expansion | whichever of `E1–E3` beat flat | open |
