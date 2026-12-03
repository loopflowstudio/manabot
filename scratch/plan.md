# Plan: Instant-Removal Timing for the Native Heuristic

## Decision

The held-out comparison rejected both timing policies under the frozen rule.
Keep `native-v4`. Pass 3 removes the experimental runtime paths and draft
`native-v5` documentation, with reproduction pinned to the scoring revision.

## Direction

The comparison asked whether the native heuristic (`managym/src/agent/heuristic/`) should time instant creature removal like a player. The frozen rule allowed a passing timing policy to ship as `native-v5` and preserved all historical comparison identities.

Before shipping `native-v5`, compare two instant-removal timing policies head-to-head against `native-v4` on matched held-out TLA deals with deck/seat swaps, a common opponent (`tla_trophies_colab_500k_v2/w160l8@40902` u2000, float32 on MLX), and identical fixed sampling seeds:

- **Policy A (simple hold):** hold instant creature removal; cast only for a declared opposing attacker (opponent's `DeclareAttackers`, `DeclareBlockers`, or `FirstStrikeCombatDamage`) or a worthy opposing target at the opponent's `End` step.
- **Policy B (player exceptions):** Policy A plus the three filed exceptions:
  1. **Attack trigger:** target creature has an attack trigger (and can trigger this combat) — cast at the opponent's `BeginningOfCombat`.
  2. **Shown blue, tapped out:** opponent has shown blue publicly and has zero open mana — cast at the first priority (any empty-stack priority step) for a worthy target.
  3. **Profitable own attack:** on own turn at `BeginningOfCombat`, kill an untapped opposing blocker when removing it opens a profitable attack.

## Done when

- `experiments/reports/instant_removal_timing.md` has its opening paragraph (question, numeric prediction, refuting result, shipping decision rule, USD 0 local cost cap) frozen in a commit prior to held-out scoring, followed by the completed 160-deal (640 games/arm, 1,920 total) replay-verified comparison reporting paired score deltas and 95% deal-bootstrap intervals (`A − v4`, `B − v4`, `B − A`), observed instant-removal timing breakdowns, concrete divergent replay examples, and selector latency cost.
- Every comparison game passes replay verification (0 invalid, 0 divergent) and uses identical per-`(deal, leg)` sampling seeds for `w160l8@40902-u2000` across `v4`, `A`, and `B`.
- The benchmark, Rust timing tests, and comparison code are reproducible at `fa10a1408`. Each optimized arm met the selector and self-play budgets on the M4 Max.
- On the final branch, the native selector and arena keep their `native-v4` runtime and registration contract. Historical `native-v4` and `native-v3` entries in `HEURISTIC_ARCHIVE` and `manabot/recipes/tla_trophy.md` retain their recorded identities.
- `managym/__init__.pyi` and `tests/public_api.json` match the existing contract (`uv run python scripts/public_api.py check` passes), and the directed Rust and Python heuristic and evaluation contract checks pass.

## User-visible outcome

- The built-in heuristic keeps its current choices, registration identity, and compatibility with recorded `native-v4` tournaments. The experiment report gives the measured timing and strength differences.

## Acceptance check & Demo

1. **Directed Rust unit suite at the scoring revision:**
   ```bash
   cargo test --manifest-path managym/Cargo.toml --lib agent::heuristic
   ```
   Expected: all existing and new unit tests pass, proving each timing rule, non-fallback behavior, viewer-safety on closed decklists, target consistency, and scalar/vector parity.
2. **Matched 3-arm held-out comparison (at the frozen scoring commit):**
   ```bash
   uv run --extra evaluation --extra mlx python -m experiments.instant_removal_timing \
     --split held_out --deals 160 \
     --checkpoint /Users/jack/src/manabot.analysis/.runs/v-calibration/policy/00002000-raw.safetensors \
     --device mlx --timing-deals 32 \
     --output-dir .runs/mtg672/held-out-160
   ```
   Expected: exits 0 with 640 valid replay-verified games per arm (`unscored_games == 0`, `divergent == 0`), identical `w160l8` sampling seeds across arms, paired score deltas + 95% deal-bootstrap CIs, observed timing table showing own-main instant removal dropping near zero while opp-combat / opp-end-step casts rise, divergent replay examples, and selector latency within budget.
3. **Retained `native-v4` contract and boundary checks:**
   ```bash
   uv run pytest tests/sim/test_heuristic.py tests/eval/test_tla_report.py \
     tests/training/test_tla_trophy_cohort.py tests/eval/test_vector_eval.py \
     tests/eval/test_tla_control.py tests/test_public_api_contract.py \
     tests/test_package_boundaries.py
   uv run python scripts/public_api.py check
   ```
   Expected: all tests pass; `public_api.py check` exits 0 with no changes to `tests/public_api.json`.
4. **Demo:** Open the matched replay examples in the report at the frozen scoring commit. After cleanup, confirm `register_anchor(..., "heuristic")` still produces `version="native-v4"` and `compute_class_id="heuristic-cpu-v4"`.

## Source of truth

- Native Rust selector: `managym/src/agent/heuristic/{knowledge.rs, combat.rs, impact.rs, priority.rs, mod.rs}` (shared by `managym.Env`, `managym.VectorEnv`, `RecordedVectorEnv`, `managym.Heuristic`, `HeuristicPlayer`, and Academy).
- Version identity & source hash: `manabot/sim/heuristic.py` (`HEURISTIC_VERSION`, `HEURISTIC_COMPUTE_CLASS`, `heuristic_source_paths`).
- Frozen archived heuristic tournaments: `manabot/recipes/tla_trophy_cohort.py` (`HEURISTIC_ARCHIVE`) and `manabot/recipes/tla_trophy.md`.

## Arm names

The report and code name the arms by what they do: **v4** (baseline, see "Baseline" below), **hold** (Policy A), **hold+exceptions** (Policy B). "Instant removal" means instant *spells* that remove an opposing creature; activated abilities and flash permanents keep v4 timing.

## Key technical findings (de-risked)

1. **Why `native-v4` casts instant removal in own main (`impact.rs:167-172`, `priority.rs:150-177`):** `playable_now` is true in `main_phase()` and `in_combat()` (incl. `BeginningOfCombat`); `wait_until_after_combat` defers only creatures, draws and `Removal::Tap`. MTG-659's census (`offline_hand_belief.md`): v4 cast 21 instants in own Main, 6 own Combat, 2 opp Combat, 0 End step.
2. **Non-fallback hazard (`impact.rs:278-289, 444-449`):** zeroing creature `harm()` outside the window makes `Lightning Strike` go face (0.81 > 0.65 at 10 life), `Lost Days`/`Zuko's Exile`/`Airbending Lesson` tuck a Clue (0.70), and `Sandbenders' Storm` pick mode 1. The cast step must hold, not fall back (see Shared mechanisms).
3. **Attack-trigger shapes (`managym/cards/src/tla.rs`):** `Fire Nation Cadets` (`tla.rs:3733-3745`) wraps `attacks(This)` in `ActiveIf`; six cards incl. `Fire Navy Trebuchet` (`tla.rs:3924`) use `Attacks { subject: you_control(..) }`. Unwrap `ActiveIf`/`OnceEachTurn`/`AnyOf`/`Prepared`; count `granted_firebending > 0`; respect `abilities_lost`/`face_down`.
4. **Shown blue / tapped out:** the four TLA blue duals keep mana in `activated_abilities`, already folded into `profile.mana_colors` (`knowledge.rs:628-632`). Exclude all-five-colour lands (`mana_colors & 0b01_1111 == 0b01_1111`: `Jasmine Dragon Tea Shop`, `Tarnished Citadel`, `White Lotus Hideout`). Read only public zones: opposing non-face-down permanents, graveyard/exile, stack. `playable_now` is false in opp `Upkeep`/`Draw`/`Main`/`PostcombatMain`; rule 3 opens any empty-stack priority.
5. **`combat::blocker_relief` (`combat.rs:1114-1145`)** already answers rule 4's question, with two defects: the `alternative` blocker test compares remaining toughness only (a 1/3 looks equivalent to a 4/2; a 3/2 is not counted as an alternative to a 1/4) and ignores `CantAttackOrBlock`. It also feeds `harm` for sorcery-speed removal in every arm.
6. **Arena seeds stay equal across arms (checked 2026-12-02):** `derive_seed` (`manabot/eval/match.py:45`) hashes the `EvaluationKey`, pair names, deal seed and player id; `anchor_cohort_sha256` (`pairing.py:143`) hashes `register_anchor(players[0], "heuristic", heuristic_actions=max_actions)` — version and `max_actions` only. A timing mode carried in the heuristic `Code.config` therefore leaves the checkpoint's seeds identical across arms while still giving each arm its own match key.
7. **Local assets & speed:** corpus `/Users/jack/src/manabot.train-on-colab/experiments/data/mtg409/pools-v2/corpus.json` (SHA-256 `fcf307a5...`, 873 held-out pools) and checkpoint `/Users/jack/src/manabot.analysis/.runs/v-calibration/policy/00002000-raw.safetensors` (SHA-256 `26ff27b7...`) are present. Probe: 4 held-out deals (16 games) with replay checks in 6.4 s on MLX; ~6–9 min for 3×160 deals. Expected peak memory: under 4 GiB (one w160l8 MLX policy).
8. **Archived overlays (`tests/eval/test_tla_report.py:52-196`):** `tla_control.heuristic_panel` filters `HEURISTIC_ARCHIVE` by `HEURISTIC_VERSION`; after the bump `tla-v2` (`native-v4`) is omitted like `tla-v1`. Tests that relied on `tla-v2` matching use synthetic current-version entries via `register_heuristic_tournaments`.

## Shared mechanisms

- **One timing window, one owner.** `EffectContext::window(target) -> bool` in `impact.rs` answers "is this opposing creature a target the current step allows?" for all five rules and is the only reader of `RemovalTiming`. It sits at the per-clause scoring site: the opposing-creature fold in `impact_part` and the `(Harmful, false)` arm of `priority::target` both score through one helper that applies it, so the cast and target prompts cannot disagree and no target fallback exists. `cast` keeps one step: if the ungated best play of an instant spell is an opposing creature and the windowed best is not, return `None` (no face burn, Clue, or weaker mode). A two-clause spell windows only its removal clause. Not lethal → gate applies; lethal → v4 behaviour.
- **Rule 4 is `blocker_relief(board, target) > 0.0`** after fixing its alternative test (full `outcome` comparison: an alternative blocker must also stop the attacker) and adding `CantAttackOrBlock`. No twin function.
- **Open mana:** `Board::opponent_open_mana()` over `Mana::visible(board, false)`; rule 3 reads `== 0`. `opponent_tricks` switches to it only if the reproduction count stays zero; otherwise it stays and the report says so.
- **Profile facts:** `attacks_trigger` keeps one field with the corrected (unwrapped) meaning; `ally_attacks_trigger` is the one new field.

## Baseline (decided headlessly, for review)

The `attacks_trigger` widening and `blocker_relief` fix change choices shared by every arm. Before touching the selector, record v4 self-play choices on the smoke deals at base commit `664509d7c`; afterwards the `Immediate` arm must reproduce them and the report states how many differ and why (the v4 report's refactor check reproduced 77,634 choices). If nonzero, the baseline arm is named "v4 + attack-trigger/blocker fixes". Chosen over gating the fixes per arm (exact v4), which would keep two definitions of each fact through the comparison.

## Review targets

The next concept review passes when:

1. `RemovalTiming` is read in exactly one function (`EffectContext::window`); `priority::target` and `impact_part` score opposing creatures through the same helper, and no window-fallback branch exists in `priority::target`.
2. `combat.rs` has no `opens_profitable_attack`; `blocker_relief` treats a 3/2 as an alternative blocker to a 1/4 and does not treat a 1/3 as equivalent to a 4/2, and ignores `CantAttackOrBlock` creatures — each a Rust unit test.
3. A reproduction check (recorded v4 choices at `664509d7c` vs the `Immediate` arm on the smoke deals) runs, and its differing-choice count with causes is in the report draft.
4. The comparison runs through the ordinary arena (`experiments/instant_removal_timing.py` shaped like `native_heuristic_v4.py` with an arm loop), and a test or smoke assertion shows the checkpoint's derived seeds are identical across the three arms for the same `(deal, leg)`; there is no second replay verifier.
5. The timing census splits each window into cast / window open without mana / held at game end, per arm.
6. The 4-deal training smoke shows at least one opponent End-step instant cast in the hold arm (or the frozen prediction states rule 5 is dead), before the opening paragraph is committed.
7. Rust directed tests cover each rule, non-fallback (`Lightning Strike`, `Lost Days` + Clue, `Sandbenders' Storm`), attack-trigger shapes, blue detection (incl. five-colour exclusion and closed decklists), and cast/target agreement.

## Bold choices made for review

- **Profile-driven non-fallback gating**, not a card-name whitelist (MTG-659's approach) and not zeroing `harm` (regressions in finding 2).
- **No mana reservation** while holding; the census makes the cost visible (Review target 5). If most holds die for lack of mana, a mana-reserving arm becomes a follow-up Task (recommended answer to the review's question 3, taken headlessly).
- **Exclude five-colour lands from "shown blue".**
- **160 held-out deals, frozen shipping rule** (`scratch/questions.md` #4).
- **Arena reuse over a direct driver (reversible):** the temporary timing mode travels as `Code.config["removal_timing"]` → `NativeHeuristic` → a temporary native player-policy suffix (`player_policy.rs`), all deleted in Pass 3. Passed over the plan's earlier direct `RecordedVectorEnv` driver because it re-implemented replay verification and seed handling the arena already owns; passed over changing `derive_seed`, which would move retained tournaments' seeds.
- **Fold the instant-tapper wait into `window` in Pass 3** if retained choices reproduce (review question 2, recommended answer taken); otherwise leave it.

## Affected surfaces

- Selector: `managym/src/agent/heuristic/{knowledge,combat,impact,priority,mod,tests}.rs`
- Temporary (Passes 1–2, removed in 3): `RemovalTiming`, the timing suffix in `managym/src/agent/player_policy.rs`, the `removal_timing` field on `manabot/eval/agents.py::NativeHeuristic`.
- Version: `manabot/sim/heuristic.py`. Ledger: `manabot/recipes/tla_trophy_cohort.py` (history untouched), `manabot/recipes/tla_trophy.md`.
- Experiment: `experiments/instant_removal_timing.py`, `experiments/reports/instant_removal_timing.md`. Docs (drafted before implementation): `docs/engine.md`, `docs/evaluation.md`, `docs/experiments.md`, `manabot/recipes/tla_trophy.md`.
- Tests: `tests/sim/test_heuristic.py`, `tests/eval/test_tla_report.py`, `tests/eval/test_vector_eval.py`, `tests/training/test_tla_trophy_cohort.py`.

## Boundaries

- Viewer safety: `opponent_shown_blue` reads public objects only; tested with closed decklists in Rust and Python.
- `require_heuristic_version` rejects `native-v4`/`native-v3` ("Use a new tournament for the current version").
- Selector mean < 50 µs, max < 1 ms, 128 self-play games < 5 s on M4 Max; 0 invalid / 0 divergent; USD 0.
- No credentials or deployment surfaces.

## Exclusions

Combat tricks, counterspells, instant draw, `Removal::Tap|Freeze|CantBlock`, flash permanents, activated-ability removal, non-empty-stack responses; no re-scoring of `tla-v1`/`tla-v2`; no public API change.

## Passes

Pass 1 completed at `fa10a1408`. The frozen report records 48 replay-verified games, equal sampling seeds, 15 opponent end-step casts in hold, and 2 of 4,370 baseline choices changed by blocker valuation. The 45 directed Rust tests passed (0.72 s test time), the public API matched its snapshot, and `verify_plan.py run --base fd282d90a` passed in 90.849 s (331 Rust and 255 Python tests).

Pass 2 completed at `b6ad083e7`. The held-out report records 1,920 replay-verified games, matching checkpoint seeds, both hold arms 2.50 points below the immediate arm with 95% upper bounds below zero, and all optimized latency budgets met. Receipts are in `.runs/mtg672/held-out-160/`. `verify_plan.py run --base 0dd942648` passed in 9.000 s with 218 Python tests.

### Pass 3: retain `native-v4` and close the comparison
- Reverse the comparison's runtime changes from `fa10a1408` in the selector, Python bindings, native player-policy parser and arena adapter. This drops both timing arms and their diagnostics, including the shared changes to this comparison's immediate arm. Retain the frozen `fa10a1408` reproduction path in the report and remove the comparison command from the current checkout with the temporary bindings it requires.
- Reverse the `native-v5` draft documentation changes from `957b4df85` in `docs/engine.md`, `docs/evaluation.md`, `docs/experiments.md`, and `manabot/recipes/tla_trophy.md`. Preserve unrelated sync changes and recorded archive entries.
- Verify the retained selector and anchor identity through the directed heuristic and evaluation contracts and the public API check. The optimized comparison already measured selector cost for each arm.

## Deferred findings

None. Every concept-review finding (1–6 and the notes) is scheduled in Pass 1 or Pass 3.
