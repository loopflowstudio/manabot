# Plan: Instant-Removal Timing for the Native Heuristic (`native-v5`)

## Direction

Teach the native heuristic (`managym/src/agent/heuristic/`) to time instant creature removal like a player and ship the verified winner as `native-v5`, preserving historical `native-v4` comparisons and archive entries.

Before shipping `native-v5`, compare two instant-removal timing policies head-to-head against `native-v4` on matched held-out TLA deals with deck/seat swaps, a common opponent (`tla_trophies_colab_500k_v2/w160l8@40902` u2000, float32 on MLX), and identical fixed sampling seeds:

- **Policy A (simple hold):** hold instant creature removal; cast only for a declared opposing attacker (opponent's `DeclareAttackers`, `DeclareBlockers`, or `FirstStrikeCombatDamage`) or a worthy opposing target at the opponent's `End` step.
- **Policy B (player exceptions):** Policy A plus the three filed exceptions:
  1. **Attack trigger:** target creature has an attack trigger (and can trigger this combat) — cast at the opponent's `BeginningOfCombat`.
  2. **Shown blue, tapped out:** opponent has shown blue publicly and has zero open mana — cast at the first priority (any empty-stack priority step) for a worthy target.
  3. **Profitable own attack:** on own turn at `BeginningOfCombat`, kill an untapped opposing blocker when removing it opens a profitable attack.

## Done when

- `experiments/reports/instant_removal_timing.md` has its opening paragraph (question, numeric prediction, refuting result, shipping decision rule, USD 0 local cost cap) frozen in a commit prior to held-out scoring, followed by the completed 160-deal (640 games/arm, 1,920 total) replay-verified comparison reporting paired score deltas and 95% deal-bootstrap intervals (`A − v4`, `B − v4`, `B − A`), observed instant-removal timing breakdowns, concrete divergent replay examples, and selector latency cost.
- Every comparison game passes replay verification (0 invalid, 0 divergent) and uses identical per-`(deal, leg)` sampling seeds for `w160l8@40902-u2000` across `v4`, `A`, and `B`.
- Unless both A and B are refuted (paired 95% CI strictly below `native-v4`), the winning policy ships as the single steady-state implementation of `managym::agent::heuristic` with `HEURISTIC_VERSION = "native-v5"` and `HEURISTIC_COMPUTE_CLASS = "heuristic-cpu-v5"`, selector mean latency < 50 µs, max CPU latency < 1 ms, and 128 self-play games < 5 s on M4 Max.
- Historical `native-v4` and `native-v3` entries in `HEURISTIC_ARCHIVE` (`manabot/recipes/tla_trophy_cohort.py`) and `manabot/recipes/tla_trophy.md` remain untouched on their recorded versions; `require_heuristic_version` rejects `"native-v4"` with `"Use a new tournament"`, and `tla_control` omits incompatible `native-v4` overlays from new `native-v5` reports.
- `managym/__init__.pyi` and `tests/public_api.json` remain unchanged (`uv run python scripts/public_api.py check` passes), and all Rust and Python heuristic/evaluation/cohort/boundary tests pass.

## User-visible outcome

- Anyone running the built-in heuristic (`managym.Heuristic`, `player_policies=("agent", "heuristic")`, `HeuristicPlayer`, Academy's "Heuristic · scripted", or new Etude tournaments on `native-v5`) gets a native opponent that holds instant creature removal out of its own main phase and plays it in combat or at the opponent's end step (plus the verified player exceptions if Policy B wins).
- Existing `native-v4` tournaments stay immutable and refuse accidental resumption on `native-v5`; new tournaments register under `version="native-v5"` / `heuristic-cpu-v5`.

## Acceptance check & Demo

1. **Directed Rust unit suite:**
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
3. **Shipped `native-v5` contract & boundary checks:**
   ```bash
   uv run pytest tests/sim/test_heuristic.py tests/eval/test_tla_report.py \
     tests/training/test_tla_trophy_cohort.py tests/eval/test_vector_eval.py \
     tests/eval/test_tla_control.py tests/test_public_api_contract.py \
     tests/test_package_boundaries.py
   uv run python scripts/public_api.py check
   ```
   Expected: all tests pass; `public_api.py check` exits 0 with no changes to `tests/public_api.json`.
4. **Demo:** run the 4-deal comparison smoke (`--split held_out --deals 4 --timing-deals 4`) at the frozen scoring commit to print a side-by-side timing breakdown and concrete replay divergence between `native-v4`, Policy A, and Policy B on identical deals; after Pass 3, run a 32-deal `native-v5` self-play latency check and confirm `register_anchor(..., "heuristic")` produces `version="native-v5"` and `compute_class_id="heuristic-cpu-v5"`.

## Source of truth

- Native Rust selector: `managym/src/agent/heuristic/{knowledge.rs, combat.rs, impact.rs, priority.rs, mod.rs}` (shared by `managym.Env`, `managym.VectorEnv`, `RecordedVectorEnv`, `managym.Heuristic`, `HeuristicPlayer`, and Academy).
- Version identity & source hash: `manabot/sim/heuristic.py` (`HEURISTIC_VERSION`, `HEURISTIC_COMPUTE_CLASS`, `heuristic_source_paths`).
- Frozen archived heuristic tournaments: `manabot/recipes/tla_trophy_cohort.py` (`HEURISTIC_ARCHIVE`) and `manabot/recipes/tla_trophy.md`.

## Key technical findings (de-risked)

1. **Why `native-v4` currently fires instant removal in own main phase (`managym/src/agent/heuristic/impact.rs:167-172`, `priority.rs:150-177`):** `playable_now` is true during `main_phase()` and `in_combat()` (which includes `BeginningOfCombat`), and `wait_until_after_combat` only defers creatures/draws and `Removal::Tap`. In MTG-659's instant-timing census (`offline_hand_belief.md`), plain `native-v4` cast 21 instants in own Main, 6 in own Combat, 2 in opp Combat, and 0 in End step.
2. **Non-fallback hazard on `AnyTarget` burn, multi-type exile, and modal instants (`impact.rs:278-289, 444-449`):** Simply zeroing creature `harm()` outside the timing window causes three bugs:
   - `Lightning Strike` / `Lightning Bolt` falls back to `face_value` (0.81 > 0.65 at 10 life) and domes face in own main phase instead of holding for a 3/3.
   - `Lost Days` / `Zuko's Exile` / `Airbending Lesson` falls back to a Clue token (`harm = 0.70 > 0.65`) and tucks a Clue for 5 mana in own main phase.
   - `Sandbenders' Storm` falls back to mode 1 (earthbend 3) instead of holding mode 0 for a 5/5.
   - **Design:** For an instant spell (`printed.types.is_instant()`) on an empty stack when `!ctx.lethal(effects)`, first evaluate whether its best ungated play is opposing-creature removal (`Destroy|Exile|Bounce|Airbend|Disable|Control`, damage, negative P/T, `fight`, `bite`, or `bite_sources`, excluding `Tap|Freeze|CantBlock`). When it is, require a timing-window-eligible opposing creature target with `impact > 0.65`; otherwise hold (return `None`) without falling back to face burn, non-creature tokens, or weaker modes.
3. **Rule 2 attack-trigger shapes in TLA (`managym/cards/src/tla.rs`):**
   - `Fire Nation Cadets` (`tla.rs:3733-3745`) wraps `TriggerCondition::attacks(This)` inside `TriggerCondition::ActiveIf`.
   - Six TLA cards (including `Fire Navy Trebuchet`, `tla.rs:3924`) use `TriggerCondition::Attacks { subject: TriggerSubject::you_control(...) }` ("whenever you attack / a creature you control attacks"), firing even when the permanent itself has Defender and another opposing creature can attack.
   - `knowledge.rs` will recursively unwrap `ActiveIf` / `OnceEachTurn` / `AnyOf` / `Prepared` and track both `attacks_trigger` (triggers when `This` attacks -> open if `p` can attack) and `ally_attacks_trigger` (triggers when an opposing creature attacks -> open if opponent has any creature that can attack), plus `p.granted_firebending > 0`, while respecting `!p.abilities_lost && !p.face_down`.
4. **Rule 3 "shown blue and tapped out" & `playable_now` (`tla.rs`, `impact.rs:167-172`):**
   - TLA's four blue dual lands (`Airship Engine Room`, `Meditation Pools`, `North Pole Gates`, `Serpent's Pass`) put their mana abilities in `activated_abilities`, which `knowledge.rs:628-632` already folds into `profile.mana_colors` (MTG-659's Python prototype missed them).
   - Five-color fixing lands (`Jasmine Dragon Tea Shop`, `Tarnished Citadel`, `White Lotus Hideout`) set all 5 WUBRG bits (`0b01_1111`) in `mana_colors`; excluding `(mana_colors & 0b01_1111) == 0b01_1111` prevents false positives in non-blue decks.
   - `opponent_shown_blue` reads strictly public zones (`opponent_permanents` with `!face_down`, `opponent_cards` in `Graveyard|Exile` with `!face_down`, and opponent `stack_objects`) and never touches `main_counts` or hidden hands.
   - "Tapped out" is `Mana::visible(board, false).total == 0`.
   - `playable_now` currently returns `false` in opponent's `Main`, `PostcombatMain`, `Upkeep`, and `Draw`; Policy B must unlock instant creature removal at any empty-stack priority step when `opponent_shown_blue_tapped_out` holds ("cast at the first priority").
5. **Rule 4 profitable own attack (`managym/src/agent/heuristic/combat.rs:1114-1145`):**
   - `blocker_relief` already evaluates whether removing an untapped opposing creature unblocks a ready attacker, but its `alternative` check compares only remaining toughness (so a 1/3 falsely looks equivalent to a 4/2, and a 3/2 fails to count as an alternative to a 1/4) and omits `CantAttackOrBlock`.
   - Add `combat::opens_profitable_attack(board, target)` checking `!target.tapped`, `!attached_restriction(board, target.id, Restriction::CantAttackOrBlock)`, and whether some ready attacker is stopped by `target` (`outcome` kills attacker or leaves blocker alive) and NOT stopped by any other eligible untapped opposing blocker.
6. **Target selection consistency (`priority.rs:375-397`, `impact.rs:782-930`):**
   - When an instant creature-removal spell is cast during a narrow timing window (e.g. opp `BeginningOfCombat` for an attack-trigger creature, own `BeginningOfCombat` for a blocker, or opp `DeclareAttackers` for an attacker), `priority::target` restricts opposing-creature candidates to window-eligible targets when at least one offered target is eligible (falling back to normal `harm()` otherwise). This guarantees casting for an attack trigger actually targets the attack-trigger creature rather than a bigger vanilla creature.
7. **Fixed sampling seeds across arms (`manabot/eval/pairing.py:133-148`, `manabot/eval/match.py:45-66`):**
   - `admit_pairing` hashes `opponent` into `EvaluationKey.anchor_cohort_sha256`, which changes `derive_seed` for `candidate` whenever the heuristic changes (confirmed in `experiments/reports/native_heuristic_v4.md:46`).
   - Therefore `experiments/instant_removal_timing.py` drives `RecordedVectorEnv` + `policy_cache` + `checkpoint_sampler` directly with an explicit fixed `player_seed` per `(deal, leg)` shared identically across `v4`, `A`, and `B`, verifies every finished `GameEnd.inputs` via full `managym.Env` replay, and touches zero production `manabot/eval/` seed logic.
8. **Local assets & speed verified:**
   - Local corpus (`/Users/jack/src/manabot.train-on-colab/experiments/data/mtg409/pools-v2/corpus.json`, SHA-256 `fcf307a5...`, 873 held-out pools = up to 436 deals) and checkpoint (`/Users/jack/src/manabot.analysis/.runs/v-calibration/policy/00002000-raw.safetensors`, SHA-256 `26ff27b7...`, `w160l8@40902-u2000`) are present locally.
   - Probe on M4 Max MLX ran 4 held-out deals (16 games) with full replay checks in 6.4 s (~2–3 min per 160-deal arm, ~6–9 min for all 3 arms at USD 0).
9. **Archived overlays when version bumps (`tests/eval/test_tla_report.py:52-196`):**
   - `tla_control.heuristic_panel` filters `HEURISTIC_ARCHIVE` by `evaluation.version == HEURISTIC_VERSION`. Bumping to `"native-v5"` keeps `tla-v2` on `"native-v4"` and stops overlaying `tla-v2` heuristic curves on new `native-v5` reports; `tests/eval/test_tla_report.py` tests that relied on `tla-v2` matching `HEURISTIC_VERSION` will use synthetic `HEURISTIC_VERSION` archive entries via its existing `register_heuristic_tournaments` helper, while asserting `tla-v2` (`native-v4`) is omitted just like `tla-v1` (`native-v3`).

## Bold choices made for review

- **Profile-driven non-fallback gating (not a card-name whitelist):** applies generally across TLA, FDN, M12, and all future sets; passed over hardcoding TLA spell names (as MTG-659 did) or zeroing creature harm inside `impact_part` (causes face-burn / Clue-tuck regressions).
- **No forced mana reservation:** holding instant removal does not skip developing creatures on curve; passed over MTG-659's synthetic mana-reserve tell, which was designed to leak hand information rather than maximize win rate.
- **Exclude 5-color any-color lands from "shown blue":** avoids false positives from `Jasmine Dragon Tea Shop` / `White Lotus Hideout` while catching `Island`, `Agna Qel'a`, and all 4 blue dual lands via `profile.mana_colors`.
- **160 held-out deals (640 games/arm, 1,920 total) & shipping rule:** matches `native_heuristic_v4.md` held-out scale with tight paired deal-bootstrap CIs (~1–2 pp SE) in ~8 minutes locally at USD 0. Shipping rule frozen before scoring: ship Policy B as `native-v5` if B beats `native-v4` and A does not beat B with paired 95% CI strictly > 0; ship Policy A if A beats `native-v4` and beats B with paired 95% CI strictly > 0; stop and record refutation without shipping if both A and B lose to `native-v4` with paired 95% CI strictly < 0.
- **Delete temporary multi-mode scaffolding before landing `native-v5`:** keep `RemovalTiming` and private `_heuristic_with_timing` only through the frozen comparison commit (Passes 1–2), then collapse `managym::agent::heuristic` to the single winning steady-state path in Pass 3 (matching `native_heuristic_v4.md`'s commit-pinned reproduction model and keeping `heuristic_source_paths()` and `managym.__init__.pyi` free of dead flags).

## Affected surfaces and consumers

- **Engine selector:** `managym/src/agent/heuristic/{knowledge.rs, combat.rs, impact.rs, priority.rs, mod.rs, tests.rs}`
- **Temporary comparison binding (Passes 1–2 only, removed in Pass 3):** `managym/src/python/{heuristic_bindings.rs, bindings.rs}` (private `_heuristic_with_timing` via `setattr`, off `managym.__init__.pyi`)
- **Heuristic version & anchor registration:** `manabot/sim/heuristic.py` (`HEURISTIC_VERSION = "native-v5"`, `HEURISTIC_COMPUTE_CLASS = "heuristic-cpu-v5"`)
- **Archive & recipe ledger:** `manabot/recipes/tla_trophy_cohort.py` (historical `native-v3` and `native-v4` preserved verbatim), `manabot/recipes/tla_trophy.md` (notes updated for `native-v5` anchor; `Comparisons` table preserved verbatim)
- **Experiment & report:** `experiments/instant_removal_timing.py`, `experiments/reports/instant_removal_timing.md`
- **Docs:** `docs/engine.md`, `docs/evaluation.md`
- **Tests:** `managym/src/agent/heuristic/tests.rs`, `tests/sim/test_heuristic.py`, `tests/eval/test_tla_report.py`, `tests/eval/test_vector_eval.py`, `tests/training/test_tla_trophy_cohort.py`

## Absent states, error states, and operational boundary

- **Viewer-safety (closed decklists):** `opponent_shown_blue` reads only public battlefield/graveyard/exile/stack objects (never `main_counts`, `unseen_counts`, or `face_down` objects). Tested in Rust and Python.
- **Target fallback:** if a `ChooseTarget` prompt offers no window-eligible opposing creature, `priority::target` falls back to standard `harm()` scoring so it never stalls or targets friendly permanents.
- **Version mismatch:** `require_heuristic_version` rejects `"native-v4"` and `"native-v3"` with `"Use a new tournament for the current version"`.
- **Operational limits:** selector mean < 50 µs, max CPU < 1 ms, 128 self-play games < 5 s on M4 Max; 0 invalid / 0 divergent games on replay; local USD 0 cost cap.
- **Security & privacy:** no credentials, auth, secrets, outbound telemetry, or deployment surfaces touched (`lf security-review` not required).

## Exclusions

- Combat tricks, counterspells, instant card draw, tap/freeze/cant-block effects (`Removal::Tap|Freeze|CantBlock`), flash permanents (`Aang's Iceberg`, `Aang, Swift Savior`), and non-empty-stack Aura 2-for-1 responses stay on `native-v4` behavior.
- No re-scoring of archived `tla-v1` or `tla-v2` control runs on `native-v5`.
- No public API changes to `managym.Heuristic` or `tests/public_api.json`.

## What goes

- Pass 3 deletes temporary `RemovalTiming` variants/dispatch and the private `_heuristic_with_timing` PyO3 helper added in Pass 1.
- Stale `"native-v4"` current-version assertions in `tests/sim/test_heuristic.py`, `tests/eval/test_vector_eval.py`, and `tests/eval/test_tla_report.py` are updated to `"native-v5"`.
- Own-main instant-removal test setups in `managym/src/agent/heuristic/tests.rs` (`heuristic_combines_two_creatures_to_kill_with_allies_at_last`, `heuristic_priority_holds_removal_for_a_threat_or_a_lane`) are updated to the new timing windows.

## Passes

### Pass 1: Implement Policies A & B, directed tests, comparison harness, and freeze prediction
- Implement `RemovalTiming::{Immediate, HoldCombatOrEnd, PlayerExceptions}` across `knowledge.rs`, `combat.rs`, `impact.rs`, `priority.rs`, and `mod.rs`, plus private `managym._managym._heuristic_with_timing` (registered via `setattr`, leaving `managym.Heuristic` unchanged during comparison).
- Add comprehensive Rust unit tests verifying every rule (Rules 1–5), A vs B vs v4 contrast, non-fallback (`Lightning Strike`, `Lost Days` + Clue, `Sandbenders' Storm`), attack triggers (`Fire Nation Cadets`, `Fire Navy Trebuchet`, Firebending, `abilities_lost`), blue detection (Island, dual lands, graveyard/exile, 5-color land exclusion, closed-decklist privacy), `opens_profitable_attack`, and target consistency.
- Build `experiments/instant_removal_timing.py` (fixed-seed 3-arm matched TLA runner over `RecordedVectorEnv` + `checkpoint_sampler`, full `managym.Env` replay verification, instant-removal timing census, divergent replay example extractor, paired deal-bootstrap CIs, and 32-deal self-play latency benchmark).
- Smoke-test on 4 **training** deals (16 games/arm) to confirm 0 invalid/divergent games, identical `w160l8` sampling seeds/prefixes across arms, expected timing shift, and low selector latency.
- Commit the opening paragraph of `experiments/reports/instant_removal_timing.md` (question, numeric prediction, refuting result, shipping rule, USD 0 local cost cap) and the harness BEFORE running held-out deals.

### Pass 2: Run 160-deal held-out comparison and publish empirical report
- Run `experiments/instant_removal_timing.py --split held_out --deals 160 --timing-deals 32` locally on MLX against `w160l8@40902-u2000` (1,920 replay-verified games, USD 0).
- Confirm 0 invalid/divergent games and latency budgets across all 3 arms.
- Fill `experiments/reports/instant_removal_timing.md` with paired score deltas and 95% deal-bootstrap CIs (`A − v4`, `B − v4`, `B − A`), observed timing breakdowns (turn × step × stack, holds, exception triggers), concrete divergent replay examples, selector latency cost, and the frozen commit + reproduction commands.

### Pass 3: Ship winning policy as `native-v5`, clean scaffolding, update ledger, docs, and tests
- Collapse `managym/src/agent/heuristic/` to the single winning policy per the frozen decision rule and delete `RemovalTiming` and `_heuristic_with_timing`.
- Bump `HEURISTIC_VERSION = "native-v5"` and `HEURISTIC_COMPUTE_CLASS = "heuristic-cpu-v5"` in `manabot/sim/heuristic.py`.
- Keep `HEURISTIC_ARCHIVE` historical entries untouched; update `manabot/recipes/tla_trophy.md`, `docs/engine.md`, `docs/evaluation.md`, and the Rust + Python test suites.
- Rebuild `managym`, run all acceptance checks (`cargo test`, focused `pytest` including `test_public_api_contract.py` and `test_package_boundaries.py`, `scripts/public_api.py check`, and a final 32-deal `native-v5` self-play latency check), and leave a clean committed tree.
