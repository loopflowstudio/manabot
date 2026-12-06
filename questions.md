# Open questions & assumptions (MTG-680)

Assumptions taken in headless `experiment-design` mode; each is reversible.

1. **Etude `Scenarios` / `Scorecard` template wiring blocked on `etude-sdk 0.6.0` migration (Scope 1 & 2):**
   - `loopflowstudio/etude` PR #170 (`ed189b31`, Task `34651b`) implemented `etude.Scenarios`, `etude.Scenario`, and `etude.report.Scorecard`, and shipped only in `etude-sdk==0.6.0` (not `0.5.1`, `0.5.2`, or `0.5.3`).
   - `manabot` is currently locked to `etude-sdk==0.5.1` (`pyproject.toml`, `uv.lock`, `play-runtime`), and this host still operates on `~/.etude/launcher.sqlite` with `MTG-735` / `MTG-417` unstarted. Upgrading to `etude-sdk 0.6.0` is a breaking infrastructure migration (removing `launcher.sqlite`, `etude.controller.*`, `etude.eval.resources`, `etude-sdk[s3]`, `etude-sdk[eval]`, and requiring Etude Server).
   - Following `experiment-design` rule 3 (keep software/infra prerequisites separate from experiment PRs), we do not bump `etude-sdk` to `0.6.0` inside this experiment branch. We document the exact dependency and design for wiring `manabot/eval/tactics_eval.py` into `manabot/eval/tla_control.py` (`experiments/tla_trial_template.py`) once `manabot` migrates to `etude-sdk>=0.6.0`, and proceed with all unblocked Scope 3 measurements now.
2. **Standing Etude experiment template target:**
   - The MTG-680 brief referenced `experiments/tla_frontier.py`, which is the legacy frozen `tla-frontier-c5fba4` study; the standing TLA trophy trial template is `experiments/tla_trial_template.py` backed by `manabot/eval/tla_control.py` (`control_evaluations`, `control_report`). Once `etude-sdk 0.6.0` lands, wiring tactics into `tla_control.py` gives every new trial copied from `tla_trial_template.py` automatic `Scorecard` + `Curve` panels.
3. **38-basic shell causal intervention design:**
   - Verified empirically that under `decklists="closed"`, `managym` still exposes hero's own 40-card `main_counts` (`managym/src/agent/observation.rs:110`), while `opponent.main_counts` is `None`.
   - The `tla-shell` control replaces 17–21 excess hero basic lands with non-overlapping spells from the best-matching real 17Lands TLA trophy deck in `experiments/regimes/tla-frontier-c5fba4-w64.json` (target 17 basics / 23 spells, keeping ≥11 basics in library after setup) and parks all filler spells on `library_bottom` before `prelude`. This keeps board, hand, graveyard, exile, life, stack, turn, phase, offered actions, draws through `win_by`, and villain hidden-hand worlds identical while moving hero's `main_counts` tokens in-distribution.
4. **Non-land-draw probe scope:**
   - Covers all 36 draw-capable single-world TLA positions: all 14 `root_hand` positions (parking candidate on `library_bottom` during prelude then swapping 1 hand basic for candidate at the root, eliminating the 592 prelude-stop failures from MTG-535's concept review) plus all 22 `later_draw` positions (`win_by > turn`, placing candidate on top of villain's library via `move_card(basic, to="hand") + clear_hand(VILLAIN)`), using the full `NODE_LIMIT = 200_000`.
5. **No pre-set switch/verdict bar:**
   - Following `experiments/AGENTS.md` and `docs/experiments.md`, the opening paragraph states explicit expectations and confounds without a pre-set pass/fail threshold; the recommendation will be written from the full evidence in `experiment-report`.
