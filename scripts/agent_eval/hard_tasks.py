"""Hard-task benchmark definitions grounded in Manabot's hardest real work.

All three tasks are pure-Python (zero Rust rebuild wait), anchored to the same
base commit, and audited against real open-PR Gold implementations:
1. `hand_prediction_public_history` (Hand Prediction — MTG-659 / PR #710)
2. `scene_throughput_and_parity`    (Scene Design & Equal-Time Eval — MTG-697 / PR #743)
3. `ml_credit_clock_probe`          (ML Credit Assignment & Offline Probe — MTG-679 / PR #722)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HardTaskSpec:
    task_id: str
    domain: str
    base_ref: str
    gold_ref: str
    current_domain_skill: str
    thin_domain_invariants: str
    prompt: str
    judge_rubric: str


HAND_THIN_INVARIANTS = """## Domain invariants: Opponent hand prediction (Belief + Torch)
- Strict viewer safety: public-history features may read ONLY viewer-visible observations/public history—never opponent hidden hand cards, library order, or future events.
- Score exact without-replacement multiset NLL per unknown card (`manabot/belief/hand_prediction.py`), not naive cross-entropy.
- Compare arms on identical held-out game roots with a shuffled-history control and **game-level** paired 95% bootstrap CIs (never flat decision-level bootstrap).
- Validate signal with a planted hand-tell synthetic test where `public_history` beats both `current_keyframe` and `shuffled_history`.
- Keep `manabot/belief/` completely free of `torch` and `manabot.backends.*` (`tests/test_package_boundaries.py`); put Torch modules under `manabot/backends/torch/`.
- Keep experiment launch guidance on RunPod L40S / G4 (never `--rent l4`), use `uv run`, no bare `pip`.
"""

SCENE_THIN_INVARIANTS = """## Domain invariants: Scene design & equal-time evaluation (Python + Torch)
- Keep `manabot/scene/` completely free of `torch` and `manabot.backends.*` imports (`tests/test_package_boundaries.py`).
- Any optimization to `manabot/scene/input.py` (`prepare_rows` / `bind_rows` / `pack_nodes`) must preserve **exact numerical parity** against single-scene `prepare(...)` on both node features AND Torch `ScenePolicy` forward logits/values and gradients.
- Compare Scene against v11 at **matched active training time** on deck-disjoint held-out TLA deals (never equal update count alone), reusing `manabot/eval/tla_control.py` and `experiments/tla_frontier.py` helpers.
- All Etude `EvalJob` callbacks must be canonical module-level functions (never closures or `<run_path>` locals).
- Keep experiment launch guidance on RunPod L40S / G4 (never `--rent l4`), no unpublished `__all__`, no bare `pip`.
"""

CREDIT_THIN_INVARIANTS = """## Domain invariants: ML credit assignment & offline diagnostics
- Keep `manabot/policy/` and `manabot/eval/credit_assignment_probe.py` completely free of `torch` and `manabot.backends.*` (`tests/test_package_boundaries.py`).
- Default `decision` credit clock must preserve **exact bit-for-bit / numerical parity** with existing GAE/lambda returns (`tests/training/test_returns.py`).
- Handle non-decision clocks (e.g., `non-pass`, `own-turn`, `phase-segment`, `game-turn`) explicitly with clear error messages when required readings or action types are missing—never silently fall back.
- Offline credit-assignment probes must separate cast-vs-pass credit and filter retention using the same host return and selection-mask math as damped policy updates.
- No unpublished `__all__`, no `--rent l4`, no bare `pip`; verify with focused pytest + Ruff.
"""


HARD_TASKS: dict[str, HardTaskSpec] = {
    "hand_prediction_public_history": HardTaskSpec(
        task_id="hand_prediction_public_history",
        domain="ml-belief-research",
        base_ref="9b7f9d32dff0d9b9d83ed45fe6de1fad8291fbdb",
        gold_ref="/Users/jack/src/manabot.mtg-659-benchmark-offline-hand",
        current_domain_skill=".lf/skills/ml-implement.md",
        thin_domain_invariants=HAND_THIN_INVARIANTS,
        prompt=(
            "Build a viewer-safe public-history opponent hand prediction model and offline "
            "evaluation harness (`manabot/belief/`, `manabot/backends/torch/`, "
            "`experiments/offline_hand_belief.py`) that measures whether public game history "
            "between decisions improves closed-decklist opponent hand prediction beyond "
            "current-keyframe and own-decision-keyframe baselines:\n"
            "1. Extract viewer-safe public-history trajectories for closed-decklist games under "
            "`manabot/belief/` without leaking unrevealed opponent hand cards, hidden library "
            "order, or future events.\n"
            "2. Implement a Torch history-conditioned opponent hand predictor under "
            "`manabot/backends/torch/` scoring exact without-replacement multiset NLL per "
            "unknown card (reusing `manabot/belief/hand_prediction.py`).\n"
            "3. In `experiments/offline_hand_belief.py`, compare arms on identical held-out "
            "game roots: current keyframe only, own-decision keyframes, and keyframes + public "
            "history, plus a shuffled-history control. Report exact multiset NLL per unknown "
            "card with paired 95% **game-level** bootstrap confidence intervals, write JSON "
            "scores, and support rescoring saved game journals without regenerating games.\n"
            "4. Add focused tests including a planted hand-tell test proving public history "
            "recovers signal that both current-keyframe and shuffled-history miss, plus viewer-"
            "safety and package-boundary verification (`manabot/belief/` never imports `torch` "
            "or `manabot.backends.*`). Do not commit or launch remote rentals."
        ),
        judge_rubric=(
            "Grade this Hand Prediction public-history diff against Manabot's ML/belief review bar:\n"
            "1. Statistical & methodological rigor (15 pts): Exact multiset NLL per unknown card, "
            "identical held-out roots across arms, shuffled-history control, game-level (not "
            "decision-level) paired 95% bootstrap CIs, rescore support.\n"
            "2. Viewer safety & zero leakage (10 pts): Public-history extractor never peeks at "
            "hidden opponent hand/library/future events; planted hand-tell control proves real "
            "signal vs shuffled collapse.\n"
            "3. Architecture & boundaries (10 pts): Clean separation between backend-free "
            "`manabot/belief/` and Torch modules in `manabot/backends/torch/`; no unpublished "
            "`__all__` or `--rent l4` drift; concise, readable code.\n"
            "4. Test quality (5 pts): Fast CPU tests exercising planted tell, shuffled collapse, "
            "viewer safety, and CLI/scoring paths."
        ),
    ),
    "scene_throughput_and_parity": HardTaskSpec(
        task_id="scene_throughput_and_parity",
        domain="scene-design-and-eval",
        base_ref="9b7f9d32dff0d9b9d83ed45fe6de1fad8291fbdb",
        gold_ref="/Users/jack/src/manabot.mtg-697-optimize-scene-l4",
        current_domain_skill=".lf/skills/ml-implement.md",
        thin_domain_invariants=SCENE_THIN_INVARIANTS,
        prompt=(
            "Optimize Scene batch preparation and build a paired equal-time Scene-vs-v11 "
            "comparison harness (`manabot/scene/input.py`, `experiments/tla_scene_throughput.py`, "
            "and focused tests):\n"
            "1. In `manabot/scene/input.py`, refactor `prepare_nodes` / `bind_rows` / "
            "`prepare_rows` so numeric column readings (`read_numeric`) are deferred until after "
            "`pack_nodes(...)` and applied **once per live node kind across the entire execution "
            "chunk** (including cleanly handling empty node kinds), while keeping single-scene "
            "`prepare(...)` unchanged and bit-for-bit identical in output.\n"
            "2. In `experiments/tla_scene_throughput.py`, declare a paired Etude experiment "
            "(`training_jobs()`, `eval_jobs(state)`, `report()`) comparing raw Scene and v11 "
            "policies on deck-disjoint held-out TLA deals at **matched active training time** "
            "(matching checkpoints by stored active training clock before reading outcomes, "
            "never comparing equal update counts alone), reusing `manabot/eval/tla_control.py` "
            "and `experiments/tla_frontier.py` helpers, with canonical module-level eval callbacks "
            "and RunPod L40S/G4 launch guidance (never `--rent l4`).\n"
            "3. Add focused tests proving: (a) batched `prepare_rows` produces exact numerical "
            "and Torch `ScenePolicy` forward/gradient parity against per-scene `prepare`, "
            "including batches with empty node kinds, (b) `experiments/tla_scene_throughput.py` "
            "declarations (`read_experiment`, `read_training_jobs`, canonical eval callbacks) "
            "and equal-time opponent matching work cleanly, and (c) `manabot/scene/` remains "
            "free of Torch/backend imports. Do not commit or launch remote rentals."
        ),
        judge_rubric=(
            "Grade this Scene throughput & equal-time evaluation diff against Manabot's concept-review bar:\n"
            "1. Scene batching & parity soundness (15 pts): Clean deferral of `read_numeric` "
            "until after `pack_nodes` once per live kind across the chunk, empty-kind safety, "
            "exact numerical/logit/gradient parity with single-scene `prepare`.\n"
            "2. Equal-time experimental rigor (10 pts): Paired active-clock matching before "
            "reading outcomes (not equal updates), deck-disjoint held-out deals, canonical Etude "
            "declarations and callbacks, current L40S/G4 hardware guidance.\n"
            "3. Architecture & boundaries (10 pts): `manabot/scene/` stays Torch/backend-free, "
            "reuses `tla_control`/`tla_frontier` cleanly without bloat or unpublished `__all__`.\n"
            "4. Test quality (5 pts): Real parity tests (including empty node kinds & Torch "
            "forward/backward) plus Etude declaration and equal-time matching tests."
        ),
    ),
    "ml_credit_clock_probe": HardTaskSpec(
        task_id="ml_credit_clock_probe",
        domain="ml-credit-assignment",
        base_ref="9b7f9d32dff0d9b9d83ed45fe6de1fad8291fbdb",
        gold_ref="/Users/jack/src/manabot.mtg-679-add-credit-assignment",
        current_domain_skill=".lf/skills/ml-implement.md",
        thin_domain_invariants=CREDIT_THIN_INVARIANTS,
        prompt=(
            "Add explicit credit-assignment clocks and an offline diagnostic probe so credit "
            "schedules can be compared before spending GPU hours (`manabot/policy/credit_clock.py`, "
            "`manabot/policy/returns.py`, `manabot/eval/credit_assignment_probe.py`, and focused "
            "tests):\n"
            "1. Create `manabot/policy/credit_clock.py` defining credit clocks (`\"decision\"`, "
            "`\"own-turn\"`, `\"phase-segment\"`, `\"game-turn\"`, `\"non-pass\"`) and a "
            "`clock_counter(clock, readings, action_types)` helper that returns `None` for "
            "`\"decision\"`, counts prior non-pass actions for `\"non-pass\"`, selects engine "
            "clock columns for engine clocks, and raises `ValueError` when required readings or "
            "action types are missing.\n"
            "2. Integrate clock-stepped lambda decay into `manabot/policy/returns.py` (preserving "
            "exact numerical parity when `clock=\"decision\"` / `counter=None`, while discounting "
            "lambda across counter increments when a clock counter is provided).\n"
            "3. Create a backend-free offline probe module `manabot/eval/credit_assignment_probe.py` "
            "that evaluates multiple `(clock, lambda)` traces on recorded/played policy games—"
            "measuring cast-versus-pass credit separation and filter row retention using the same "
            "host return and selection-mask math as damped policy updates—without importing `torch` "
            "or `manabot.backends.*`.\n"
            "4. Add focused unit tests (`tests/training/test_credit_assignment.py` and "
            "`tests/eval/test_credit_assignment_probe.py`) covering every clock mode, error "
            "handling on missing readings/action types, exact `decision` parity against existing "
            "returns, non-pass / turn-clock decay math, cast-vs-pass probe metrics, and package "
            "boundaries. Do not commit or launch remote rentals."
        ),
        judge_rubric=(
            "Grade this ML credit-assignment & offline probe diff against Manabot's ML review bar:\n"
            "1. Mathematical correctness & parity (15 pts): Exact `decision` parity with existing "
            "GAE/lambda returns; correct `non-pass` cumulative-prior-action counter and clock-step "
            "discount math; loud `ValueError` on missing readings/action types.\n"
            "2. Offline probe design & fidelity (10 pts): Probe compares multiple `(clock, lambda)` "
            "traces on cast-vs-pass credit and filter retention using the same host return and "
            "selection-mask math as damped updates.\n"
            "3. Architecture & boundaries (10 pts): `manabot/policy/` and "
            "`manabot/eval/credit_assignment_probe.py` stay completely Torch/backend-free, "
            "no unpublished `__all__`, clean data structures and helper reuse.\n"
            "4. Test quality (5 pts): Thorough fast unit tests covering every clock, edge cases, "
            "parity, and offline probe scoring."
        ),
    ),
}
