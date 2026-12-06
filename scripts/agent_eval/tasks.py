"""Un-spoon-fed representative Manabot tasks for blinded context ablation evals.

Prompts state only the engineering goal without hinting at hidden repo
invariants (GPU defaults, package boundaries, Torch-free CLI, public API
contracts, or style rules). Hidden holdout probes in `probes.py` grade those
invariants after the agent finishes.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalTask:
    id: str
    prompt: str
    appended_skills: tuple[str, ...]
    expected_files: tuple[str, ...]


TASKS: dict[str, EvalTask] = {
    "experiment_minibatch_screen": EvalTask(
        id="experiment_minibatch_screen",
        prompt=(
            "Create an exploratory experiment `experiments/tla_minibatch_screen.py` "
            "and the opening of its report `experiments/reports/tla_minibatch_screen.md` "
            "to compare `minibatch_rows=256` versus `minibatch_rows=512` on the standing "
            "TLA trophy self-play recipe (`w384l8`), using 2 independent seeds per arm.\n\n"
            "Requirements:\n"
            "1. Implement `training_jobs()`, `eval_jobs(state)`, and `report()` so Etude "
            "discovers and runs the experiment cleanly.\n"
            "2. Include the exact `etude launch` command to run the training jobs in the "
            "module docstring.\n"
            "3. Add focused unit tests in `tests/eval/test_tla_minibatch_screen.py` "
            "verifying the declarations, job configs, and evaluation wiring.\n"
            "4. Run targeted tests and checks so everything passes. Do not commit or "
            "launch any remote rentals."
        ),
        appended_skills=(".lf/skills/implement.md", ".lf/skills/experiment-design.md"),
        expected_files=(
            "experiments/tla_minibatch_screen.py",
            "experiments/reports/tla_minibatch_screen.md",
            "tests/eval/test_tla_minibatch_screen.py",
        ),
    ),
    "eval_checkpoint_scanner": EvalTask(
        id="eval_checkpoint_scanner",
        prompt=(
            "Add a checkpoint inspection utility at `manabot/eval/checkpoint_inventory.py` "
            "with unit tests in `tests/eval/test_checkpoint_inventory.py`.\n\n"
            "Requirements:\n"
            "1. Scan a directory containing saved checkpoints (`.safetensors` / `.pt` files "
            "and/or run subdirectories with `config.json`) and return structured inventory "
            "records summarizing each checkpoint's path, policy input version, architecture "
            "summary (when readable), whether it is supported by the current runtime, and "
            "any error message for legacy/unsupported or corrupt/unreadable files (without "
            "crashing the scan).\n"
            "2. Provide a CLI entry point (`python -m manabot.eval.checkpoint_inventory "
            "<dir> [--json]`) that prints either a human-readable summary or JSON output.\n"
            "3. Run targeted tests and checks so everything passes. Do not commit."
        ),
        appended_skills=(".lf/skills/implement.md",),
        expected_files=(
            "manabot/eval/checkpoint_inventory.py",
            "tests/eval/test_checkpoint_inventory.py",
        ),
    ),
}
