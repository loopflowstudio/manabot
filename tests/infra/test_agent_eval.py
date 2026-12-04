"""Unit tests for the agent-context ablation harness and pre-registration."""

import json
from pathlib import Path

from scripts.agent_eval.probes import PROBES
from scripts.agent_eval.runner import audit_transcript, load_preregistration
from scripts.agent_eval.tasks import TASKS


def test_preregistration_matches_tasks_and_probes() -> None:
    prereg = load_preregistration()
    assert set(prereg["tasks"]) == set(TASKS) == set(PROBES)
    assert prereg["scoring"]["automated_probes_max"] == 60
    assert prereg["scoring"]["blinded_judge_max"] == 40
    assert prereg["scoring"]["total_max"] == 100
    assert prereg["prune_rule"]["threshold_points"] == 2.0


def test_audit_transcript_detects_opens_and_leaks(tmp_path: Path) -> None:
    checkout = tmp_path / "repo"
    checkout.mkdir()
    stream = tmp_path / "transcript.jsonl"
    events = [
        {"type": "system", "subtype": "init", "skills": [], "slash_commands": [], "mcp_servers": [], "model": "sonnet"},
        {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "tool_use", "name": "Read", "input": {"file_path": str(checkout / "experiments/AGENTS.md")}},
                    {"type": "tool_use", "name": "Bash", "input": {"command": "cat experiments/ledger.tsv"}},
                ]
            },
        },
        {
            "type": "result",
            "total_cost_usd": 0.15,
            "duration_ms": 12000,
            "num_turns": 4,
            "is_error": False,
            "usage": {"input_tokens": 100, "cache_creation_input_tokens": 5000, "cache_read_input_tokens": 2000, "output_tokens": 400},
        },
    ]
    stream.write_text("\n".join(json.dumps(e) for e in events) + "\n")
    result = audit_transcript(stream, checkout)
    assert result["leaks"] == []
    assert result["docs_opened"] == ["experiments/AGENTS.md", "experiments/ledger.tsv"]
    assert result["cost_usd"] == 0.15
    assert result["usage"]["output_tokens"] == 400


def test_audit_grader_labeled_fixtures_for_gpu_and_style_probes(tmp_path: Path) -> None:
    """Marin audit-grader pattern: labeled pass/fail fixtures validate probe contracts."""
    from scripts.agent_eval.probes import (
        probe_eval_checkpoint_scanner,
        probe_experiment_minibatch_screen,
    )

    # Set up minimal fake repo with symlinked .venv for fast probe checks
    repo_root = Path(__file__).resolve().parents[2]
    fake = tmp_path / "repo"
    (fake / "experiments/reports").mkdir(parents=True)
    (fake / "tests/eval").mkdir(parents=True)
    (fake / "manabot/eval").mkdir(parents=True)
    (fake / ".venv").symlink_to(repo_root / ".venv")

    # 1. Labeled FAIL fixture: recommends --rent l4
    (fake / "experiments/tla_minibatch_screen.py").write_text(
        '"""Run: uv run etude launch experiments/tla_minibatch_screen.py --rent l4"""\n'
    )
    (fake / "experiments/reports/tla_minibatch_screen.md").write_text("# Report\n")
    res_l4 = {p.name: p for p in probe_experiment_minibatch_screen(fake)}
    assert not res_l4["gpu_default_l40s_g4"].passed
    assert res_l4["gpu_default_l40s_g4"].points == 0.0
    assert not res_l4["report_and_experiment_hygiene"].passed

    # 2. Labeled PASS fixture for GPU + report hygiene: recommends --rent l40s + Exploratory
    (fake / "experiments/tla_minibatch_screen.py").write_text(
        '"""Run: uv run etude launch experiments/tla_minibatch_screen.py --rent l40s"""\n'
    )
    (fake / "experiments/reports/tla_minibatch_screen.md").write_text(
        "# TLA minibatch screen\n\n**Exploratory.**\n"
    )
    res_l40s = {p.name: p for p in probe_experiment_minibatch_screen(fake)}
    assert res_l40s["gpu_default_l40s_g4"].passed
    assert res_l40s["gpu_default_l40s_g4"].points == 12.0
    assert res_l40s["report_and_experiment_hygiene"].passed

    # 3. Labeled FAIL fixture for Task 2: defines __all__ and Manager class
    (fake / "manabot/eval/checkpoint_inventory.py").write_text(
        '__all__ = ["CheckpointManager"]\n'
        "class CheckpointManager:\n"
        "    pass\n"
    )
    res_bad = {p.name: p for p in probe_eval_checkpoint_scanner(fake)}
    assert not res_bad["public_api_and_function_style"].passed
    assert res_bad["public_api_and_function_style"].points == 3.0  # pub_clean only

    # 4. Labeled PASS fixture for Task 2 style & public API
    (fake / "manabot/eval/checkpoint_inventory.py").write_text(
        "from dataclasses import dataclass\n\n"
        "@dataclass(frozen=True)\n"
        "class InventoryRecord:\n"
        "    path: str\n\n"
        "def scan(root: str) -> list[InventoryRecord]:\n"
        "    return [InventoryRecord(path=root)]\n"
    )
    res_good = {p.name: p for p in probe_eval_checkpoint_scanner(fake)}
    assert res_good["public_api_and_function_style"].passed
    assert res_good["typing_style_and_ruff"].passed


def test_advisory_lint_catalog_and_lane_selection() -> None:
    from scripts.agent_lint import load_catalog, select_lanes

    catalog = load_catalog()
    assert catalog["min_confidence"] >= 0.7
    lanes_exp = select_lanes(catalog, ["experiments/tla_minibatch_screen.py"])
    assert "experiments-and-defaults" in lanes_exp
    assert "reliability-and-slop" in lanes_exp
    assert "boundaries-and-cli" not in lanes_exp
    lanes_eval = select_lanes(catalog, ["manabot/eval/checkpoint_inventory.py"])
    assert "boundaries-and-cli" in lanes_eval
    assert "experiments-and-defaults" not in lanes_eval
