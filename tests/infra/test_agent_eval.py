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
