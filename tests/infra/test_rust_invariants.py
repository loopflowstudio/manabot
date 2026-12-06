"""Fast static checks enforcing Rust engine invariants without recompiling."""

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]


def test_no_card_specific_literals_in_engine_flow() -> None:
    """Engine flow stays generic; card-specific logic belongs in card definitions."""
    card_key = re.compile(r'==\s*"[a-z0-9]{3}\.[a-z0-9_]+"')
    card_name = re.compile(r'\.(?:name|key)\s*==\s*"[^"]+"')
    violations: list[str] = []
    for path in sorted((ROOT / "managym/src/flow").rglob("*.rs")):
        rel = path.relative_to(ROOT)
        if (
            "tests" in rel.parts
            or path.name == "tests.rs"
            or path.name.endswith("_tests.rs")
        ):
            continue
        code = path.read_text().split("#[cfg(test)]")[0]
        for lineno, line in enumerate(code.splitlines(), start=1):
            if card_key.search(line) or card_name.search(line):
                violations.append(f"{rel}:{lineno}: {line.strip()}")
    assert violations == []


def test_flow_and_agent_index_effective_activated_abilities() -> None:
    """Activation, payment, and offer code reads effective characteristics, not printed."""
    pattern = re.compile(r"\.printed\.activated_abilities|card\.activated_abilities")
    roots = [
        *sorted((ROOT / "managym/src/flow").rglob("*.rs")),
        *sorted((ROOT / "managym/src/agent").glob("action*.rs")),
        *sorted((ROOT / "managym/src/agent").glob("decision*.rs")),
        *sorted((ROOT / "managym/src/agent").glob("observation*.rs")),
    ]
    violations: list[str] = []
    for path in roots:
        code = path.read_text().split("#[cfg(test)]")[0]
        for lineno, line in enumerate(code.splitlines(), start=1):
            if pattern.search(line):
                violations.append(f"{path.relative_to(ROOT)}:{lineno}: {line.strip()}")
    assert violations == []


def test_scene_token_writers_use_unchecked_serializers() -> None:
    """Scene writers use unchecked serializers so unreadable slots stay recoverable."""
    checked = re.compile(r"\b(?:into_rules_tokens|definition_tokens|rules_tokens)\s*\(")
    violations: list[str] = []
    for path in sorted((ROOT / "managym/src/scene").rglob("*.rs")):
        if path.name == "tests.rs":
            continue
        code = path.read_text().split("#[cfg(test)]")[0]
        for lineno, line in enumerate(code.splitlines(), start=1):
            if checked.search(line):
                violations.append(f"{path.relative_to(ROOT)}:{lineno}: {line.strip()}")
    assert violations == []


def test_decision_memory_labels_use_owner_prefix() -> None:
    """Decision-memory vocabulary labels keep an explicit DecisionMemory:: owner prefix."""
    text = (ROOT / "managym/src/agent/decision_memory.rs").read_text()
    assert 'format!("DecisionMemory::{name}")' in text


def test_runtime_env_and_python_use_fallible_projections() -> None:
    """Runtime env and Python boundary code uses fallible try_* projections, not panicking wrappers."""
    panicking = re.compile(
        r"\b(?:Observation::(?:new|for_player(?:_with_events)?)"
        r"|search_state::witness|build_continuation_frames)\s*\("
    )
    roots = [
        ROOT / "managym/src/agent/env.rs",
        ROOT / "managym/src/agent/rollout_pool.rs",
        ROOT / "managym/src/decision_context.rs",
        *sorted((ROOT / "managym/src/python").rglob("*.rs")),
    ]
    violations: list[str] = []
    for path in roots:
        code = path.read_text().split("#[cfg(test)]")[0]
        for lineno, line in enumerate(code.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("//"):
                continue
            if panicking.search(line):
                violations.append(f"{path.relative_to(ROOT)}:{lineno}: {stripped}")
    assert violations == []
