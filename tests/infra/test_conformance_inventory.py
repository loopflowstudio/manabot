from pathlib import Path


def test_conformance_inventory() -> None:
    root = Path(__file__).resolve().parents[2] / "conformance"
    files = {
        "README.md",
        "__init__.py",
        "authored_match_parity.py",
        "authored_match_receipt.py",
        "authority_probe.py",
        "learn_lesson_evidence.py",
        "authored-match-w17-v2/release-stack-ur-vs-gw-seed-0.json",
        "authored-match-parity-w17-v2/release-live-headless-replay-seed-0.json",
        "public-commitment-parity-w17-v1/release-live-replay-hypothesis-seed-0.json",
        "public-commitment-parity-w17-v2/release-live-replay-hypothesis-seed-0.json",
        "semantic-kernel-w17-v6/evidence.json",
        "semantic-kernel-w17-v6/manifest.json",
        "semantic-kernel-w17-v6/phase-overlap.json",
    }
    expected = files | {
        f"{parent.as_posix()}/"
        for file in files
        for parent in Path(file).parents
        if parent != Path(".")
    }
    actual = {
        path.as_posix() + ("/" if entry.is_dir() else "")
        for entry in root.rglob("*")
        if "__pycache__" not in (path := entry.relative_to(root)).parts
    }
    assert actual == expected, (
        "Use ./scripts/record-conformance to update the active receipts in place. "
        f"Unexpected: {sorted(actual - expected)}. Missing: {sorted(expected - actual)}."
    )
