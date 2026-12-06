from pathlib import Path


def test_conformance_inventory() -> None:
    root = Path(__file__).resolve().parents[2] / "conformance"
    expected = {
        "authored-match-w17-v2/release-stack-ur-vs-gw-seed-0.json",
        "authored-match-parity-w17-v2/release-live-headless-replay-seed-0.json",
        "public-commitment-parity-w17-v1/release-live-replay-hypothesis-seed-0.json",
        "public-commitment-parity-w17-v2/release-live-replay-hypothesis-seed-0.json",
        "semantic-kernel-w17-v6/evidence.json",
        "semantic-kernel-w17-v6/manifest.json",
        "semantic-kernel-w17-v6/phase-overlap.json",
    }
    hint = "Use ./scripts/record-conformance to update the active receipts in place."
    corpora = {p.name for p in root.iterdir() if p.is_dir() and p.name != "__pycache__"}
    assert corpora == {name.split("/")[0] for name in expected}, hint
    assert {
        p.relative_to(root).as_posix() for p in root.rglob("*.json") if p.is_file()
    } == expected, hint
