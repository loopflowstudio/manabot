"""Keep agent instructions discoverable, bounded and intact."""

from pathlib import Path
import re
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
ROOT_GUIDE = Path("AGENTS.md")
GUIDE_LIMIT = 18_000


def test_guides_are_routed_bounded_and_linked() -> None:
    output = subprocess.check_output(
        (
            "git",
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
            ":(glob)**/AGENTS.md",
            ":(glob)**/CLAUDE.md",
        ),
        cwd=ROOT,
    )
    paths = {Path(name) for name in output.decode().split("\0") if name}
    guides = {path for path in paths if path.name == ROOT_GUIDE.name}
    aliases = paths - guides
    assert ROOT_GUIDE in guides
    assert aliases == {guide.with_name("CLAUDE.md") for guide in guides}
    for guide in sorted(guides):
        path = ROOT / guide
        assert path.is_file() and not path.is_symlink(), guide
        size = path.stat().st_size
        assert size <= GUIDE_LIMIT, f"{guide} is {size:,} bytes (limit {GUIDE_LIMIT:,})"
        alias = path.with_name("CLAUDE.md")
        assert alias.is_symlink() and alias.readlink() == ROOT_GUIDE, alias

    root = (ROOT / ROOT_GUIDE).read_text()
    assert root.startswith("## Subsystem guides\n\n")
    routing = root.split("\n\n", 2)[1].splitlines()
    routed: list[Path] = []
    for instruction in routing:
        match = re.fullmatch(
            r"- Before working under `([^`]+/)`, read `\1AGENTS\.md`\.", instruction
        )
        assert match, instruction
        routed.append(Path(match[1]) / ROOT_GUIDE)
    assert len(routed) == len(set(routed)), "Duplicate guide in the routing table"
    assert set(routed) == guides - {ROOT_GUIDE}


@pytest.mark.parametrize(
    ("path", "headings"),
    (
        (ROOT_GUIDE, {"Commands"}),
        (
            Path("manabot/RESEARCH.md"),
            {
                "What we know",
                "Earlier: the search era",
                "Durable progress",
                "How we measure",
                "Skill rating contract",
            },
        ),
    ),
)
def test_linked_headings_are_preserved(path: Path, headings: set[str]) -> None:
    present = set(re.findall(r"^#{1,6} (.+)$", (ROOT / path).read_text(), re.MULTILINE))
    assert headings <= present
