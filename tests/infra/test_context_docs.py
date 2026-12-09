"""Check agent guides, linked headings and the experiment ledger."""

import csv
from datetime import date
from pathlib import Path
import re
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
ROOT_GUIDE = Path("AGENTS.md")
ROOT_GUIDE_LIMIT = 6_000
SCOPED_GUIDE_LIMIT = 6_000
SKILL_LIMIT = 5_000
QA_GUIDE_LIMIT = 8_000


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
        limit = ROOT_GUIDE_LIMIT if guide == ROOT_GUIDE else SCOPED_GUIDE_LIMIT
        assert size <= limit, f"{guide} is {size:,} bytes (limit {limit:,})"
        alias = path.with_name("CLAUDE.md")
        assert alias.is_symlink() and alias.readlink() == ROOT_GUIDE, alias

    root = (ROOT / ROOT_GUIDE).read_text()
    assert root.startswith("## Subsystem guides\n\n")
    routing = root.split("\n\n", 2)[1].splitlines()
    expected = [
        f"- Before working under `{guide.parent}/`, read `{guide}`."
        for guide in guides - {ROOT_GUIDE}
    ]
    assert sorted(routing) == sorted(expected)


@pytest.mark.parametrize(
    ("path", "headings"),
    (
        (ROOT_GUIDE, {"Commands"}),
        (Path("managym/AGENTS.md"), {"Rust commands and bindings"}),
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


def test_experiment_ledger_schema_and_reports() -> None:
    path = Path("experiments/ledger.tsv")
    columns = ("date", "id", "area", "verdict", "lever", "effect", "report")
    areas = {"perf", "training", "arch", "eval", "belief", "engine"}
    verdicts = {"promoted", "kept", "rejected", "inconclusive", "deferred"}
    report_path = re.compile(r"experiments/reports/(?:[\w-][\w.-]*/)*[\w-][\w.-]*\.md")
    ids: set[str] = set()
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        assert tuple(next(rows, ())) == columns, path
        for line_number, cells in enumerate(rows, start=2):
            line = f"{path}:{line_number}"
            assert len(cells) == len(columns), f"{line}: expected seven columns"
            assert all(cell and cell == cell.strip() for cell in cells), (
                f"{line}: empty or padded field"
            )
            recorded, lever_id, area, verdict, _, _, report = cells
            assert date.fromisoformat(recorded).isoformat() == recorded, line
            assert lever_id not in ids, f"{line}: duplicate id {lever_id}"
            ids.add(lever_id)
            assert area in areas, f"{line}: unknown area {area}"
            assert verdict in verdicts, f"{line}: unknown verdict {verdict}"

            if re.fullmatch(r"PR #[1-9][0-9]*", report):
                continue
            assert report_path.fullmatch(report), (
                f"{line}: invalid report reference {report}"
            )
            assert (ROOT / report).is_file(), f"{line}: missing {report}"

    assert ids, f"{path}: no tested levers"


def _tracked_files(*patterns: str) -> list[Path]:
    cmd = ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--"]
    cmd.extend(patterns)
    output = subprocess.check_output(cmd, cwd=ROOT)
    return [Path(name) for name in output.decode().split("\0") if name]


def _slugify_heading(heading: str) -> str:
    slug = heading.strip().lower()
    slug = re.sub(r"[`*_~]", "", slug)
    slug = re.sub(r"[^\w\s-]", "", slug)
    return re.sub(r"\s+", "-", slug).strip("-")


def test_no_non_ascii_etude() -> None:
    """Etude is always ASCII (never accented)."""
    pattern = re.compile(r"[Éé]tude")
    violations: list[str] = []
    for rel in _tracked_files(
        ":(glob)**/*.py",
        ":(glob)**/*.rs",
        ":(glob)**/*.md",
        ":(glob)**/*.ts",
        ":(glob)**/*.svelte",
        ":(glob)**/*.toml",
    ):
        if rel.parts[:2] in {
            ("tests", "fixtures"),
            ("experiments", "reports"),
            ("experiments", "protocols"),
            ("managym", "tests"),
        }:
            continue
        if rel == Path("AGENTS.md") or rel == Path("tests/infra/test_context_docs.py"):
            continue
        path = ROOT / rel
        if path.is_symlink() or not path.is_file():
            continue
        for lineno, line in enumerate(path.read_text(errors="ignore").splitlines(), 1):
            if pattern.search(line):
                violations.append(f"{rel}:{lineno}: {line.strip()}")
    assert violations == []


def test_no_bare_pip_install_guidance() -> None:
    """All Python installation guidance uses uv, never bare pip install."""
    pattern = re.compile(r"(?<!uv )(?<!-m )\bpip install\b")
    violations: list[str] = []
    for rel in _tracked_files(
        "README.md",
        ":(glob)*/README.md",
        ":(glob)docs/**/*.md",
        ":(glob).lf/**/*.md",
        ":(glob)scripts/**/*",
        ":(glob)manabot/**/*.py",
        ":(glob)managym/**/*.py",
    ):
        if rel.parts[:2] in {
            ("experiments", "reports"),
            ("experiments", "protocols"),
            ("managym", "tests"),
        }:
            continue
        path = ROOT / rel
        if path.is_symlink() or not path.is_file():
            continue
        for lineno, line in enumerate(path.read_text(errors="ignore").splitlines(), 1):
            if pattern.search(line):
                violations.append(f"{rel}:{lineno}: {line.strip()}")
    assert violations == []


def test_loopflow_uses_graphs_not_legacy_flows() -> None:
    """Loopflow discovers workflows in .lf/graphs/, never legacy .lf/flows/."""
    assert (ROOT / ".lf/graphs").is_dir()
    assert not (ROOT / ".lf/flows").exists()


def test_python_test_filenames_are_distinct() -> None:
    """Pytest's import mode shares module basenames across test directories."""
    seen: dict[str, Path] = {}
    duplicates: list[str] = []
    for path in sorted((ROOT / "tests").rglob("*.py")):
        if not (path.name.startswith("test_") or path.name.endswith("_test.py")):
            continue
        rel = path.relative_to(ROOT)
        if path.name in seen:
            duplicates.append(f"{path.name}: {seen[path.name]} and {rel}")
        else:
            seen[path.name] = rel
    assert duplicates == []


def test_skills_and_qa_links_and_scripts_resolve() -> None:
    """Relative markdown links, anchors, and script paths in .lf/ stay valid."""
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    script_re = re.compile(r"`(scripts/[A-Za-z0-9_./-]+\.(?:py|sh|mjs))`")
    headings_cache: dict[Path, set[str]] = {}
    violations: list[str] = []

    def headings_for(target: Path) -> set[str]:
        if target not in headings_cache:
            headings_cache[target] = {
                _slugify_heading(h)
                for h in re.findall(r"^#{1,6} (.+)$", target.read_text(), re.MULTILINE)
            }
        return headings_cache[target]

    for directory in (".lf/skills", ".lf/qa"):
        limit = SKILL_LIMIT if directory == ".lf/skills" else QA_GUIDE_LIMIT
        for path in sorted((ROOT / directory).glob("*.md")):
            rel = path.relative_to(ROOT)
            size = path.stat().st_size
            if size > limit:
                violations.append(f"{rel}: {size:,} bytes exceeds limit {limit:,}")
            text = path.read_text()
            for match in link_re.finditer(text):
                raw = match.group(1).strip()
                if raw.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                target_str, _, anchor = raw.partition("#")
                target = (path.parent / target_str).resolve()
                if not target.exists():
                    violations.append(f"{rel}: broken link {raw}")
                    continue
                if anchor and target.is_file() and target.suffix == ".md":
                    if anchor.lower() not in headings_for(target):
                        violations.append(f"{rel}: broken anchor {raw}")
            for match in script_re.finditer(text):
                script = match.group(1)
                if not (ROOT / script).exists():
                    violations.append(f"{rel}: missing script `{script}`")
    assert violations == []


def test_training_templates_prefer_l40s_or_g4_over_l4() -> None:
    """Active training templates default to packed L40S/G4 rather than L4."""
    for rel in (
        Path("experiments/tla_frontier.py"),
        Path("experiments/README.md"),
        Path("docs/experiments.md"),
    ):
        text = (ROOT / rel).read_text()
        assert "--rent l4\n" not in text and "--rent l4 " not in text, (
            f"{rel} still recommends `--rent l4`; use L40S or RTX PRO 6000 (G4)"
        )


def test_knowledge_index_paths_and_triggers_are_valid() -> None:
    """Every entry in docs/knowledge_index.yaml points to a live file with a use_when trigger."""
    from scripts.repo_index import load_entries, search_entries

    entries = load_entries()
    assert len(entries) >= 10
    seen: set[str] = set()
    for entry in entries:
        eid = str(entry["id"])
        assert eid not in seen, f"duplicate knowledge_index id: {eid}"
        seen.add(eid)
        assert str(entry.get("use_when", "")).strip(), f"{eid}: missing use_when"
        assert str(entry.get("summary", "")).strip(), f"{eid}: missing summary"
        assert (ROOT / str(entry["path"])).exists(), f"{eid}: missing {entry['path']}"
    hits = search_entries("checkpoint safetensors torch-free", entries)
    assert hits and hits[0]["id"] == "checkpoint-metadata-torch-free"
    lens_hits = search_entries("brier value calibration critic", entries)
    assert lens_hits and lens_hits[0]["id"] == "value-lens"


def test_engine_authoring_tables_match_source() -> None:
    """The authoring reference lists exactly the tags and renames the types declare."""
    attribute = re.compile(r'#\[author\([^\]]*?\b(tag|rename) = "(\w+)"')
    item = re.compile(r"^\s*(?:pub(?:\([^)]*\))? )?(?:struct|enum) (\w+)")
    variant = re.compile(r"^    ([A-Z]\w*)\b")
    field = re.compile(r"^\s*(?:pub(?:\([^)]*\))? )?(\w+):")
    tags: set[tuple[str, str]] = set()
    renames: set[tuple[str, str]] = set()
    for source in sorted((ROOT / "managym/state/src").rglob("*.rs")):
        owner = member = ""
        pending: list[tuple[str, str]] = []
        for line in source.read_text().splitlines():
            if found := attribute.search(line):
                pending.append((found[1], found[2]))
            elif line.lstrip().startswith(("#", "//")):
                continue
            elif found := item.match(line):
                owner, member = found[1], ""
                tags.update((name, owner) for kind, name in pending if kind == "tag")
                pending = []
            elif found := variant.match(line):
                member = f"::{found[1]}"
            if (found := field.match(line)) and pending:
                renames.update(
                    (name, f"{owner}{member}.{found[1]}")
                    for kind, name in pending
                    if kind == "rename"
                )
                pending = []

    doc = (ROOT / "docs/engine.md").read_text()
    section = doc.split("\n## Cards as programs\n", 1)[1].split("\n## ", 1)[0]
    documented_tags = set(re.findall(r'^\| `"(\w+)"` \| `(\w+)` \|', section, re.M))
    documented_renames = set(
        re.findall(r"^\| `(\w+)` \| `([\w:]+\.\w+)` \|", section, re.M)
    )
    assert tags and renames
    assert documented_tags == tags
    assert documented_renames == renames
