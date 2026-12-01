"""Reproduce the roadmap's December 2026 rules vocabulary measurements.

Run with `uv run --no-project --with tree-sitter==0.27.0 --with tree-sitter-rust==0.24.2 python enums.py`.
The inputs are the three Git revisions named below, including the Keyword macro.
"""

from collections.abc import Iterator
from pathlib import Path
import re
import subprocess

from tree_sitter import Language, Node, Parser
import tree_sitter_rust

REPO = Path(__file__).resolve().parents[6]
REVISIONS = ("c59aeee0e", "4b90ecd15", "bde0e6578")
Variant = tuple[str, str]


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=REPO)


def walk(node: Node) -> Iterator[Node]:
    yield node
    for child in node.named_children:
        if child.type not in {"function_item", "mod_item"}:
            yield from walk(child)


def field(node: Node, name: str) -> Node:
    result = node.child_by_field_name(name)
    assert result is not None, (node.type, name)
    return result


def node_name(node: Node) -> str:
    raw: bytes | None = field(node, "name").text
    assert raw is not None
    return raw.decode()


def read_variants(revision: str, parser: Parser) -> set[Variant]:
    results: set[Variant] = set()
    paths = git("ls-tree", "-r", "--name-only", revision, "managym/state/src")
    for path in paths.decode().splitlines():
        if not path.endswith(".rs") or "test" in Path(path).name:
            continue
        source = git("show", f"{revision}:{path}")
        for node in walk(parser.parse(source).root_node):
            if node.type == "enum_item":
                name = node_name(node)
                for child in field(node, "body").named_children:
                    if child.type == "enum_variant":
                        results.add((name, node_name(child)))

    card = git("show", f"{revision}:managym/state/src/card.rs").decode()
    invocation = re.search(r"^keywords! \{\n(.*?)^\}", card, re.M | re.S)
    assert invocation is not None, revision
    for name in re.findall(r'^\s*(\w+) => "[\w_]+",', invocation[1], re.M):
        results.add(("Keyword", name))
    return results


def uuid_literals(revision: str) -> int:
    matches = git(
        "grep",
        "-E",
        r'scryfall_id: "[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}"',
        revision,
        "--",
        "managym/cards/src",
    )
    return len(matches.splitlines())


def main() -> None:
    parser = Parser(Language(tree_sitter_rust.language()))
    start, mid, end = (read_variants(revision, parser) for revision in REVISIONS)
    literals = tuple(uuid_literals(revision) for revision in REVISIONS)
    keyword_counts = tuple(
        sum(name == "Keyword" for name, _ in variants) for variants in (start, mid, end)
    )
    added = (len(mid - start), len(end - mid))
    removed = (len(start - mid), len(mid - end))
    assert literals == (338, 480, 1097), literals
    assert keyword_counts == (14, 14, 15), keyword_counts
    assert added == (143, 258), added
    assert removed == (31, 17), removed
    print("UUID-literal rows", literals, "macro variants", keyword_counts)
    print("Enum variant additions", added, "removals", removed)


if __name__ == "__main__":
    main()
