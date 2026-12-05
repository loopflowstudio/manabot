"""Check Academy's browser and protocol surfaces without starting a server."""

import ast
from collections.abc import Iterator, Sequence
from itertools import product
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / "managym/academy"
UI = ROOT / "academy/ui/src"
PROTOCOL = ROOT / "protocol"
ROUTE_METHODS = {
    "get",
    "post",
    "put",
    "delete",
    "patch",
    "websocket",
    "head",
    "options",
}
UI_COMMENT = re.compile(
    r"/\*.*?\*/|<!--.*?-->|^[ \t]*//[^\n]*", re.DOTALL | re.MULTILINE
)
UI_PATH = re.compile(
    r"""(?P<quote>['"`])(?:\$\{[^{}]+\}://\$\{[^{}]+\})?"""
    r"""(?P<path>/(?:api|ws)/[^'"`\n]+)(?P=quote)"""
)
INTERPOLATION = re.compile(r"\$\{([^{}]+)\}")
ROUTE_PARAMETER = re.compile(r"\{\w+\}")
LITERAL_UNION = re.compile(r"\b(\w+):\s*('[^']+'(?:\s*\|\s*'[^']+')+)")


def browser_sources() -> Iterator[tuple[Path, str]]:
    for path in sorted(UI.rglob("*")):
        if path.suffix in {".ts", ".svelte"} and ".test." not in path.name:
            yield path, UI_COMMENT.sub("", path.read_text(encoding="utf-8"))


def ui_patterns(path: str, source: str) -> Iterator[tuple[str, ...]]:
    # Query values never affect routing. Expand named literal unions such as
    # the two preview kinds, so deleting either endpoint leaves an orphan.
    unions = {
        name: re.findall(r"'([^']+)'", choices)
        for name, choices in LITERAL_UNION.findall(source)
    }
    pieces = INTERPOLATION.split(path.partition("?")[0])
    yield from (
        tuple("".join(parts).split("/"))
        for parts in product(
            *(
                unions.get(piece, ["*"]) if i % 2 else [piece]
                for i, piece in enumerate(pieces)
            )
        )
    )


def matches_route(route: tuple[str, ...], caller: tuple[str, ...]) -> bool:
    if len(route) != len(caller):
        return False
    for left, right in zip(route, caller, strict=True):
        if left == right:
            continue
        if "*" in left and "*" in right:
            # Parameters occupy one segment, possibly with a literal suffix
            # such as the card art extension.
            left_prefix, _, left_suffix = left.partition("*")
            right_prefix, _, right_suffix = right.partition("*")
            if (
                left_prefix.startswith(right_prefix)
                or right_prefix.startswith(left_prefix)
            ) and (
                left_suffix.endswith(right_suffix) or right_suffix.endswith(left_suffix)
            ):
                continue
            return False
        pattern, literal = (right, left) if "*" in right else (left, right)
        if re.fullmatch(re.escape(pattern).replace(r"\*", r"[^/]+"), literal) is None:
            return False
    return True


def test_http_routes_match_ui_callers() -> None:
    tree = ast.parse((SERVER / "server.py").read_text(encoding="utf-8"))
    routes = {
        (node.func.attr, ast.literal_eval(node.args[0]))
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "app"
        and node.func.attr in ROUTE_METHODS
    }
    callers = {
        (path.relative_to(ROOT), pattern)
        for path, source in browser_sources()
        for match in UI_PATH.finditer(source)
        for pattern in ui_patterns(match["path"], source)
    }
    route_patterns = {
        (method, path): tuple(ROUTE_PARAMETER.sub("*", path).split("/"))
        for method, path in routes
    }
    matched_routes, matched_callers = set(), set()
    for route, pattern in route_patterns.items():
        for caller in callers:
            if matches_route(pattern, caller[1]):
                matched_routes.add(route)
                matched_callers.add(caller)
    assert routes and callers
    assert not (routes - matched_routes or callers - matched_callers), (
        f"Server routes without UI paths: {sorted(routes - matched_routes)}\n"
        f"UI paths without server routes: "
        f"{[(str(file), '/'.join(path)) for file, path in sorted(callers - matched_callers)]}"
    )


def union_members(expression: ast.expr, aliases: dict[str, ast.expr]) -> Iterator[str]:
    if isinstance(expression, ast.BinOp) and isinstance(expression.op, ast.BitOr):
        yield from union_members(expression.left, aliases)
        yield from union_members(expression.right, aliases)
    else:
        assert isinstance(expression, ast.Name), ast.unparse(expression)
        if expression.id in aliases:
            yield from union_members(aliases[expression.id], aliases)
        else:
            yield expression.id


def test_ws_play_request_types_have_ui_senders() -> None:
    tree = ast.parse((SERVER / "play_protocol.py").read_text(encoding="utf-8"))
    aliases = {
        node.target.id: node.value
        for node in tree.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.value is not None
    }
    play_request = aliases["PlayRequest"]
    assert isinstance(play_request, ast.Subscript)
    assert isinstance(play_request.slice, ast.Tuple)
    models = set(union_members(play_request.slice.elts[0], aliases))
    request_types = set()
    for model in tree.body:
        if isinstance(model, ast.ClassDef) and model.name in models:
            discriminator = next(
                field.annotation
                for field in model.body
                if isinstance(field, ast.AnnAssign)
                and isinstance(field.target, ast.Name)
                and field.target.id == "type"
            )
            assert isinstance(discriminator, ast.Subscript)
            request_types.add(ast.literal_eval(discriminator.slice))

    senders = {
        kind
        for _, source in browser_sources()
        for kind in re.findall(
            r"""(?:\.(?:start|send|submitCommand)\(\s*(?:JSON\.stringify\(\s*)?)"""
            r"""\{\s*type:\s*['"](\w+)['"]""",
            source,
        )
    }
    assert len(request_types) == len(models) > 0
    assert request_types == senders, (
        f"Server requests without UI senders: {sorted(request_types - senders)}\n"
        f"UI senders without server requests: {sorted(senders - request_types)}"
    )


def source_files(directory: Path) -> Iterator[Path]:
    for base, dirs, files in os.walk(directory):
        dirs[:] = [
            name
            for name in dirs
            if not name.startswith(".")
            and name not in {"target", "node_modules", "__pycache__", "tests"}
        ]
        for name in files:
            path = Path(base) / name
            if (
                path.suffix in {".py", ".rs", ".ts", ".svelte"}
                and not name.startswith("test_")
                and ".test." not in name
            ):
                yield path


def references(filename: str, paths: Sequence[Path] | Iterator[Path]) -> bool:
    reference = re.compile(
        r"""['"](?:[^'"\n]*/)?""" + re.escape(filename) + r"""['"]"""
    )
    return any(reference.search(path.read_text(encoding="utf-8")) for path in paths)


def test_protocol_schemas_and_fixtures_are_consumed() -> None:
    schemas = sorted(PROTOCOL.glob("*.schema.json"))
    fixtures = sorted((PROTOCOL / "fixtures").glob("*.json"))
    assert schemas and fixtures
    consumers = {
        "Rust": sorted((ROOT / "managym/tests").glob("*protocol*.rs")),
        "Python": sorted((ROOT / "tests/academy").glob("test_*protocol*.py")),
        "TypeScript": sorted(UI.rglob("*protocol*.test.ts")),
    }
    missing = [
        f"{fixture.name}: {language} conformance test"
        for fixture in fixtures
        for language, paths in consumers.items()
        if not references(fixture.name, paths)
    ]
    for schema in schemas:
        if not references(
            schema.name,
            (
                path
                for directory in (
                    ROOT / "scripts/release",
                    ROOT / "manabot",
                    ROOT / "managym",
                    UI,
                )
                for path in source_files(directory)
            ),
        ):
            missing.append(f"{schema.name}: production consumer")
    assert not missing, "Unconsumed protocol files:\n" + "\n".join(missing)
