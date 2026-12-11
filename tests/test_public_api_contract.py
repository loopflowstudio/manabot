"""The installed library, contributor contract and documented exports agree."""

import ast
from importlib import import_module
import inspect
from pathlib import Path
import re
import subprocess
import sys
import warnings

import pytest

from manabot.infra.config import MatchConfig
from scripts.public_api import (
    PUBLIC_MODULES,
    ROOT,
    Contract,
    Symbol,
    check_export_declarations,
    declared_export_modules,
    deprecated_stub_lines,
    main,
    native_exports,
    python_class,
    resolve,
    stub_class,
    update,
)


def test_public_api_matches_snapshot() -> None:
    subprocess.run(
        [sys.executable, "scripts/public_api.py", "check"], cwd=ROOT, check=True
    )


def test_definitions_digest_accepts_an_iterable_of_references() -> None:
    from managym import definitions_digest

    names = ("Mountain", "Gray Ogre", "token.treasure")
    digest = definitions_digest(name for name in names)
    assert re.fullmatch(r"[0-9a-f]{64}", digest)
    assert definitions_digest((*reversed(names), "Mountain")) == digest
    with pytest.raises(ValueError, match="unknown card definition: No such card"):
        definitions_digest(["Mountain", "No such card"])


def test_native_format_requires_published_methods_at_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limited = import_module("managym.format").Limited
    monkeypatch.delattr(limited, "available")
    with pytest.raises(
        ValueError, match=r"managym\.format\.Limited\.available .*missing"
    ):
        native_exports("managym.format")


def test_match_config_publishes_fields_and_methods_without_validator_hooks() -> None:
    members = python_class(MatchConfig).members
    assert members["decklists"].kind == "field"
    assert members["authored"].kind == "classmethod"
    decorators = MatchConfig.__pydantic_decorators__
    assert decorators.field_validators and decorators.model_validators
    assert members.keys().isdisjoint(decorators.field_validators)
    assert members.keys().isdisjoint(decorators.model_validators)


def test_published_symbols_come_from_their_defining_module() -> None:
    owners: dict[str, str] = {}
    for mod in PUBLIC_MODULES:
        module = import_module(mod)
        for name in module.__all__:
            value, warned = resolve(module, name)
            if warned or getattr(value, "__deprecated__", False):
                continue
            assert name not in owners, f"{name} published by {owners[name]} and {mod}"
            owners[name] = mod
            if isinstance(value, type) or inspect.isfunction(value):
                assert value.__module__ == mod, (
                    f"{mod}.{name} is defined in {value.__module__}"
                )


def test_published_symbols_avoid_scene_transition_prefix() -> None:
    """Published APIs name steady-state concepts, not the retiring Scene prefix."""
    offenders: list[str] = []
    for mod in PUBLIC_MODULES:
        module = import_module(mod)
        for name in module.__all__:
            value, warned = resolve(module, name)
            if warned or getattr(value, "__deprecated__", False):
                continue
            if name.lower().startswith("scene"):
                offenders.append(f"{mod}.{name}")
    for name, symbol in native_exports().items():
        if not symbol.deprecated and name.lower().startswith("scene"):
            offenders.append(f"managym.{name}")
    assert offenders == [], (
        "Published APIs must not add Scene-prefixed names; name for the steady state: "
        + ", ".join(offenders)
    )


def test_stub_comments_mark_only_the_deprecated_declaration() -> None:
    """Marker comments flag only the declaration they annotate."""
    sample = (
        "# Deprecated: removed in next minor.\n"
        "class OldType:\n"
        "    pass\n"
        "class KeepType:\n"
        "    keep: int\n"
        "    old: int  # Deprecated: use keep.\n"
        "    def active(self) -> None: ...\n"
    )
    marked = deprecated_stub_lines(sample)
    tree = ast.parse(sample)
    exports: dict[str, Symbol] = {}
    for node in tree.body:
        assert isinstance(node, ast.ClassDef)
        exports[node.name] = stub_class(node, exports, marked)
    assert exports["OldType"].deprecated
    assert not exports["KeepType"].deprecated
    assert exports["KeepType"].members["old"].deprecated
    assert not exports["KeepType"].members["keep"].deprecated
    assert not exports["KeepType"].members["active"].deprecated

    live = native_exports()
    assert {name for name, symbol in live.items() if symbol.deprecated} == {
        "ObservationArrayLayout",
        "ObservationBatch",
        "ObservationColumnLayout",
        "ObservationLayout",
        "ObservationLimits",
        "ObservationRead",
        "ObservationValueLayout",
        "decision_memory_names",
        "encode_observation_batch",
        "observation_layout",
        "record_vocabulary",
        "unrepresentable_state",
    }
    assert {
        f"{name}.{member}"
        for name, symbol in live.items()
        if not symbol.deprecated
        for member, value in (symbol.members or {}).items()
        if value.deprecated
    } == {
        "RolloutPool.encode_active_batch",
        "RolloutPool.set_observation_layout",
        "RolloutPool.step_active_batch",
        "VectorEnv.decision_memory_counts",
        "VectorEnv.decision_memory_cursors",
        "VectorEnv.observation_rows",
        "VectorEnv.observations_for_players",
        "VectorEnv.set_observation_layout",
        "VectorEnv.step_observation_batch",
    }
    assert not live["PlayerConfig"].members["deck"].deprecated
    assert not live["Observation"].members["validate"].deprecated


def test_readme_lists_the_published_exports() -> None:
    section = (
        (ROOT / "manabot/README.md")
        .read_text()
        .split("## Library API\n")[1]
        .split("\n## ")[0]
    )
    documented = {
        module: set(re.findall(r"`([A-Za-z_]\w*)`", exports))
        for module, exports in re.findall(
            r"^\| `(manabot\.[\w.]+)` \| (.*?) \|$", section, re.M
        )
    }
    assert documented == {
        mod: set(import_module(mod).__all__) for mod in PUBLIC_MODULES
    }


def test_only_published_modules_declare_exports() -> None:
    paths = {Path(*mod.split(".")).with_suffix(".py") for mod in PUBLIC_MODULES}
    assert declared_export_modules(ROOT) == paths


def test_check_export_declarations_rejects_internal_all(tmp_path: Path) -> None:
    for mod in PUBLIC_MODULES:
        path = tmp_path.joinpath(*mod.split(".")).with_suffix(".py")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("__all__ = []\n")
    check_export_declarations(tmp_path)

    internal = tmp_path / "manabot/recipes/internal_only.py"
    internal.parent.mkdir(parents=True, exist_ok=True)
    internal.write_text("__all__ = ['foo']\n")
    with pytest.raises(
        ValueError,
        match=r"Internal modules off PUBLIC_MODULES must not declare __all__: "
        r"manabot/recipes/internal_only\.py",
    ):
        check_export_declarations(tmp_path)


@pytest.mark.parametrize(
    ("before", "after", "detail"),
    [
        ("(old)", "(new)", "parameter old removed"),
        (
            "(first, last=...)",
            "(first, middle=..., last=...)",
            "positional parameter order changed",
        ),
        ("(name=...)", "(name)", "parameter name became required"),
        ("(name)", "(*, name)", "parameter name kind changed"),
        ("(name)", "(name, *, count)", "required parameter count added"),
    ],
)
def test_patch_refuses_incompatible_calls(before: str, after: str, detail: str) -> None:
    baseline = Contract(
        line="0.2",
        breaks=[],
        modules={"lib": {"f": Symbol(kind="function", signature=before)}},
    )
    with pytest.raises(ValueError, match=detail):
        update(
            "record",
            baseline,
            {"lib": {"f": Symbol(kind="function", signature=after)}},
            "0.2.6",
            None,
        )


def test_rollover_only_drops_previously_deprecated_api() -> None:
    old = Symbol(kind="method", deprecated=True)
    keep = Symbol(kind="method", signature="(self, x)")
    current = Symbol(kind="method", signature="(self, x=..., *, y=...)")
    baseline = Contract(
        line="0.2",
        breaks=[],
        modules={
            "lib": {"C": Symbol(kind="class", members={"old": old, "keep": keep})}
        },
    )
    modules = {"lib": {"C": Symbol(kind="class", members={"keep": current})}}
    with pytest.raises(ValueError, match="DEPRECATED_REMOVED lib.C.old"):
        update("record", baseline, modules, "0.2.6", None)
    override = update("record", baseline, modules, "0.2.6", "forced removal")
    assert override.breaks[0].reason == "forced removal"
    assert override.breaks[0].changes == ["DEPRECATED_REMOVED lib.C.old: removed"]
    assert update("record", override, modules, "0.3.0", None).breaks == []
    assert update("record", baseline, modules, "0.3.0", None).line == "0.3"
    with pytest.raises(ValueError, match="release line 0.2 -> 0.3"):
        update("check", baseline, baseline.modules, "0.3.0", None)
    with pytest.raises(ValueError, match="BREAKING lib.C.keep"):
        update("record", baseline, {"lib": {"C": Symbol(kind="class")}}, "0.3.0", None)


def test_enum_numbers_and_config_fields_are_published() -> None:
    baseline = Contract(
        line="0.2",
        breaks=[],
        modules={
            "lib": {
                "Zone": Symbol(
                    kind="enum", members={"HAND": Symbol(kind="enum_member", value=1)}
                ),
                "Config": Symbol(
                    kind="class",
                    members={"limit": Symbol(kind="field", required=False)},
                ),
            }
        },
    )
    changed = {
        "lib": {
            "Zone": Symbol(
                kind="enum", members={"HAND": Symbol(kind="enum_member", value=2)}
            ),
            "Config": Symbol(kind="class"),
        }
    }
    with pytest.raises(ValueError) as exc:
        update("record", baseline, changed, "0.2.6", None)
    assert "BREAKING lib.Config.limit: removed" in str(exc.value)
    assert "BREAKING lib.Zone.HAND: enum value 1 changed to 2" in str(exc.value)


@pytest.mark.parametrize("contents", [None, b"{"])
def test_record_requires_a_readable_baseline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    contents: bytes | None,
) -> None:
    path = tmp_path / "public_api.json"
    if contents is not None:
        path.write_bytes(contents)
    monkeypatch.setattr("scripts.public_api.SNAPSHOT", path)
    monkeypatch.setattr(sys, "argv", ["public_api.py", "record"])
    assert main() == 1
    assert "Restore tests/public_api.json" in capsys.readouterr().err
    assert (path.read_bytes() if path.exists() else None) == contents


def test_native_module_all_exposes_no_private_symbols() -> None:
    """Private PyO3 functions use setattr so _managym.__all__ stays public-only."""
    import managym

    leaked = [
        name
        for name in getattr(managym._managym, "__all__", ())
        if name.startswith("_") and not (name.startswith("__") and name.endswith("__"))
    ]
    assert leaked == [], (
        f"Private symbols leaked into managym._managym.__all__: {leaked}"
    )

    pattern = re.compile(r"\.add_function\s*\(\s*wrap_pyfunction!\s*\(\s*_")
    violations = [
        f"{path.relative_to(ROOT)}:{lineno}: {line.strip()}"
        for path in sorted((ROOT / "managym/src/python").rglob("*.rs"))
        for lineno, line in enumerate(path.read_text().splitlines(), start=1)
        if pattern.search(line)
    ]
    assert violations == [], (
        "Register private PyO3 functions with m.setattr instead of m.add_function:\n"
        + "\n".join(violations)
    )


def test_importing_published_modules_raises_no_deprecation() -> None:
    """A caller who uses no v11 symbol sees no v11 warning."""
    modules = (*PUBLIC_MODULES, "manabot.recipes.tla_trophy", "managym.replay")
    standing = (
        "from manabot.recipes import tla_trophy; "
        "from manabot.training.decks import UniformDecks; import managym; "
        "source = UniformDecks(decks=(managym.Deck({'Plains': 40}),), "
        "sampling='uniform-independent-v1'); "
        "tla_trophy.settings(tla_trophy.smoke_config(), deck_source=source)"
    )
    subprocess.run(
        [
            sys.executable,
            "-W",
            "error::DeprecationWarning",
            "-c",
            f"import importlib; [importlib.import_module(m) for m in {modules!r}]; "
            + standing,
        ],
        cwd=ROOT,
        check=True,
    )


# compatibility: remove in 0.4.0 (retire-v11-flat)
def test_v11_entry_points_warn_while_internal_subclasses_do_not() -> None:
    from manabot.backends.torch.policy import ActorCritic, ObjectEncoder
    from manabot.env import memory_store, observation
    from manabot.infra import config

    with pytest.warns(DeprecationWarning, match="v11 flat policy input"):
        config.ObservationConfig()
    with pytest.warns(DeprecationWarning, match="v11 flat policy input"):
        observation.column("actions", "valid")
    for module, name in (
        (config, "POLICY_INPUT_VERSION"),
        (config, "PolicyInputVersion"),
        (memory_store, "MemoryCapacities"),
    ):
        with pytest.warns(DeprecationWarning, match=name):
            getattr(module, name)
    assert issubclass(ObjectEncoder, ActorCritic)
    assert python_class(memory_store.Prefix).deprecated
    assert python_class(ActorCritic).deprecated


def test_default_action_capacity_is_the_native_one() -> None:
    from manabot.env.decision_settings import DecisionSettings
    from managym import ObservationLimits

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        assert DecisionSettings().max_actions == ObservationLimits().actions
