"""Training and Academy depend on the engine without importing each other."""

import ast
from collections.abc import Sequence
import importlib.abc
import importlib.machinery
import importlib.util
from pathlib import Path
import subprocess
import sys
import textwrap
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_shared_manabot_imports_use_public_names() -> None:
    """A helper used by another production module is a public contract."""
    violations: list[str] = []
    for directory in ("manabot", "scripts", "experiments"):
        for path in sorted((REPO_ROOT / directory).rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(), str(path))):
                if not isinstance(node, ast.ImportFrom):
                    continue
                module = node.module or ""
                if not module.startswith("manabot.") and not (
                    node.level and path.is_relative_to(REPO_ROOT / "manabot")
                ):
                    continue
                for alias in node.names:
                    if alias.name.startswith("_"):
                        violations.append(
                            f"{path.relative_to(REPO_ROOT)}:{node.lineno}: "
                            f"{'.' * node.level}{module}.{alias.name}"
                        )
    assert violations == []


def _imported_modules(tree: ast.Module) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.append((node.lineno, node.module))
            if node.module == "manabot" and any(
                alias.name == "backends" for alias in node.names
            ):
                found.append((node.lineno, "manabot.backends"))
    return found


def test_manabot_never_imports_academy() -> None:
    violations = [
        f"{path.relative_to(REPO_ROOT)}:{line}: {module}"
        for path in sorted((REPO_ROOT / "manabot").rglob("*.py"))
        for line, module in _imported_modules(ast.parse(path.read_text(), str(path)))
        if module == "academy" or module.startswith(("academy.", "managym.academy"))
    ]
    assert violations == []


class _RefuseAcademy(importlib.abc.MetaPathFinder):
    """Fail any attempt to import managym.academy, as if it were not installed."""

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname == "academy" or fullname.startswith(
            ("academy.", "managym.academy")
        ):
            raise ImportError(f"manabot must not import {fullname}")
        return None


_INDEPENDENCE_PROBE = textwrap.dedent(
    """
    import sys

    from tests.test_package_boundaries import _RefuseAcademy

    sys.meta_path.insert(0, _RefuseAcademy())
    import manabot.sim.players
    import manabot.sim.replay

    assert not any(name.split(".")[0] == "academy" for name in sys.modules)
    """
)


def test_manabot_entry_points_import_without_academy() -> None:
    # A fresh interpreter, so modules other tests already imported cannot mask
    # an academy import.
    subprocess.run(
        [sys.executable, "-c", _INDEPENDENCE_PROBE],
        cwd=REPO_ROOT,
        check=True,
    )


def test_manabot_compatibility_import_is_the_separate_engine() -> None:
    from manabot import managym as compatibility
    from manabot.managym.decision import Command as CompatibilityCommand
    import managym
    from managym.decision import Command

    assert compatibility is managym
    assert CompatibilityCommand is Command
    assert Path(managym._managym.__file__).parent == REPO_ROOT / "managym"


def test_engine_compatibility_import_diagnoses_incomplete_upgrade(
    tmp_path: Path,
) -> None:
    # pip can remove the old wheel's shared __init__.py after installing the
    # new engine. Reproduce that namespace package without installed packages.
    for relative in ("manabot/__init__.py", "manabot/managym/__init__.py"):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text((REPO_ROOT / relative).read_text())
    (tmp_path / "managym").mkdir()
    probe = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, {str(tmp_path)!r})
        import manabot
        assert 'managym' not in sys.modules
        try:
            from manabot import managym
        except ImportError as error:
            assert 'managym is missing its package files' in str(error), error
            assert 'uv pip install --reinstall-package managym' in str(error), error
        else:
            raise AssertionError('Incomplete engine installation was accepted')
        """
    )
    subprocess.run(
        [sys.executable, "-I", "-S", "-c", probe],
        cwd=tmp_path,
        check=True,
        timeout=30,
    )


class _RefuseTraining(importlib.abc.MetaPathFinder):
    """Simulation must remain usable without learning or run orchestration."""

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if any(
            fullname == root or fullname.startswith(root + ".")
            for root in (
                "manabot.training",
                "manabot.experiment",
                "manabot.reports",
                "manabot.eval",
            )
        ):
            raise ImportError(f"simulation must not import {fullname}")
        return None


def test_simulation_never_imports_training() -> None:
    violations: list[str] = []
    for path in sorted((REPO_ROOT / "manabot/sim").rglob("*.py")):
        package = ".".join(path.relative_to(REPO_ROOT).parent.parts)
        for node in ast.walk(ast.parse(path.read_text(), str(path))):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if node.level:
                    module = importlib.util.resolve_name(
                        "." * node.level + module, package
                    )
                modules = [module, *(module + "." + alias.name for alias in node.names)]
            for module in modules:
                if any(
                    module == root or module.startswith(root + ".")
                    for root in (
                        "manabot.training",
                        "manabot.experiment",
                        "manabot.reports",
                        "manabot.eval",
                    )
                ):
                    violations.append(
                        f"{path.relative_to(REPO_ROOT)}:{node.lineno}: {module}"
                    )
    assert violations == []


def test_simulation_imports_and_plays_without_training() -> None:
    # Exercise both eager imports and the deferred checkpoint-player factory in
    # a clean interpreter. Already-imported modules cannot hide a reverse edge.
    probe = textwrap.dedent(
        """
        import importlib
        from pathlib import Path
        import pkgutil
        import sys
        import tempfile
        from tests.test_package_boundaries import _RefuseTraining
        sys.meta_path.insert(0, _RefuseTraining())
        import manabot.sim
        for module in pkgutil.walk_packages(manabot.sim.__path__, 'manabot.sim.'):
            importlib.import_module(module.name)
        from manabot.env.env import Env
        from manabot.env.match import Match, Reward
        from manabot.env.observation import ObservationSpace
        from manabot.infra.config import ModelConfig, RewardConfig
        from manabot.backends.torch.policy import ActorCritic
        from manabot.backends import resolve
        from manabot.backends.torch.checkpoint import save_checkpoint
        from manabot.sim.search.flat_mc import make_player
        match, space = Match(), ObservationSpace()
        model = ActorCritic(space, ModelConfig())
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'policy.pt'
            save_checkpoint(model, space, checkpoint, player_configs=match.to_rust())
            player, _ = make_player({'kind': 'checkpoint', 'path': str(checkpoint)}, 17, backend=resolve("torch"))
            env = Env(match, space, Reward(RewardConfig()), seed=17)
            observation, _ = env.reset(seed=17)
            action = player.act(env, observation)
            assert 0 <= action < len(observation.action_space.actions)
        assert not any(name.startswith('manabot.training') for name in sys.modules)
        """
    )
    subprocess.run([sys.executable, "-c", probe], cwd=REPO_ROOT, check=True)


# Replay and Academy-facing modules. They must not load Torch: a replay or
# import child would otherwise hold ~200 MB for nothing.
_TORCH_FREE_MODULES = (
    "manabot.sim.child",
    "manabot.sim.frames",
    "manabot.sim.replay",
    "manabot.sim.table_bots",
    "managym.academy.launch",
    "manabot.sim.threads",
    "manabot.recipes.tla_trophy_pools",
    "manabot.recipes.tla_trophy_cohort",
    "manabot.recipes.limited_pools",
    *(
        f"manabot.tactics.{path.stem}"
        for path in sorted((REPO_ROOT / "manabot/tactics").glob("*.py"))
        if path.stem != "__init__"
    ),
    "manabot.eval.tla_trophy_deals",
    "manabot.eval.forge.run",
    "manabot.verify.games",
)


def test_evaluation_child_modules_import_without_array_framework() -> None:
    probe = textwrap.dedent(
        f"""
        import importlib
        import sys
        for name in {_TORCH_FREE_MODULES!r}:
            importlib.import_module(name)
        heavy = sorted(m for m in ("torch", "mlx", "etude.train") if m in sys.modules)
        assert not heavy, heavy
        import manabot.eval.agents
        import manabot.eval.credit_assignment_probe
        import manabot.eval.timing_drift
        import manabot.eval.value_lens
        import manabot.eval.vector
        import manabot.eval.workers
        heavy = sorted(
            m for m in ("torch", "mlx", "etude.train", "manabot.training")
            if m in sys.modules
        )
        assert not heavy, heavy
        """
    )
    subprocess.run([sys.executable, "-c", probe], cwd=REPO_ROOT, check=True)


def test_retired_arena_package_is_absent() -> None:
    assert importlib.util.find_spec("manabot.arena") is None
    assert not (REPO_ROOT / "manabot" / "arena").exists()


class _RefuseEngineClients(_RefuseAcademy):
    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname.split(".")[0] in {"manabot", "torch", "gymnasium", "etude"}:
            raise ImportError(fullname)
        return super().find_spec(fullname, path, target)


def test_engine_imports_without_training_or_academy() -> None:
    probe = textwrap.dedent(
        """
        import importlib
        import pkgutil
        import sys
        from tests.test_package_boundaries import _RefuseEngineClients
        sys.meta_path.insert(0, _RefuseEngineClients())
        import managym
        for module in pkgutil.iter_modules(managym.__path__, 'managym.'):
            if module.name != 'managym.academy':
                importlib.import_module(module.name)
        assert 'manabot' not in sys.modules
        """
    )
    subprocess.run([sys.executable, "-c", probe], cwd=REPO_ROOT, check=True)


_FRAMEWORKS = ("torch", "mlx", "jax", "jaxlib", "flax")
_BACKENDS = REPO_ROOT / "manabot/backends"


def _manabot_imports() -> list[tuple[Path, int, str]]:
    return [
        (path, line, module)
        for path in sorted((REPO_ROOT / "manabot").rglob("*.py"))
        for line, module in _imported_modules(ast.parse(path.read_text(), str(path)))
    ]


def test_policy_contract_imports_no_array_framework() -> None:
    policy = REPO_ROOT / "manabot/policy"
    violations = [
        f"{path.relative_to(REPO_ROOT)}:{line}: {module}"
        for path, line, module in _manabot_imports()
        if policy in path.parents
        and (
            module.split(".")[0] in _FRAMEWORKS
            or module == "manabot.backends"
            or module.startswith("manabot.backends.")
        )
    ]
    assert violations == []
    # Transitively too: the shared preparation and container load no framework.
    probe = textwrap.dedent(
        f"""
        import sys
        import manabot.policy.admission, manabot.policy.checkpoint, manabot.policy.prepare, manabot.policy.protocol
        loaded = sorted(m for m in sys.modules if m.split(".")[0] in {_FRAMEWORKS!r})
        assert not loaded, loaded
        """
    )
    subprocess.run([sys.executable, "-c", probe], check=True, cwd=REPO_ROOT)


def test_backends_never_import_each_other() -> None:
    violations = [
        f"{path.relative_to(REPO_ROOT)}:{line}: {module}"
        for path, line, module in _manabot_imports()
        if _BACKENDS in path.parents
        and path.parent != _BACKENDS
        and module.startswith("manabot.backends.")
        and module.split(".")[2] != path.relative_to(_BACKENDS).parts[0]
    ]
    assert violations == []


def test_checkpoint_evaluation_and_collection_own_backend_forwards() -> None:
    """Keep the backend dispatch behind checkpoint loading and live collection."""
    allowed = {
        "forward_inference": {
            "backends/torch/collection.py": "CollectionScope.",
            "backends/torch/placement.py": "load_forward.",
        },
        "host_forward": {
            "backends/inference.py": ("load_evaluator.", "load_scene_evaluator.")
        },
        "load_forward": {
            "backends/inference.py": ("load_evaluator.", "load_scene_evaluator.")
        },
    }
    package = REPO_ROOT / "manabot"
    violations: list[str] = []

    def visit(path: str, node: ast.AST, scope: str = "") -> None:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            scope += node.name + "."
        if isinstance(node, ast.Call):
            name = (
                node.func.attr
                if isinstance(node.func, ast.Attribute)
                else node.func.id
                if isinstance(node.func, ast.Name)
                else None
            )
            if name in allowed and not scope.startswith(allowed[name].get(path, ())):
                violations.append(f"{path}:{node.lineno}: {name}")
        for child in ast.iter_child_nodes(node):
            visit(path, child, scope)

    for path in package.rglob("*.py"):
        visit(path.relative_to(package).as_posix(), ast.parse(path.read_text()))
    assert violations == []


def test_only_the_mlx_backend_imports_mlx() -> None:
    # MLX is an optional Apple Silicon extra: the PyTorch path, training and
    # every other module import neither it nor its backend, eagerly or lazily.
    # Composition roots can import shared placement and the Torch backend.
    mlx = _BACKENDS / "mlx"
    violations = [
        f"{path.relative_to(REPO_ROOT)}:{line}: {module}"
        for path, line, module in _manabot_imports()
        if (module.split(".")[0] == "mlx" and mlx not in path.parents)
        or (
            module.startswith("manabot.backends.")
            and module.split(".")[2] not in {"torch", "inference"}
            and _BACKENDS not in path.parents
        )
    ]
    assert violations == []


_TRAINING = REPO_ROOT / "manabot/training"

# Modules outside Torch training and inference that need Torch directly.
_TORCH_NOT_YET_MOVED = frozenset(
    (
        "manabot/belief/population.py",
        "manabot/experiment/numerics.py",
        "manabot/infra/torch.py",
        "manabot/llm/transformers_runtime.py",
        "manabot/sim/qwen_provider.py",
        "manabot/reports/belief.py",
    )
)


def test_only_listed_modules_import_torch_outside_its_backend() -> None:
    torch_backend = _BACKENDS / "torch"
    importing = {
        str(path.relative_to(REPO_ROOT))
        for path, _, module in _manabot_imports()
        if module.split(".")[0] == "torch"
        and torch_backend not in path.parents
        and _TRAINING not in path.parents
    }
    assert sorted(importing - _TORCH_NOT_YET_MOVED) == []
    assert sorted(_TORCH_NOT_YET_MOVED - importing) == []


# The standard RL functions: a deck builder or any other role reuses them
# unchanged, so they never reach the game, its observations, the player model,
# collection or the engine.
_GENERIC = (
    "manabot/backends/torch/precision.py",
    "manabot/backends/torch/rl.py",
    "manabot/backends/torch/learner.py",
    "manabot/backends/torch/arrays.py",
)
_GENERIC_ALLOWED = (
    "manabot.backends.torch.precision",
    "manabot.backends.torch.rl",
    "manabot.backends.torch.arrays",
    "manabot.infra.profiler",
    "manabot.policy.returns",
    "manabot.training.updates.objective",
    "manabot.training.updates.decision_weights",
    "manabot.training.updates.health",
)


def test_generic_learning_pieces_import_only_themselves() -> None:
    violations = [
        f"{relative}: {module}"
        for relative in _GENERIC
        for _, module in _imported_modules(
            ast.parse((REPO_ROOT / relative).read_text(), relative)
        )
        if module.split(".")[0] in {"managym", "academy", "etude"}
        or (module.startswith("manabot") and module not in _GENERIC_ALLOWED)
    ]
    # Role-specific types appear only in annotations (under TYPE_CHECKING);
    # the runtime probe below holds both the learner and array transfer to that.
    assert violations == [
        "manabot/backends/torch/learner.py: manabot.training.learning",
        "manabot/backends/torch/arrays.py: manabot.policy.prepare",
    ]


class _RefuseRoles(importlib.abc.MetaPathFinder):
    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        root = fullname.split(".")[0]
        allowed = {
            "manabot",
            "manabot.backends",
            "manabot.backends.torch",
            "manabot.infra",
            "manabot.policy",
            "manabot.training",
            "manabot.training.updates",
            *_GENERIC_ALLOWED,
        }
        if root in {"managym", "academy", "etude"} or (
            root == "manabot"
            and fullname not in allowed
            and fullname.replace(".", "/") + ".py" not in _GENERIC
        ):
            raise ImportError(f"generic learning pieces must not import {fullname}")
        return None


def test_generic_learning_pieces_import_without_the_player() -> None:
    probe = textwrap.dedent(
        """
        import importlib
        import sys
        from tests.test_package_boundaries import _GENERIC, _RefuseRoles
        sys.meta_path.insert(0, _RefuseRoles())
        for path in _GENERIC:
            importlib.import_module(path.removesuffix(".py").replace("/", "."))
        """
    )
    subprocess.run([sys.executable, "-c", probe], cwd=REPO_ROOT, check=True)


def test_backend_resolver_selects_configured_backends_and_names_missing_extras(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from manabot.backends import resolve
    from manabot.backends.torch.checkpoint import BACKEND

    assert resolve("torch") is BACKEND
    assert resolve("torch", precision="float32") is BACKEND
    with pytest.raises(ValueError, match="only for the MLX backend"):
        resolve("torch", precision="bfloat16")
    with pytest.raises(ValueError, match="available backends: torch, mlx"):
        resolve("unknown")
    original = importlib.import_module

    def without_framework(name: str, package: str | None = None) -> ModuleType:
        if name == "mlx.core":
            raise ImportError("fixture: unavailable framework")
        return original(name, package)

    monkeypatch.setattr(importlib, "import_module", without_framework)
    with pytest.raises(ImportError, match="'mlx' extra"):
        resolve("mlx")


# CLI and child-process entry points choose the backend before passing its
# capabilities to library code. Mixed modules permit only named entry points.
_BACKEND_ROOTS = frozenset(
    (
        "manabot/sim/policy_provider.py",
        "manabot/cli.py",
        "manabot/eval/cards.py",
        "manabot/eval/agent_loader.py",
        "manabot/sim/sim.py",
    )
)
# Only these actual CLI/child entry-point scopes choose a backend in mixed modules.
_BACKEND_ENTRYPOINTS = {
    "manabot/belief/demo.py": {"main"},
    "manabot/recipes/baseline.py": {"evaluate", "train"},
    "manabot/recipes/elemental.py": {"train"},
    "manabot/recipes/local.py": {"train"},
    "manabot/recipes/tla_trophy.py": {"train_settings"},
    "manabot/recipes/belief_policy.py": {"train"},
    "manabot/recipes/belief_sampler.py": {"train"},
    "manabot/reports/belief.py": {"main"},
    "manabot/tactics/run.py": {"score_worker"},
    "manabot/verify/learning_regression.py": {"main"},
    "manabot/verify/llm_game.py": {"main"},
    "manabot/verify/record_coverage.py": {"main"},
    "manabot/verify/decision_memory.py": {"main"},
}


def _backend_violations(path: str, source: str) -> list[int]:
    violations: list[int] = []

    def visit(node: ast.AST, scope: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope = f"{scope}.{node.name}" if scope else node.name
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports = _imported_modules(ast.Module(body=[node], type_ignores=[]))
            for line, module in imports:
                if module == "manabot.backends" or module.startswith(
                    "manabot.backends."
                ):
                    if (
                        path not in _BACKEND_ROOTS
                        and not (
                            module.startswith("manabot.backends.torch")
                            and _TRAINING in (REPO_ROOT / path).parents
                        )
                        and scope not in _BACKEND_ENTRYPOINTS.get(path, set())
                    ):
                        violations.append(line)
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(ast.parse(source), "")
    return violations


def test_only_composition_roots_choose_a_backend() -> None:
    violations = [
        f"{path.relative_to(REPO_ROOT)}:{line}"
        for path in (REPO_ROOT / "manabot").rglob("*.py")
        if _BACKENDS not in path.parents
        for line in _backend_violations(
            str(path.relative_to(REPO_ROOT)), path.read_text()
        )
    ]
    assert violations == []


def test_mixed_cli_does_not_make_library_functions_backend_roots() -> None:
    path = "manabot/verify/llm_game.py"
    assert (
        _backend_violations(
            path, "def main():\n    from manabot.backends import resolve\n"
        )
        == []
    )
    assert _backend_violations(
        path, "def helper():\n    from manabot.backends import resolve\n"
    ) == [2]
    assert _backend_violations(
        path,
        "def main():\n    def helper():\n        from manabot.backends import resolve\n",
    ) == [3]


def test_importing_the_resolver_loads_no_framework() -> None:
    """Roots import `resolve` at module top; only calling it loads a framework."""
    probe = textwrap.dedent(
        f"""
        import sys
        from manabot.backends import resolve
        loaded = sorted(m for m in sys.modules if m.split(".")[0] in {_FRAMEWORKS!r})
        assert not loaded, loaded
        """
    )
    subprocess.run([sys.executable, "-c", probe], check=True, cwd=REPO_ROOT)


def test_engine_has_no_training_imports() -> None:
    violations: list[str] = []
    for path in (REPO_ROOT / "managym").rglob("*.py"):
        if "target" in path.parts or "tests" in path.parts:
            continue
        for line, module in _imported_modules(ast.parse(path.read_text())):
            root = module.split(".")[0]
            if root in {"manabot", "torch", "etude", "gymnasium"} or (
                root in {"fastapi", "starlette", "uvicorn"}
                and "academy" not in path.parts
                and path.name != "cli.py"
            ):
                violations.append(f"{path}:{line}: {module}")
    assert not violations


def test_academy_without_training_provider() -> None:
    probe = """
import importlib.abc
import sys
from unittest.mock import patch
class Refuse(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'manabot', 'torch', 'etude', 'gymnasium'}:
            raise ImportError(fullname)
sys.meta_path.insert(0, Refuse())
with patch('managym.academy.extensions.entry_points', return_value=[]):
    from managym.academy.extensions import bot_extension
    from managym.academy.server import _parse_game_config
    from managym.academy.villain import build_villain_policy
    import managym
    assert bot_extension() is None
    config = _parse_game_config({'hero_deck': 'interactive', 'villain_deck': 'interactive', 'villain_type': 'search', 'villain_sims': 1, 'seed': 4})
    engine = managym.Env(seed=4)
    observation, _ = engine.reset(config.to_rust())
    policy = build_villain_policy(config)
    observation, *_ = engine.step(policy(engine, observation))
    assert observation.action_space.actions or observation.game_over
"""
    subprocess.run([sys.executable, "-c", probe], cwd=REPO_ROOT, check=True)


_ROLLOUT_IMPORTS = tuple(
    ".".join(path.relative_to(REPO_ROOT).with_suffix("").parts)
    for path in sorted((REPO_ROOT / "manabot/training/rollout").rglob("*.py"))
)
_UPDATE_IMPORTS = ("manabot.sim.search.sampling",)

_TORCH_FREE_IMPORTS = (
    *_ROLLOUT_IMPORTS,
    *_UPDATE_IMPORTS,
    "manabot.belief.deck_belief",
    "manabot.belief.deck_gameplay",
    "manabot.belief.deck_hypothesis",
    "manabot.belief.deck_mixture",
    "manabot.belief.deck_data",
    "manabot.belief.deck_eval",
    "manabot.belief.deck_stats",
    "manabot.belief.demo",
    "manabot.belief.hand_checkpoint",
    "manabot.belief.hand_prediction",
    "manabot.belief.hand_training",
    "manabot.belief.hand_trajectories",
    "manabot.belief.protocol",
    "manabot.sim.search.deck_worlds",
    "manabot.verify.record_coverage",
)


@pytest.mark.parametrize(
    "modules",
    [pytest.param((module,), id=module) for module in _TORCH_FREE_IMPORTS]
    + [pytest.param(_TORCH_FREE_IMPORTS, id="combined")],
)
def test_imports_without_torch(modules: tuple[str, ...]) -> None:
    probe = """
import importlib
import importlib.abc
import sys

class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'torch':
            raise AssertionError('Torch import: ' + fullname)

sys.meta_path.insert(0, BlockTorch())
for module in sys.argv[1:]:
    importlib.import_module(module)
assert 'torch' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", probe, *modules],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_no_variant_suffix_modules_or_top_level_symbols() -> None:
    """Use git for history rather than _new, _old, or _backup variants."""
    import re

    suffix = re.compile(r"_(new|old|backup)$")
    violations: list[str] = []
    for path in sorted((REPO_ROOT / "manabot").rglob("*.py")):
        rel = path.relative_to(REPO_ROOT)
        if suffix.search(path.stem):
            violations.append(f"{rel}: variant filename")
        tree = ast.parse(path.read_text(), str(path))
        for node in tree.body:
            if isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ) and suffix.search(node.name):
                violations.append(f"{rel}:{node.lineno}: {node.name}")
    assert violations == []


def test_package_init_files_stay_empty() -> None:
    """Package __init__.py files re-export nothing outside explicit facades."""
    allowlist = {
        Path("manabot/backends/__init__.py"),
        Path("manabot/backends/mlx/__init__.py"),
        Path("manabot/backends/torch/__init__.py"),
        Path("manabot/belief/__init__.py"),
        Path("manabot/managym/__init__.py"),
    }
    violations: list[str] = []
    for path in sorted((REPO_ROOT / "manabot").rglob("__init__.py")):
        rel = path.relative_to(REPO_ROOT)
        if rel in allowlist:
            continue
        tree = ast.parse(path.read_text(), str(path))
        body = tree.body
        if len(body) > 1 or (
            len(body) == 1
            and not (
                isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            )
        ):
            violations.append(str(rel))
    assert violations == [], f"Unexpected non-empty __init__.py files: {violations}"


def test_eval_sim_llm_never_spawn_multiprocessing() -> None:
    """Evaluation/simulation/LLM children launch via ChildProcess, not multiprocessing."""
    violations: list[str] = []
    for sub in ("eval", "sim", "llm"):
        for path in sorted((REPO_ROOT / "manabot" / sub).rglob("*.py")):
            rel = path.relative_to(REPO_ROOT)
            if rel == Path("manabot/sim/child.py"):
                continue
            tree = ast.parse(path.read_text(), str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "multiprocessing" or (
                            alias.name.startswith("multiprocessing.")
                            and alias.name != "multiprocessing.connection"
                        ):
                            violations.append(
                                f"{rel}:{node.lineno}: import {alias.name}"
                            )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module == "multiprocessing" or (
                        node.module.startswith("multiprocessing.")
                        and node.module != "multiprocessing.connection"
                    ):
                        violations.append(
                            f"{rel}:{node.lineno}: from {node.module} import ..."
                        )
    assert violations == []


def test_no_string_matching_observation_capacity_or_git_rev_parse() -> None:
    """Catch ObservationCapacity by type and read source_commit instead of git rev-parse."""
    violations: list[str] = []
    for root_dir in ("manabot", "managym"):
        for path in sorted((REPO_ROOT / root_dir).rglob("*.py")):
            rel = path.relative_to(REPO_ROOT)
            if "tests" in rel.parts:
                continue
            text = path.read_text()
            if "observation capacity exceeded" in text.lower():
                violations.append(f"{rel}: string-matches observation capacity error")
    for path in sorted((REPO_ROOT / "manabot/training").rglob("*.py")):
        if "rev-parse" in path.read_text():
            violations.append(f"{path.relative_to(REPO_ROOT)}: invokes git rev-parse")
    assert violations == []


def test_active_training_configs_serialize_without_exclude_if() -> None:
    """Active model/training fields serialize explicitly; exclude_if stays on wire allowlist."""
    from manabot.infra.config import ModelConfig, ObservationConfig
    from manabot.training.learning import DampedPolicyLearning, Kickstart, Learning
    from manabot.training.loops.self_play import SelfPlay

    active_configs = (
        ModelConfig,
        ObservationConfig,
        DampedPolicyLearning,
        Learning,
        Kickstart,
        SelfPlay,
    )
    violations: list[str] = []
    for cls in active_configs:
        for name, field in cls.model_fields.items():
            if cls is SelfPlay and name == "world":
                continue
            # compatibility: remove in 0.4.0 (retire-v11-flat)
            # Each input family omits the other's settings, so v11 identities hold.
            if cls is SelfPlay and name in {"observation", "decisions"}:
                continue
            if field.exclude_if is not None:
                violations.append(f"{cls.__name__}.{name}")
    assert violations == [], (
        f"Active training fields must not use exclude_if: {violations}"
    )

    allowed_exclude_if = {
        "ArchetypeSettings",  # Preserve unbridged checkpoint metadata bytes.
        "AuthoredMatchup",
        "BaselineReport",
        "Counts",
        "Deal",
        "DecisionInput",
        "DeckMatchup",
        "EvaluationKey",
        "EvaluationResult",
        "GameAttempt",
        "GameErrorPolicy",
        "GameErrorState",
        "GameInputs",
        "LocalSearchConfig",  # Historical receipt and registration fields.
        "MatchConfig",
        "MatchRow",
        "MonitorProtocol",
        "MonitorResult",
        "OpponentDeckHypothesizerMetadata",
        "PlayerRegistration",
        "RunSettings",
        "SearchDeal",  # Preserve historical Etude deal keys without search_execution.
        "SelfPlay",
        "SelfPlayRecipe",
        "SnapshotRecipe",
        "StreamRootState",
        "TrainingCoordinates",
        "UniformDecks",
    }
    unexpected: list[str] = []
    for path in sorted((REPO_ROOT / "manabot").rglob("*.py")):
        tree = ast.parse(path.read_text(), str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.keyword) and sub.arg == "exclude_if":
                        if node.name not in allowed_exclude_if:
                            unexpected.append(
                                f"{path.relative_to(REPO_ROOT)}:{node.lineno}: {node.name}"
                            )
                        break
    assert unexpected == [], (
        f"Unexpected exclude_if outside wire/identity allowlist: {unexpected}"
    )
