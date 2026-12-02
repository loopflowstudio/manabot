"""Portable settings and input references for an admitted self-play run.

Each attempt commits the resolved settings and admitted inputs for one restored
update. The initial configuration is a view of the first attempt of the run.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict

from etude.errors import EtudeError
from etude.identity import run_address
from etude.run import RunFiles
from etude.spec import Input
from etude.storage import run_directory
from pydantic import BaseModel
from pydantic_core import to_jsonable_python

from manabot.infra.files import atomic_json, atomic_output
from manabot.infra.identity import canonical_json, canonical_sha256, file_sha256
from manabot.model.world import checkpoint_source
from manabot.training.corpus import ParentCheckpoint
from manabot.training.decks import UniformDecks
from manabot.training.learning import Learning
from managym.disclosure import DecklistSampling

if TYPE_CHECKING:
    from etude.records import RunRecord

    from manabot.training.loops.self_play import RunLocation, SelfPlay
    from manabot.training.rollout.collection import Collector
    from manabot.training.rollout.snapshot_vector import (
        SnapshotVector,
        SnapshotVectorFactory,
    )
    from manabot.training.rollout.snapshots import (
        CapturePredicate,
        SnapshotBank,
        SnapshotScorer,
    )
    from manabot.training.state.backend import SelfPlayBackend


class DeckReference(TypedDict):
    path: str
    digest: str
    deck_count: int
    decklists: DecklistSampling
    sampling: str


class PolicyReference(ParentCheckpoint):
    experiment: str | None
    artifact: NotRequired[dict[str, object]]
    path: NotRequired[str]


class SnapshotRequirement(TypedDict):
    producer: str
    state_sha256: NotRequired[str]
    scorer: NotRequired[str]


class SnapshotRequirements(TypedDict, total=False):
    vector: SnapshotRequirement
    bank: SnapshotRequirement
    scorer: SnapshotRequirement
    capture_predicate: SnapshotRequirement


class RunInputs(TypedDict):
    decks: DeckReference | None
    pretrained: PolicyReference | None
    teacher: PolicyReference | None
    snapshot: SnapshotRequirements


class PolicyChecksums(TypedDict):
    pretrained: str | None
    teacher: str | None


@dataclass(frozen=True)
class AdmittedPolicy:
    path: Path
    reference: PolicyReference

    @property
    def sha256(self) -> str:
        return self.reference["sha256"]


@dataclass(frozen=True)
class AdmittedPolicies:
    pretrained: AdmittedPolicy | None = None
    teacher: AdmittedPolicy | None = None

    def checksums(self) -> PolicyChecksums:
        return PolicyChecksums(
            pretrained=self.pretrained.sha256 if self.pretrained else None,
            teacher=self.teacher.sha256 if self.teacher else None,
        )


def policy_checksums(settings: SelfPlay) -> PolicyChecksums:
    pretrained = file_sha256(settings.pretrained) if settings.pretrained else None
    teacher = pretrained
    if settings.teacher != settings.pretrained:
        teacher = file_sha256(settings.teacher) if settings.teacher else None
    return PolicyChecksums(pretrained=pretrained, teacher=teacher)


def learner_digest(
    settings: SelfPlay, *, policies: PolicyChecksums | None = None
) -> str:
    """Identity of the learner settings, independent of execution and recording."""
    if policies is None:
        policies = policy_checksums(settings)
    return canonical_sha256(
        settings.model_dump(
            mode="json",
            exclude={
                "device",
                "workers",
                "threads",
                "run_settings",
                "collection_rows",
                "bootstrap_rows",
                "learner_rows",
                "pretrained",
                "teacher",
            },
        )
        | policies
    )


def explicit_fields(config: BaseModel) -> dict[str, object]:
    """Expand omitted fields without changing the model's identity encoding."""
    values = config.model_dump(mode="json")
    for name in type(config).model_fields.keys() - values.keys():
        values[name] = to_jsonable_python(getattr(config, name))
    return values


def retain_decks(out: Path, source: UniformDecks, digest: str) -> DeckReference:
    relative = f"inputs/decks-{digest}.json"
    path = out / relative
    if not path.exists():
        with atomic_output(path) as output:
            output.write(canonical_json(explicit_fields(source)))
    return DeckReference(
        path=relative,
        digest=digest,
        deck_count=len(source.decks),
        decklists=source.decklists,
        sampling=source.sampling,
    )


def policy_path(update: int, weights: Literal["raw", "ema"]) -> str:
    return f"policies/{update:08d}-{weights}.safetensors"


def stored_policy(
    reference: PolicyReference, weights: object, size: int
) -> Input | None:
    """Verify the producer's retained output before using it as an Etude input."""
    experiment, run, update = (
        reference["experiment"],
        reference["run"],
        reference["update"],
    )
    if run is None or not isinstance(update, int) or weights not in ("raw", "ema"):
        return None
    if experiment is None:
        experiment, separator, _ = run.partition("/")
        if not separator:
            return None
    try:
        _, root = run_directory(None, experiment, run)
        owner = RunFiles(root).run_file()
        if (
            owner is None
            or owner.experiment != experiment
            or owner.id != run_address(run, experiment)
        ):
            return None
        key = "out/" + policy_path(update, "raw" if weights == "raw" else "ema")
        stored = root / key
        if stored.stat().st_size != size or file_sha256(stored) != reference["sha256"]:
            return None
        return Input(
            name="policy",
            run=owner.id,
            key=key,
            uri=stored.resolve().as_uri(),
            sha256=reference["sha256"],
            size_bytes=size,
        )
    except (EtudeError, OSError, ValueError):
        return None


def admit_policy(path: Path, staged: Path, backend: SelfPlayBackend) -> AdmittedPolicy:
    """Bind metadata and weight loading to one private snapshot of the input."""
    checksum = sha256()
    with path.open("rb") as source, staged.open("wb") as output:
        while chunk := source.read(1024 * 1024):
            checksum.update(chunk)
            output.write(chunk)
    digest = checksum.hexdigest()
    record = backend.metadata(staged)
    provenance = record.get("source") or {}
    milestone = record.get("bc") or {}
    reference = PolicyReference(
        run=provenance.get("etude_run"),
        experiment=provenance.get("etude_experiment"),
        update=milestone.get("update"),
        sha256=digest,
    )
    artifact = stored_policy(reference, milestone.get("weights"), staged.stat().st_size)
    if artifact is not None:
        reference["artifact"] = artifact.model_dump(mode="json", exclude_none=True)
    else:
        reference["path"] = f"inputs/policy-{digest}.safetensors"
    return AdmittedPolicy(staged, reference)


@contextmanager
def admit_policies(
    settings: SelfPlay, backend: SelfPlayBackend, *, out: Path
) -> Iterator[AdmittedPolicies]:
    if settings.pretrained is None and settings.teacher is None:
        yield AdmittedPolicies()
        return
    with TemporaryDirectory(prefix=".policies-", dir=out) as temporary:
        staging = Path(temporary)
        pretrained = (
            admit_policy(
                settings.pretrained, staging / "pretrained.safetensors", backend
            )
            if settings.pretrained is not None
            else None
        )
        teacher = pretrained
        if settings.teacher != settings.pretrained:
            teacher = (
                admit_policy(settings.teacher, staging / "teacher.safetensors", backend)
                if settings.teacher is not None
                else None
            )
        yield AdmittedPolicies(pretrained=pretrained, teacher=teacher)


def retain_policy(out: Path, policy: AdmittedPolicy | None) -> PolicyReference | None:
    if policy is None:
        return None
    if (relative := policy.reference.get("path")) is not None:
        target = out / relative
        if not target.exists() or file_sha256(target) != policy.sha256:
            target.parent.mkdir(parents=True, exist_ok=True)
            link = policy.path.with_suffix(".retain")
            link.hardlink_to(policy.path)
            link.replace(target)
    return policy.reference


def state_manifest(folder: Path) -> dict[str, str]:
    """Hash a completed Etude save, including its counts and file inventory."""
    return {
        path.relative_to(folder).as_posix(): file_sha256(path)
        for path in folder.rglob("*")
        if path.is_file() and path != folder / "manifest.json"
    }


def retain_state(out: Path, folder: Path) -> Path:
    """Keep the inherited save outside Etude's rolling state directory."""
    manifest = state_manifest(folder)
    digest = canonical_sha256(manifest)
    target = out / "inputs" / f"state-{digest}"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".state-", dir=target.parent) as temporary:
            staged = Path(temporary)
            copytree(folder, staged, dirs_exist_ok=True)
            if state_manifest(staged) != manifest:
                raise ValueError(f"save changed while retaining {folder}")
            atomic_json(staged / "manifest.json", manifest)
            staged.rename(target)
    elif (
        json.loads((target / "manifest.json").read_bytes()) != manifest
        or state_manifest(target) != manifest
    ):
        raise ValueError(f"retained save differs from its manifest: {target}")
    return target


def producer_name(value: object) -> str:
    cls = type(value)
    module = getattr(value, "__module__", cls.__module__)
    name = getattr(value, "__qualname__", cls.__qualname__)
    return f"{module}.{name}"


def snapshot_requirements(
    collector: Collector,
    *,
    vector: SnapshotVector | SnapshotVectorFactory | None,
    bank: SnapshotBank | None,
    scorer: SnapshotScorer | None,
    capture_predicate: CapturePredicate | None,
) -> SnapshotRequirements:
    """Describe the snapshot components the caller must supply again."""
    requirements = SnapshotRequirements()
    if vector is not None:
        requirements["vector"] = SnapshotRequirement(producer=producer_name(vector))
    if bank is not None:
        reference = SnapshotRequirement(producer=producer_name(bank))
        if collector.snapshot_bank is bank:
            reference["state_sha256"] = canonical_sha256(
                bank.state().model_dump(mode="json")
            )
        if bank.scorer is not None:
            reference["scorer"] = producer_name(bank.scorer)
        requirements["bank"] = reference
    if scorer is not None:
        requirements["scorer"] = SnapshotRequirement(producer=producer_name(scorer))
    if capture_predicate is not None:
        requirements["capture_predicate"] = SnapshotRequirement(
            producer=producer_name(capture_predicate)
        )
    return requirements


def resolved_settings(settings: SelfPlay) -> dict[str, object]:
    values = settings.model_dump(
        mode="json",
        exclude={
            "world",
            "deck_source",
            "match",
            "game_errors",
            "run_settings",
            "pretrained",
            "teacher",
        },
    )
    values["match"] = (
        explicit_fields(settings.match) if settings.match is not None else None
    )
    values["run_settings"] = explicit_fields(settings.run_settings)
    values["game_errors"] = (
        explicit_fields(settings.game_errors)
        if settings.game_errors is not None
        else None
    )
    if settings.deck_source is None:
        values["deck_source"] = None
    if settings.pretrained is None:
        values["pretrained"] = None
    if settings.teacher is None:
        values["teacher"] = None
    return values


def config_from_attempt(attempt: dict[str, object]) -> dict[str, object]:
    config = attempt.copy()
    config["started_at_update"] = config.pop("start_update")
    return config


def first_attempt(out: Path, etude_run: str | None) -> dict[str, object] | None:
    """Recover the initial admission from the committed attempt files."""
    paths = (
        path for path in (out / "attempts").glob("*.json") if path.stem.isdecimal()
    )
    for path in sorted(paths, key=lambda path: int(path.stem)):
        attempt = json.loads(path.read_bytes())
        if attempt["etude_run"] == etude_run:
            history = attempt.pop("prior_attempts", [])
            return history[0] if history else attempt
    return None


def run_config(out: Path) -> dict[str, object]:
    path = out / "config.json"
    return json.loads(path.read_bytes()) if path.exists() else {}


def continued_start(out: Path, declaration: RunRecord | None) -> RunRecord | None:
    """Identify a child that has yet to commit its starting attempt."""
    if declaration is None or declaration.continues is None:
        return None
    config = run_config(out)
    if config.get("etude_run") == declaration.id or first_attempt(out, declaration.id):
        return None
    return declaration


def write_run_record(
    settings: SelfPlay,
    run: RunLocation,
    backend: SelfPlayBackend,
    collector: Collector,
    *,
    policies: AdmittedPolicies,
    settings_digest: str,
    start_update: int,
    target_updates: int,
    etude_run: str | None = None,
    kind: str | None = None,
    recipe: str | None = None,
    restored_folder: Path | None = None,
    continued: RunRecord | None = None,
    snapshot: SnapshotRequirements | None = None,
) -> RunInputs:
    """Record an admitted attempt and return the inputs it references."""
    decks = None
    if settings.deck_source is not None:
        assert collector.decks_digest is not None
        decks = retain_decks(run.out, settings.deck_source, collector.decks_digest)
    pretrained = retain_policy(run.out, policies.pretrained)
    inputs = RunInputs(
        decks=decks,
        pretrained=pretrained,
        teacher=(
            pretrained
            if policies.teacher is policies.pretrained
            else retain_policy(run.out, policies.teacher)
        ),
        snapshot=snapshot if snapshot is not None else SnapshotRequirements(),
    )
    learning = settings.learning
    horizon = None
    if isinstance(learning, Learning):
        horizon = learning.horizon
    elif learning.iteration_schedule is not None:
        horizon = learning.iteration_schedule.steps
    source = checkpoint_source()
    attempt: dict[str, object] = {
        "settings": resolved_settings(settings),
        "reward": collector.reward.config.model_dump(mode="json"),
        "backend": backend.name,
        "seed": run.seed,
        "kind": kind,
        "recipe": recipe,
        "etude_run": etude_run,
        "learner_digest": settings_digest,
        "horizon": horizon,
        "inputs": inputs,
        "start_update": start_update,
        "target_updates": target_updates,
        "source_commit": source["commit"],
        "source_dirty": source["dirty"],
    }
    config = run_config(run.out)
    if continued is not None:
        assert restored_folder is not None
        assert continued.continues is not None
        continues = continued.continues
        manifest = json.loads((restored_folder / "manifest.json").read_bytes())
        attempt["restored_state_sha256"] = canonical_sha256(manifest)
        attempt["continuation"] = {
            **continues.model_dump(mode="json"),
            "run": config.get("etude_run")
            or run_address(continues.parent.source_id, continued.experiment),
            "save": restored_folder.relative_to(run.out).as_posix(),
        }
    elif restored_folder is not None:
        attempt["restored_state_sha256"] = canonical_sha256(
            state_manifest(restored_folder)
        )

    initial = None
    if not config or config["etude_run"] != etude_run:
        initial = config_from_attempt(first_attempt(run.out, etude_run) or attempt)
    attempt_path = run.out / "attempts" / f"{start_update}.json"
    if attempt_path.exists():
        previous = json.loads(attempt_path.read_bytes())
        if previous["etude_run"] == etude_run:
            history = previous.pop("prior_attempts", [])
            attempt["prior_attempts"] = [*history, previous]
    atomic_json(attempt_path, attempt)
    if initial is not None:
        atomic_json(run.out / "config.json", initial)
    return inputs
