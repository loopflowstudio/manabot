"""Portable settings and input references for an admitted self-play run.

The initial configuration belongs to the Etude run address. Each attempt records
the same resolved settings at its restored update. Input files are installed
before the records that name them.
"""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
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


def policy_reference(
    path: Path | None, digest: str | None, backend: SelfPlayBackend, *, out: Path
) -> PolicyReference | None:
    """Locate the verified artifact or retain a content-addressed copy."""
    if path is None:
        return None
    assert digest is not None
    record = backend.metadata(path)
    provenance = record.get("source") or {}
    milestone = record.get("bc") or {}
    reference = PolicyReference(
        run=provenance.get("etude_run"),
        experiment=provenance.get("etude_experiment"),
        update=milestone.get("update"),
        sha256=digest,
    )
    artifact = stored_policy(reference, milestone.get("weights"), path.stat().st_size)
    if artifact is not None:
        reference["artifact"] = artifact.model_dump(mode="json", exclude_none=True)
        return reference

    relative = f"inputs/policy-{digest}.safetensors"
    target = out / relative
    if not target.exists() or file_sha256(target) != digest:
        with path.open("rb") as source, atomic_output(target) as output:
            checksum = sha256()
            while chunk := source.read(1024 * 1024):
                checksum.update(chunk)
                output.write(chunk)
            if checksum.hexdigest() != digest:
                raise ValueError(f"policy changed while retaining {path}")
    reference["path"] = relative
    return reference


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
        exclude={"world", "deck_source", "match", "game_errors", "run_settings"},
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
    return values


def write_run_record(
    settings: SelfPlay,
    run: RunLocation,
    backend: SelfPlayBackend,
    collector: Collector,
    *,
    start_update: int,
    target_updates: int,
    etude_run: str | None = None,
    kind: str | None = None,
    recipe: str | None = None,
    declaration: RunRecord | None = None,
    restored_folder: Path | None = None,
    snapshot: SnapshotRequirements | None = None,
) -> RunInputs:
    """Record an admitted attempt and return the inputs it references."""
    decks = None
    if settings.deck_source is not None:
        assert collector.decks_digest is not None
        decks = retain_decks(run.out, settings.deck_source, collector.decks_digest)
    policies = policy_checksums(settings)
    pretrained = policy_reference(
        settings.pretrained, policies["pretrained"], backend, out=run.out
    )
    inputs = RunInputs(
        decks=decks,
        pretrained=pretrained,
        teacher=(
            pretrained
            if policies["teacher"] == policies["pretrained"]
            else policy_reference(
                settings.teacher, policies["teacher"], backend, out=run.out
            )
        ),
        snapshot=snapshot if snapshot is not None else SnapshotRequirements(),
    )
    learning = settings.learning
    horizon = None
    if isinstance(learning, Learning):
        horizon = learning.horizon
    elif learning.iteration_schedule is not None:
        horizon = learning.iteration_schedule.steps
    resolved = {
        "settings": resolved_settings(settings),
        "reward": collector.reward.config.model_dump(mode="json"),
        "backend": backend.name,
        "seed": run.seed,
        "kind": kind,
        "recipe": recipe,
        "etude_run": etude_run,
        "learner_digest": learner_digest(settings, policies=policies),
        "horizon": horizon,
        "inputs": inputs,
    }
    config = run.out / "config.json"
    prior_config = json.loads(config.read_bytes()) if config.exists() else {}
    new_config = not prior_config or prior_config["etude_run"] != etude_run
    save_path = (
        restored_folder.relative_to(run.out).as_posix() if restored_folder else None
    )
    parent = None if new_config else prior_config.get("continuation")
    if (
        new_config
        and save_path is not None
        and declaration is not None
        and (continues := declaration.continues) is not None
    ):
        parent = {
            **continues.model_dump(mode="json"),
            "run": prior_config.get("etude_run")
            or run_address(continues.parent.source_id, declaration.experiment),
            "save": save_path,
        }
    attempt: dict[str, object] = dict(resolved)
    if parent is not None and parent["save"] == save_path:
        attempt["continuation"] = parent
    if new_config:
        atomic_json(config, attempt | {"started_at_update": start_update})

    source = checkpoint_source()
    attempt.update(
        start_update=start_update,
        target_updates=target_updates,
        source_commit=source["commit"],
        source_dirty=source["dirty"],
    )
    attempt_path = run.out / "attempts" / f"{start_update}.json"
    if attempt_path.exists():
        previous = json.loads(attempt_path.read_bytes())
        if previous["etude_run"] == etude_run:
            history = previous.pop("prior_attempts", [])
            attempt["prior_attempts"] = [*history, previous]
    atomic_json(attempt_path, attempt)
    return inputs
