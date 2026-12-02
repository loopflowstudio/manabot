"""Portable settings and input references for an admitted self-play run.

The initial configuration belongs to the Etude run address. Each attempt records
the same resolved settings at its restored update. Input files are installed
before the records that name them.
"""

from __future__ import annotations

import json
from pathlib import Path
from shutil import copyfileobj
from typing import TYPE_CHECKING, NotRequired, TypedDict

from etude.identity import run_address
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


def learner_digest(settings: SelfPlay) -> str:
    """Identity of the learner settings, independent of execution and recording."""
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
            },
        )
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


def policy_reference(
    path: Path | None, backend: SelfPlayBackend, *, out: Path | None = None
) -> PolicyReference | None:
    """Identify a policy and, for a run record, retain local-only bytes."""
    if path is None:
        return None
    record = backend.metadata(path)
    provenance = record.get("source") or {}
    reference = PolicyReference(
        run=provenance.get("etude_run"),
        experiment=provenance.get("etude_experiment"),
        update=(record.get("bc") or {}).get("update"),
        sha256=file_sha256(path),
    )
    run = reference["run"]
    addressable = run and (reference["experiment"] or "/" in run)
    if out is not None and (not addressable or reference["update"] is None):
        relative = f"inputs/policy-{reference['sha256']}.safetensors"
        target = out / relative
        if not target.exists():
            with path.open("rb") as source, atomic_output(target) as output:
                copyfileobj(source, output)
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
    inputs = RunInputs(
        decks=decks,
        pretrained=policy_reference(settings.pretrained, backend, out=run.out),
        teacher=policy_reference(settings.teacher, backend, out=run.out),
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
        "learner_digest": learner_digest(settings),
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
