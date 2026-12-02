"""Portable settings and input references for an admitted self-play run.

The initial configuration belongs to the Etude run address. An attempt records
its execution settings at the restored update. Input files are installed before
the config that names them.
"""

from __future__ import annotations

import json
from pathlib import Path
from shutil import copyfileobj
from typing import TYPE_CHECKING, NotRequired, TypedDict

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
    from manabot.training.loops.self_play import RunLocation, SelfPlay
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


class RunInputs(TypedDict):
    decks: DeckReference | None
    pretrained: PolicyReference | None
    teacher: PolicyReference | None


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


def write_run_record(
    settings: SelfPlay,
    run: RunLocation,
    backend: SelfPlayBackend,
    *,
    start_update: int,
    target_updates: int,
    decks_digest: str | None,
    etude_run: str | None = None,
    kind: str | None = None,
    recipe: str | None = None,
) -> RunInputs | None:
    """Record an admitted attempt and return any inputs retained for its config."""
    config = run.out / "config.json"
    inputs = None
    if not config.exists() or json.loads(config.read_bytes())["etude_run"] != etude_run:
        decks = None
        if settings.deck_source is not None:
            assert decks_digest is not None
            decks = retain_decks(run.out, settings.deck_source, decks_digest)
        inputs = RunInputs(
            decks=decks,
            pretrained=policy_reference(settings.pretrained, backend, out=run.out),
            teacher=policy_reference(settings.teacher, backend, out=run.out),
        )
        resolved = settings.model_dump(
            mode="json",
            exclude={"world", "deck_source", "match", "game_errors", "run_settings"},
        )
        resolved["match"] = (
            explicit_fields(settings.match) if settings.match is not None else None
        )
        resolved["run_settings"] = explicit_fields(settings.run_settings)
        resolved["game_errors"] = (
            explicit_fields(settings.game_errors)
            if settings.game_errors is not None
            else None
        )
        if decks is None:
            resolved["deck_source"] = None
        learning = settings.learning
        horizon = None
        if isinstance(learning, Learning):
            horizon = learning.horizon
        elif learning.iteration_schedule is not None:
            horizon = learning.iteration_schedule.steps
        atomic_json(
            config,
            {
                "settings": resolved,
                "backend": backend.name,
                "seed": run.seed,
                "kind": kind,
                "recipe": recipe,
                "etude_run": etude_run,
                "learner_digest": learner_digest(settings),
                "horizon": horizon,
                "started_at_update": start_update,
                "inputs": inputs,
            },
        )
    attempt_path = run.out / "attempts" / f"{start_update}.json"
    attempt: dict[str, object] = {
        "etude_run": etude_run,
        "start_update": start_update,
        "target_updates": target_updates,
        "commit": checkpoint_source()["commit"],
        "backend": backend.name,
        "device": settings.device,
        "precision": settings.precision,
        "workers": settings.workers,
        "threads": settings.threads,
        "bucketed_shapes": settings.bucketed_shapes,
        "live_tokens": settings.live_tokens,
        "collection_rows": settings.collection_rows,
        "bootstrap_rows": settings.bootstrap_rows,
        "learner_rows": settings.learner_rows,
    }
    if attempt_path.exists():
        previous = json.loads(attempt_path.read_bytes())
        history = previous.pop("prior_attempts", [])
        attempt["prior_attempts"] = [*history, previous]
    atomic_json(attempt_path, attempt)
    return inputs
