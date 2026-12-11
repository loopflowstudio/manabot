"""Portable settings and input references for an admitted self-play run.

Each attempt commits the resolved settings and admitted inputs for one restored
update. The initial configuration is a view of the first attempt of the run.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from shutil import copytree
from typing import TYPE_CHECKING, NotRequired, TypedDict

from etude.carriage import save_number
from pydantic import TypeAdapter, ValidationError

from manabot.infra.config import MatchConfig, RewardConfig
from manabot.infra.files import atomic_json, atomic_output
from manabot.infra.identity import canonical_json, canonical_sha256, file_sha256
from manabot.model.world import checkpoint_source
from manabot.policy.inference import InferenceExecution, InferenceLayout
from manabot.scene.config import SceneConfig
from manabot.training.decks import UniformDecks
from manabot.training.learning import Learning
from manabot.training.state.policy_sources import AdmittedPolicies, retain_policy
from manabot.training.state.training_setup import (
    AdmittedSetup,
    DeckReference,
    TrainingInputs,
    decode_inputs,
    explicit_fields,
    setup_payload,
)

if TYPE_CHECKING:
    from etude.records import Continuation
    from etude.train.state import RestoredState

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
    from manabot.training.state.learner_checkpoint import LearningFork


class SnapshotRequirement(TypedDict):
    producer: str
    state_sha256: NotRequired[str]
    scorer: NotRequired[str]


class SnapshotRequirements(TypedDict, total=False):
    vector: SnapshotRequirement
    bank: SnapshotRequirement
    scorer: SnapshotRequirement
    capture_predicate: SnapshotRequirement


class AdmittedSettings(TypedDict):
    model: NotRequired[dict[str, object]]
    scene: NotRequired[SceneConfig | None]
    observation: NotRequired[dict[str, object]]
    decisions: NotRequired[dict[str, object]]
    learning: dict[str, object]
    # compatibility: remove in 0.4.0 (implicit training saves)
    match: NotRequired[MatchConfig | None]


class InheritedSave(TypedDict):
    save: str


class AttemptAdmission(TypedDict):
    settings: AdmittedSettings
    inputs: dict[str, object]
    continuation: NotRequired[InheritedSave]
    restored_state_sha256: NotRequired[str]


@dataclass(frozen=True)
class TrainingAdmission:
    settings: AdmittedSettings
    inputs: AdmittedSetup | TrainingInputs
    latest_start: int
    inherited: InheritedSave | None
    restored_state_sha256: str | None


def require_recovery(
    out: Path,
    saved: RestoredState | None,
    admission: TrainingAdmission | None,
    *,
    producing_run: str,
) -> None:
    """Require Etude's selection when an attempt or surviving output proves progress."""
    latest_start = admission.latest_start if admission is not None else 0
    inherited = admission.inherited if admission is not None else None
    archive = (
        f". The inherited save is archived at {out / inherited['save']}"
        if inherited is not None
        else ""
    )
    required_save = (
        f"self-play requires a selected save at update {latest_start} or later{archive}"
    )
    if saved is not None:
        if saved.record.at.get("updates", 0) < latest_start:
            raise ValueError(required_save)
        if (
            admission is not None
            and inherited is not None
            and (saved.record.extra or {}).get("producing_run") != producing_run
            and canonical_sha256(state_manifest(saved.path))
            != admission.restored_state_sha256
        ):
            raise ValueError(
                f"selected save differs from the admitted inherited save{archive}"
            )
        return
    if inherited is not None:
        raise ValueError(required_save)

    state = out / "state"
    missing = (
        f"self-play requires {state / 'current.json'} to select a save "
        f"at update {latest_start} or later."
    )
    if folder := max(
        (
            path
            for path in state.glob("save-*")
            if path.is_dir() and save_number(path.name) is not None
        ),
        key=lambda path: save_number(path.name) or 0,
        default=None,
    ):
        raise ValueError(f"{missing} Save folder {folder} survives")
    for path in (out / "policies").glob("*.safetensors"):
        milestone = re.fullmatch(
            r"([0-9]+)-(?:raw|ema|learner)\.safetensors", path.name
        )
        if path.is_file() and milestone is not None and int(milestone[1]) > 0:
            raise ValueError(
                f"{missing} Policy milestone {path} shows training progress"
            )
    if latest_start > 0:
        raise ValueError(required_save)


def retain_decks(out: Path, source: UniformDecks, reference: DeckReference) -> None:
    path = out / reference["path"]
    try:
        valid = (
            UniformDecks.model_validate_json(path.read_bytes()).digest
            == reference["digest"]
        )
    except (FileNotFoundError, ValidationError):
        valid = False
    if not valid:
        with atomic_output(path) as output:
            output.write(canonical_json(explicit_fields(source)))


def state_manifest(folder: Path) -> dict[str, str]:
    """Hash a completed Etude save, including its counts and file inventory."""
    return {
        path.relative_to(folder).as_posix(): file_sha256(path)
        for path in folder.rglob("*")
        if path.is_file() and path != folder / "manifest.json"
    }


def stage_state(folder: Path, staged: Path) -> Path:
    """Prepare a verified private copy to restore while admitting game roots."""
    manifest = state_manifest(folder)
    copytree(folder, staged)
    if state_manifest(staged) != manifest:
        raise ValueError(f"save changed while staging {folder}")
    atomic_json(staged / "manifest.json", manifest)
    return staged


def retain_state(staged: Path, target: Path, manifest: dict[str, str]) -> None:
    """Install the admitted starting save outside Etude's rolling state directory."""
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        staged.replace(target)
    elif (
        json.loads((target / "manifest.json").read_bytes()) != manifest
        or state_manifest(target) != manifest
    ):
        raise ValueError(f"retained save differs from its manifest: {target}")


def producer_name(value: object) -> str:
    cls = type(value)
    module = getattr(value, "__module__", cls.__module__)
    name = getattr(value, "__qualname__", cls.__qualname__)
    return f"{module}.{name}"


def snapshot_requirements(
    collector: Collector | None,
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
        if collector is not None and collector.snapshot_bank is bank:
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
    # Input references replace only populated sources. In particular, never
    # serialize a multi-megabyte sampled roster into the attempt.
    sources = {"match", "deck_source", "pretrained", "teacher"}
    excluded = {"world"} | {
        name for name in sources if getattr(settings, name) is not None
    }
    if settings.scene is not None:
        excluded.add("model")
    values = settings.model_dump(mode="json", exclude=excluded)
    values["learning"] = explicit_fields(settings.learning)
    values["run_settings"] = explicit_fields(settings.run_settings)
    if settings.game_errors is not None:
        values["game_errors"] = explicit_fields(settings.game_errors)
    return values


def record_directory(out: Path, address: str | None) -> Path:
    """Use the stored address and a leaf reserved outside Etude's run names."""
    return out if address is None else out / "runs" / address / "_training"


def attempt_paths(records: Path) -> list[Path]:
    return sorted(
        (
            path
            for path in (records / "attempts").glob("*.json")
            if path.stem.isdecimal()
        ),
        key=lambda path: int(path.stem),
    )


def earliest_attempt(path: Path) -> dict[str, object]:
    """Keep the original receipt when multiple attempts start at one update."""
    attempt = json.loads(path.read_bytes())
    history = attempt.pop("prior_attempts", [])
    return history[0] if history else attempt


def training_admission(records: Path) -> TrainingAdmission | None:
    paths = attempt_paths(records)
    if not paths:
        return None
    first = TypeAdapter(AttemptAdmission).validate_python(earliest_attempt(paths[0]))
    return TrainingAdmission(
        settings=first["settings"],
        inputs=decode_inputs(first["inputs"]),
        latest_start=int(paths[-1].stem),
        inherited=first.get("continuation"),
        restored_state_sha256=first.get("restored_state_sha256"),
    )


def commit_attempt(records: Path, attempt: dict[str, object]) -> None:
    """Append this start to its history before materializing the initial config."""
    attempt_path = records / "attempts" / f"{attempt['start_update']}.json"
    if attempt_path.exists():
        previous = json.loads(attempt_path.read_bytes())
        history = previous.pop("prior_attempts", [])
        attempt = {**attempt, "prior_attempts": [*history, previous]}
    atomic_json(attempt_path, attempt)
    config_path = records / "config.json"
    if not config_path.exists():
        # A previous attempt may have committed just before config publication.
        initial = earliest_attempt(attempt_paths(records)[0])
        initial["started_at_update"] = initial.pop("start_update")
        atomic_json(config_path, initial)


def write_run_record(
    settings: SelfPlay,
    run: RunLocation,
    collector: Collector | None,
    *,
    policies: AdmittedPolicies,
    setup: AdmittedSetup,
    settings_digest: str,
    start_update: int,
    target_updates: int,
    layout: InferenceLayout | None,
    address: str | None = None,
    kind: str | None = None,
    recipe: str | None = None,
    restored_folder: Path | None = None,
    continuation: Continuation | None = None,
    snapshot: SnapshotRequirements | None = None,
    learning_fork: LearningFork | None = None,
) -> None:
    """Commit an attempt after its inputs and game roots have been admitted."""
    if settings.deck_source is not None:
        decks = setup["decks"]
        assert not isinstance(decks, MatchConfig)
        if collector is not None:
            assert collector.decks_digest == decks["digest"]
        retain_decks(run.out, settings.deck_source, decks)
    retain_policy(run.out, policies.pretrained)
    if policies.teacher is not policies.pretrained:
        retain_policy(run.out, policies.teacher)
    learning = settings.learning
    horizon = None
    if isinstance(learning, Learning):
        horizon = learning.horizon
    elif learning.iteration_schedule is not None:
        horizon = learning.iteration_schedule.steps
    source = checkpoint_source()
    attempt: dict[str, object] = {
        "settings": resolved_settings(settings),
        "reward": (collector.reward.config if collector else RewardConfig()).model_dump(
            mode="json"
        ),
        "backend": "torch",
        "seed": run.seed,
        "kind": kind,
        "recipe": recipe,
        "etude_run": address,
        "learner_digest": settings_digest,
        "horizon": horizon,
        "inputs": {**setup_payload(setup), "snapshot": snapshot or {}},
        "start_update": start_update,
        "target_updates": target_updates,
        "source_commit": source["commit"],
        "source_dirty": source["dirty"],
    }
    if settings.scene is None:
        attempt["collection_inference"] = asdict(
            InferenceExecution(
                "torch",
                settings.device,
                settings.precision,
                layout,
            )
        )
    if learning_fork is not None:
        attempt["learning_fork"] = learning_fork
    if continuation is not None:
        assert restored_folder is not None
        manifest = json.loads((restored_folder / "manifest.json").read_bytes())
        digest = canonical_sha256(manifest)
        save = f"inputs/state-{digest}"
        attempt["restored_state_sha256"] = digest
        attempt["continuation"] = {
            **continuation.model_dump(mode="json"),
            "save": save,
        }
        retain_state(restored_folder, run.out / save, manifest)
    elif restored_folder is not None:
        attempt["restored_state_sha256"] = canonical_sha256(
            state_manifest(restored_folder)
        )

    commit_attempt(record_directory(run.out, address), attempt)
