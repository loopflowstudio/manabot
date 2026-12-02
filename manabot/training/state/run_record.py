"""Portable settings and input references for an admitted self-play run.

Each attempt commits the resolved settings and admitted inputs for one restored
update. The initial configuration is a view of the first attempt of the run.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from itertools import zip_longest
import json
from pathlib import Path
import re
from shutil import copytree
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict

from etude.carriage import save_number
from etude.errors import EtudeError
from etude.identity import run_address
from etude.run import RunFiles
from etude.spec import Input
from etude.storage import run_directory
import numpy as np
from pydantic import BaseModel, TypeAdapter, ValidationError
from pydantic_core import to_jsonable_python

from manabot.env.decision_memory import MEMORY_FIELDS
from manabot.infra.config import MatchConfig
from manabot.infra.files import atomic_json, atomic_output
from manabot.infra.identity import (
    SHA256_PATTERN,
    canonical_json,
    canonical_sha256,
    file_sha256,
)
from manabot.model.world import checkpoint_source, input_columns
from manabot.policy.readings import Readings, legacy_readings
from manabot.training.corpus import ParentCheckpoint
from manabot.training.decks import UniformDecks
from manabot.training.learning import BatchClosure, Learning
from manabot.training.rollout.matchups import Curriculum
from managym.disclosure import DecklistSampling

if TYPE_CHECKING:
    from etude.records import RunRecord
    from etude.train.state import RestoredState

    from manabot.env.observation import ObservationSpace
    from manabot.policy.protocol import BackendPolicy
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
    from manabot.training.state.backend import PolicyBuffers, SelfPlayBackend


Behavior = Literal["current-self", "ema-self", "random"]


class DeckReference(TypedDict):
    path: str
    digest: str
    deck_count: int
    decklists: DecklistSampling
    sampling: str


class PolicyReference(ParentCheckpoint):
    experiment: str | None
    path: str
    artifact: NotRequired[dict[str, object]]


class SnapshotRequirement(TypedDict):
    producer: str
    state_sha256: NotRequired[str]
    scorer: NotRequired[str]


class SnapshotRequirements(TypedDict, total=False):
    vector: SnapshotRequirement
    bank: SnapshotRequirement
    scorer: SnapshotRequirement
    capture_predicate: SnapshotRequirement


class PolicyReferences(TypedDict):
    pretrained: PolicyReference | None
    teacher: PolicyReference | None


class TrainingInputs(PolicyReferences):
    """The references in saves written before the full setup was recorded."""

    decks: DeckReference | None


class PolicyInput(TypedDict):
    readings: dict[str, list[str]]
    buffers: dict[str, list[object]]


class CollectionSettings(TypedDict):
    learning_seats: Literal["one", "both"]
    batch_closure: BatchClosure
    games_per_stream: int | None
    matchup_curriculum: Curriculum


class AdmittedSetup(PolicyReferences):
    """The inputs and rollout behavior shared by attempts and portable saves."""

    decks: MatchConfig | DeckReference
    behavior: Behavior
    policy_input: PolicyInput
    # Older setups predate collection admission.
    collection: NotRequired[CollectionSettings]


class AdmittedSettings(TypedDict):
    model: dict[str, object]
    observation: dict[str, object]
    learning: dict[str, object]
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
        milestone = re.fullmatch(r"([0-9]+)-(?:raw|ema)\.safetensors", path.name)
        if path.is_file() and milestone is not None and int(milestone[1]) > 0:
            raise ValueError(
                f"{missing} Policy milestone {path} shows training progress"
            )
    if latest_start > 0:
        raise ValueError(required_save)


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

    def references(self) -> PolicyReferences:
        return PolicyReferences(
            pretrained=self.pretrained.reference if self.pretrained else None,
            teacher=self.teacher.reference if self.teacher else None,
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


def deck_reference(source: UniformDecks) -> DeckReference:
    digest = source.digest
    return DeckReference(
        path=f"inputs/decks-{digest}.json",
        digest=digest,
        deck_count=len(source.decks),
        decklists=source.decklists,
        sampling=source.sampling,
    )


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


def buffer_digests(buffers: Mapping[str, np.ndarray]) -> dict[str, list[object]]:
    return {
        name: [str(value.dtype), list(value.shape), sha256(value.tobytes()).hexdigest()]
        for name, value in buffers.items()
    }


def named_readings(readings: Readings) -> dict[str, list[str]]:
    return {key: [str(value) for value in values] for key, values in readings.items()}


def collection_settings(settings: SelfPlay) -> CollectionSettings:
    """Read the collector's procedure. The deck source is bound in setup.decks."""
    return CollectionSettings(
        learning_seats=settings.learning_seats,
        batch_closure=settings.batch_closure,
        games_per_stream=settings.games_per_stream,
        matchup_curriculum=settings.matchup_curriculum,
    )


def admitted_setup(
    settings: SelfPlay,
    agent: BackendPolicy,
    state: PolicyBuffers,
    references: PolicyReferences | None,
) -> AdmittedSetup:
    decks = (
        deck_reference(settings.deck_source)
        if settings.deck_source is not None
        else settings.match
    )
    assert decks is not None
    return AdmittedSetup(
        decks=decks,
        behavior=settings.behavior,
        collection=collection_settings(settings),
        policy_input=PolicyInput(
            readings=named_readings(agent.readings),
            buffers=buffer_digests(state.policy_buffers(agent)),
        ),
        pretrained=references["pretrained"] if references is not None else None,
        teacher=references["teacher"] if references is not None else None,
    )


def setup_payload(setup: AdmittedSetup | TrainingInputs) -> dict[str, object]:
    decks = setup["decks"]
    return {
        **setup,
        "decks": explicit_fields(decks) if isinstance(decks, MatchConfig) else decks,
    }


def decode_inputs(value: dict[str, object]) -> AdmittedSetup | TrainingInputs:
    if value.keys() & {"policy_input", "behavior", "collection"}:
        return TypeAdapter(AdmittedSetup).validate_python(value)
    return TypeAdapter(TrainingInputs).validate_python(value)


def resume_buffers(saved: Mapping[str, object], built: Mapping[str, object]) -> None:
    for key in sorted(saved.keys() | built.keys()):
        if key not in built or saved.get(key) != built[key]:
            raise ValueError(f"learner.safetensors: incompatible buffer {key}")


def resume_setup(
    saved: AdmittedSetup | TrainingInputs,
    current: AdmittedSetup,
    space: ObservationSpace,
    *,
    legacy_match: MatchConfig | None = None,
) -> None:
    decks = current["decks"]
    if isinstance(decks, MatchConfig):
        previous = saved["decks"] if saved["decks"] is not None else legacy_match
        if previous is not None and previous != decks:
            raise ValueError("resumed match differs from the saved run")
    elif saved["decks"] != decks:
        raise ValueError("resumed deck population differs from the saved run")
    if (
        saved["pretrained"] != current["pretrained"]
        or saved["teacher"] != current["teacher"]
    ):
        raise ValueError(
            "learner.safetensors: saved policies differ from the admitted run"
        )
    if "behavior" in saved and saved["behavior"] != current["behavior"]:
        raise ValueError(
            f"resumed behavior differs from the saved run "
            f"({saved['behavior']} -> {current['behavior']})"
        )
    if "collection" in saved:
        for name, value in saved["collection"].items():
            if value != current["collection"].get(name):
                raise ValueError(
                    f"resumed collection setting {name} differs from the saved run"
                )
    if "policy_input" in saved:
        previous_input = saved["policy_input"]
        current_input = current["policy_input"]
        resume_readings(previous_input["readings"], current_input["readings"], space)
        resume_buffers(previous_input["buffers"], current_input["buffers"])


def resume_readings(
    saved: dict[str, list[str]] | None,
    built: dict[str, list[str]],
    space: ObservationSpace,
    *,
    updates: int = 0,
) -> None:
    """Check named readings, including omissions in historical run states."""
    missing = saved is None
    if saved is None:
        if updates == 0:
            return
        legacy = legacy_readings(space)
        saved = {
            key: [str(value) for value in legacy[key][: len(values)]]
            for key, values in built.items()
        }
    if space.config.max_decision_records and saved.keys() == built.keys() - set(
        MEMORY_FIELDS
    ):
        saved = {
            **saved,
            **{key: ["own"] * space.shapes[key][-1] for key in MEMORY_FIELDS},
        }
    if saved == built:
        return

    columns = input_columns(space)

    def name(key: str, index: int) -> str:
        names = columns.get(key, ())
        return f"{key}.{names[index]}" if index < len(names) else f"{key}[{index}]"

    differ = sorted(
        f"{name(key, index)}: {was} -> {now}"
        for key in saved.keys() | built.keys()
        for index, (was, now) in enumerate(
            zip_longest(saved.get(key, ()), built.get(key, ()))
        )
        if was != now
    )
    shown = 8
    listed = ", ".join(differ[:shown]) + (
        f", and {len(differ) - shown} more" if len(differ) > shown else ""
    )
    written = "the saved run"
    if missing:
        written += ", which was written before input readings were recorded"
    raise ValueError(
        f"resumed model reads its inputs differently from {written} "
        f"({listed}); resume from the revision that started the "
        "run, or warm start from its last published policy"
    )


def policy_path(update: int, weights: Literal["raw", "ema"]) -> str:
    return f"policies/{update:08d}-{weights}.safetensors"


def stored_policy(
    reference: PolicyReference, weights: object, size: int
) -> Input | None:
    """Verify the producer's output before recording its Etude locator."""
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


def stage_policy(path: Path, staged: Path) -> str:
    """Hash the exact bytes that the learner will load."""
    checksum = sha256()
    with path.open("rb") as source, staged.open("wb") as output:
        while chunk := source.read(1024 * 1024):
            checksum.update(chunk)
            output.write(chunk)
    return checksum.hexdigest()


def admit_policy(path: Path, staged: Path, backend: SelfPlayBackend) -> AdmittedPolicy:
    """Bind metadata and weight loading to one private snapshot of the input."""
    digest = stage_policy(path, staged)
    record = backend.metadata(staged)
    provenance = record.get("source") or {}
    milestone = record.get("bc") or {}
    reference = PolicyReference(
        run=provenance.get("etude_run"),
        experiment=provenance.get("etude_experiment"),
        update=milestone.get("update"),
        sha256=digest,
        path=f"inputs/policy-{digest}.safetensors",
    )
    artifact = stored_policy(reference, milestone.get("weights"), staged.stat().st_size)
    if artifact is not None:
        reference["artifact"] = artifact.model_dump(mode="json", exclude_none=True)
    return AdmittedPolicy(staged, reference)


def resume_policy(
    path: Path | None,
    staged: Path,
    reference: PolicyReference | None,
    *,
    out: Path,
    role: Literal["pretrained", "teacher"],
) -> AdmittedPolicy | None:
    """Load the committed input and check any copy still at the recipe path."""
    if reference is None:
        if path is not None:
            raise ValueError(
                f"cannot add a {role} checkpoint on retry. Start a new run"
            )
        return None
    if path is None:
        raise ValueError(f"resumed run requires its saved {role} checkpoint setting")

    digest = reference["sha256"]
    if not re.fullmatch(SHA256_PATTERN, digest) or reference["path"] != (
        f"inputs/policy-{digest}.safetensors"
    ):
        raise ValueError(f"invalid retained {role} checkpoint reference")
    try:
        retained = stage_policy(out / reference["path"], staged)
    except OSError as exc:
        raise ValueError(
            f"cannot stage retained {role} checkpoint {digest}: {exc}"
        ) from exc
    if retained != digest:
        raise ValueError(f"retained {role} checkpoint {digest} has SHA-256 {retained}")

    try:
        supplied = file_sha256(path)
    except FileNotFoundError:
        supplied = None
    if supplied is not None and supplied != digest:
        raise ValueError(
            f"resumed {role} checkpoint differs from the saved run "
            f"({digest} -> {supplied}). Start a new run to change it"
        )
    return AdmittedPolicy(staged, reference)


@contextmanager
def admit_policies(
    settings: SelfPlay,
    backend: SelfPlayBackend,
    *,
    out: Path,
    inputs: PolicyReferences | None = None,
) -> Iterator[AdmittedPolicies]:
    """Stage fresh policy inputs or recover those bound to an existing run."""
    if (
        settings.pretrained is None
        and settings.teacher is None
        and (
            inputs is None
            or (inputs["pretrained"] is None and inputs["teacher"] is None)
        )
    ):
        yield AdmittedPolicies()
        return
    with TemporaryDirectory(prefix=".policies-", dir=out) as temporary:
        staging = Path(temporary)

        def admit(
            role: Literal["pretrained", "teacher"], path: Path | None
        ) -> AdmittedPolicy | None:
            staged = staging / f"{role}.safetensors"
            if inputs is not None:
                return resume_policy(path, staged, inputs[role], out=out, role=role)
            return admit_policy(path, staged, backend) if path is not None else None

        pretrained = admit("pretrained", settings.pretrained)
        teacher = pretrained
        if settings.teacher != settings.pretrained or (
            inputs is not None and inputs["teacher"] != inputs["pretrained"]
        ):
            teacher = admit("teacher", settings.teacher)
        yield AdmittedPolicies(pretrained=pretrained, teacher=teacher)


def retain_policy(out: Path, policy: AdmittedPolicy | None) -> None:
    if policy is None:
        return
    target = out / policy.reference["path"]
    if not target.exists() or file_sha256(target) != policy.sha256:
        target.parent.mkdir(parents=True, exist_ok=True)
        link = policy.path.with_suffix(".retain")
        link.hardlink_to(policy.path)
        link.replace(target)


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
    if settings.match is None:
        values["match"] = None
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


def record_directory(out: Path, declaration: RunRecord | None) -> Path:
    """Use the stored address and a leaf reserved outside Etude's run names."""
    if declaration is None:
        return out
    return out / "runs" / declaration.id / "_training"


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


def write_run_record(
    settings: SelfPlay,
    run: RunLocation,
    backend: SelfPlayBackend,
    collector: Collector,
    *,
    policies: AdmittedPolicies,
    setup: AdmittedSetup,
    settings_digest: str,
    start_update: int,
    target_updates: int,
    declaration: RunRecord | None = None,
    kind: str | None = None,
    recipe: str | None = None,
    restored_folder: Path | None = None,
    continued: RunRecord | None = None,
    snapshot: SnapshotRequirements | None = None,
) -> None:
    """Commit an attempt after its inputs and game roots have been admitted."""
    if settings.deck_source is not None:
        decks = setup["decks"]
        assert not isinstance(decks, MatchConfig)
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
        "reward": collector.reward.config.model_dump(mode="json"),
        "backend": backend.name,
        "seed": run.seed,
        "kind": kind,
        "recipe": recipe,
        "etude_run": declaration.id if declaration is not None else None,
        "learner_digest": settings_digest,
        "horizon": horizon,
        "inputs": {**setup_payload(setup), "snapshot": snapshot or {}},
        "start_update": start_update,
        "target_updates": target_updates,
        "source_commit": source["commit"],
        "source_dirty": source["dirty"],
    }
    records = record_directory(run.out, declaration)
    config_path = records / "config.json"
    if continued is not None:
        assert restored_folder is not None
        assert continued.continues is not None
        continues = continued.continues
        manifest = json.loads((restored_folder / "manifest.json").read_bytes())
        digest = canonical_sha256(manifest)
        save = f"inputs/state-{digest}"
        attempt["restored_state_sha256"] = digest
        attempt["continuation"] = {
            **continues.model_dump(mode="json"),
            "save": save,
        }
        retain_state(restored_folder, run.out / save, manifest)
    elif restored_folder is not None:
        attempt["restored_state_sha256"] = canonical_sha256(
            state_manifest(restored_folder)
        )

    initial = None
    if not config_path.exists():
        paths = attempt_paths(records)
        initial = config_from_attempt(earliest_attempt(paths[0]) if paths else attempt)
    attempt_path = records / "attempts" / f"{start_update}.json"
    if attempt_path.exists():
        previous = json.loads(attempt_path.read_bytes())
        history = previous.pop("prior_attempts", [])
        attempt["prior_attempts"] = [*history, previous]
    atomic_json(attempt_path, attempt)
    if initial is not None:
        atomic_json(config_path, initial)
