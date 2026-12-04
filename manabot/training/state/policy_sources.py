"""Admit the exact pretrained and teacher checkpoint bytes used for training.

Stage each input privately before loading it. Committed runs recover those
inputs by digest. A verified Etude locator records the producer when available.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
from struct import error as StructError
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict, cast

from etude.errors import EtudeError
from etude.identity import run_address
from etude.run import RunFiles
from etude.spec import Input
from etude.storage import run_directory
from pydantic import TypeAdapter

from manabot.infra.identity import SHA256_PATTERN, canonical_sha256, file_sha256
from manabot.policy.checkpoint import (
    LEARNER_KIND,
    NotAContainer,
    read_safetensor_metadata,
)
from manabot.training.corpus import ParentCheckpoint

if TYPE_CHECKING:
    from manabot.training.loops.self_play import SelfPlay
    from manabot.training.state.backend import SelfPlayBackend


class PolicyReference(ParentCheckpoint):
    experiment: str | None
    path: str
    artifact: NotRequired[dict[str, object]]


class PolicyReferences(TypedDict):
    pretrained: PolicyReference | None
    teacher: PolicyReference | None


class PolicyChecksums(TypedDict):
    pretrained: str | None
    teacher: str | None


@dataclass(frozen=True)
class AdmittedPolicy:
    path: Path
    reference: PolicyReference
    is_learner: bool = False

    @property
    def sha256(self) -> str:
        return self.reference["sha256"]


@dataclass(frozen=True)
class AdmittedPolicies:
    pretrained: AdmittedPolicy | None = None
    teacher: AdmittedPolicy | None = None

    def loading_settings(self, settings: SelfPlay) -> SelfPlay:
        """Use private policy snapshots. Learner tensors are restored separately."""
        return settings.model_copy(
            update={
                "pretrained": (
                    self.pretrained.path
                    if self.pretrained is not None and not self.pretrained.is_learner
                    else None
                ),
                "teacher": self.teacher.path if self.teacher else None,
            }
        )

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
    settings: SelfPlay, *, policies: AdmittedPolicies | None = None
) -> str:
    """Identity of the learner settings, independent of execution and recording."""
    checksums = policy_checksums(settings) if policies is None else policies.checksums()
    return canonical_sha256(
        settings.model_dump(
            mode="json",
            exclude={
                "device",
                "workers",
                "threads",
                "run_settings",
                "checkpoint_learner",
                "collection_rows",
                "bootstrap_rows",
                "learner_rows",
                "pretrained",
                "teacher",
            }
            | ({"model"} if settings.scene is not None else set())
            | ({"scene"} if settings.scene is None else set()),
        )
        | checksums
    )


type MilestoneWeights = Literal["raw", "ema", "learner"]


def policy_path(update: int, weights: MilestoneWeights) -> str:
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
    if (
        run is None
        or not isinstance(update, int)
        or weights not in ("raw", "ema", "learner")
    ):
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
        key = "out/" + policy_path(update, cast(MilestoneWeights, weights))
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


def safetensor_header(path: Path) -> dict[str, str]:
    """String metadata of a safetensors file, or empty for another format.

    A published policy may be in legacy Torch format.
    """
    try:
        return read_safetensor_metadata(path)
    except (ValueError, StructError):
        return {}


def learner_metadata(path: Path) -> dict[str, str] | None:
    """Recognize a milestone learner, allowing the usual policy reader for other files."""
    metadata = safetensor_header(path)
    return metadata if metadata.get("kind") == LEARNER_KIND else None


class LearnerSource(TypedDict):
    etude_run: str | None
    etude_experiment: str | None


def admit_policy(path: Path, staged: Path, backend: SelfPlayBackend) -> AdmittedPolicy:
    """Bind metadata and weight loading to one private snapshot of the input."""
    digest = stage_policy(path, staged)
    metadata = learner_metadata(staged)
    if metadata is not None:
        provenance = TypeAdapter(LearnerSource).validate_json(
            metadata.get("source", "")
        )
        update = TypeAdapter(int).validate_json(metadata.get("update", ""), strict=True)
        weights = LEARNER_KIND
    else:
        record = backend.metadata(staged)
        provenance = record.get("source") or {}
        milestone = record.get("bc") or {}
        update = milestone.get("update")
        weights = milestone.get("weights")
    reference = PolicyReference(
        run=provenance.get("etude_run"),
        experiment=provenance.get("etude_experiment"),
        update=update,
        sha256=digest,
        path=f"inputs/policy-{digest}.safetensors",
    )
    artifact = stored_policy(reference, weights, staged.stat().st_size)
    if artifact is not None:
        reference["artifact"] = artifact.model_dump(mode="json", exclude_none=True)
    return AdmittedPolicy(staged, reference, is_learner=metadata is not None)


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
    return AdmittedPolicy(
        staged, reference, is_learner=learner_metadata(staged) is not None
    )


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
            if path is None:
                return None
            try:
                return admit_policy(path, staged, backend)
            except NotAContainer as error:
                # Name the recipe's file, not the private staged copy.
                message = str(error).replace(str(staged), str(path))
                if "param_steps" in safetensor_header(staged):
                    message += (
                        ". This learner belongs to a rolling save. "
                        "To fork, use out/policies/NNNNNNNN-learner.safetensors"
                    )
                raise NotAContainer(f"SelfPlay.{role}: {message}") from error

        pretrained = admit("pretrained", settings.pretrained)
        teacher = pretrained
        if settings.teacher != settings.pretrained or (
            inputs is not None and inputs["teacher"] != inputs["pretrained"]
        ):
            teacher = admit("teacher", settings.teacher)
        if teacher is not None and teacher.is_learner:
            raise ValueError("SelfPlay.teacher requires a published raw or EMA policy")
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
