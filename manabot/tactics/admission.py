"""Store proof-backed positions and bind scoring to their admitted identities."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, NonNegativeInt, model_validator

from manabot.infra.files import atomic_json, exclusive_file_lock
from manabot.infra.identity import SHA256_PATTERN, StrictModel, canonical_sha256
from manabot.sim.heuristic import HEURISTIC_VERSION
from manabot.tactics.ladder import RANDOM_CEILING, RANDOM_TRIALS, Band, Ladder
from manabot.tactics.position import Position, read_position
from manabot.tactics.validation import DEAL_COUNT, Validation, review
import managym

SUITE_ROOT = Path(__file__).resolve().parent
INDEX_NAME = "admitted.json"


class ProvedDeal(StrictModel):
    seed: NonNegativeInt
    nodes: NonNegativeInt


class Admission(StrictModel):
    digest: Annotated[str, Field(pattern=SHA256_PATTERN)]
    band: Band
    deals: tuple[ProvedDeal, ...]
    ladder: Ladder

    @property
    def seeds(self) -> tuple[int, ...]:
        return tuple(deal.seed for deal in self.deals)

    @model_validator(mode="after")
    def check_evidence(self) -> Self:
        ladder = self.ladder
        seeds = self.seeds
        if (
            seeds != tuple(sorted(set(seeds)))
            or len(seeds) not in (1, DEAL_COUNT)
            or ladder.random.trials != RANDOM_TRIALS
            or ladder.random.rate > RANDOM_CEILING
            or ladder.heuristic.trials != len(seeds)
            or ladder.flat_mc.trials != len(seeds)
            or ladder.band != self.band
        ):
            raise ValueError("admission requires complete accepted validation evidence")
        return self


class AdmissionIndex(StrictModel):
    version: Literal[1] = 1
    positions: dict[str, Admission] = Field(default_factory=dict)


@dataclass(frozen=True)
class SuitePosition:
    position: Position
    admission: Admission


@dataclass(frozen=True)
class Suite:
    identity: str
    positions: tuple[SuitePosition, ...]


def position_files(root: Path) -> list[Path]:
    return sorted((root / "positions").glob("*/*.json"))


def require_position_path(root: Path, path: Path, position: Position) -> None:
    expected = root / "positions" / f"{position.key}.json"
    if path.resolve() != expected.resolve():
        raise ValueError(f"{position.key} belongs at {expected}")


def position_digest(position: Position) -> str:
    return canonical_sha256(
        {
            "position": position.model_dump(mode="json"),
            "card_digest": managym.world_identity()["card_digest"],
            "heuristic_version": HEURISTIC_VERSION,
        }
    )


def read_index(path: Path) -> AdmissionIndex:
    return AdmissionIndex.model_validate_json(path.read_bytes())


def make_admission(position: Position, validation: Validation) -> Admission:
    ladder = validation.ladder
    if ladder is None or review(validation).decision != "accept":
        raise ValueError(f"{position.key} has no complete accepted validation")
    return Admission(
        digest=position_digest(position),
        band=ladder.band,
        ladder=ladder,
        deals=tuple(
            ProvedDeal(seed=proof.seed, nodes=proof.nodes)
            for proof in validation.proofs
        ),
    )


def record_admissions(root: Path, accepted: Mapping[Path, SuitePosition]) -> None:
    path = root / INDEX_NAME
    with exclusive_file_lock(path.with_suffix(".lock")):
        index = read_index(path) if path.exists() else AdmissionIndex()
        positions = dict(index.positions)
        for source, entry in accepted.items():
            position = entry.position
            require_position_path(root, source, position)
            if position_digest(read_position(source)) != entry.admission.digest:
                raise ValueError(f"{position.key} changed during validation")
            positions[position.key] = entry.admission
        atomic_json(path, AdmissionIndex(positions=positions).model_dump(mode="json"))


def load_suite(root: Path) -> Suite:
    index = read_index(root / INDEX_NAME)
    entries: list[SuitePosition] = []
    position_keys: set[str] = set()
    for path in position_files(root):
        position = read_position(path)
        require_position_path(root, path, position)
        position_keys.add(position.key)
        admission = index.positions.get(position.key)
        if admission is None:
            raise ValueError(f"{position.key} is missing from {INDEX_NAME}")
        if admission.digest != position_digest(position):
            raise ValueError(f"{position.key} has a stale admission digest")
        entries.append(SuitePosition(position, admission))
    orphaned = sorted(index.positions.keys() - position_keys)
    if orphaned:
        raise ValueError(f"admissions have no position file: {', '.join(orphaned)}")
    if not entries:
        raise ValueError("the tactics suite has no admitted positions")
    identity = canonical_sha256(
        {entry.position.key: entry.admission.digest for entry in entries}
    )
    return Suite(identity, tuple(entries))
