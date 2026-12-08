"""Store proof-backed positions and bind scoring to their admitted identities."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
import json
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, NonNegativeInt, PositiveInt, model_validator

from manabot.infra.files import atomic_json, exclusive_file_lock
from manabot.infra.identity import SHA256_PATTERN, StrictModel, canonical_sha256
from manabot.tactics.ladder import RANDOM_CEILING, Band, Ladder
from manabot.tactics.play import deck_issues
from manabot.tactics.position import Position, Subset, read_position
from manabot.tactics.score import RANDOM_TRIALS
from manabot.tactics.validation import Validation, review
import managym

SUITE_ROOT = Path(__file__).resolve().parent
INDEX_NAME = "admitted.json"


class Admission(StrictModel):
    """One position's accepted evidence, including its proof node budget."""

    digest: Annotated[str, Field(pattern=SHA256_PATTERN)]
    band: Band
    seed: NonNegativeInt
    nodes: PositiveInt
    ladder: Ladder

    @model_validator(mode="after")
    def check_evidence(self) -> Self:
        ladder = self.ladder
        if (
            ladder.random.trials != RANDOM_TRIALS
            or ladder.random.rate > RANDOM_CEILING
            or ladder.heuristic.trials != 1
            or ladder.band != self.band
        ):
            raise ValueError("admission requires complete accepted validation evidence")
        return self


class AdmissionIndex(StrictModel):
    version: Literal[3] = 3
    positions: dict[str, Admission] = Field(default_factory=dict)
    tla_launch: tuple[str, ...] = ()

    @model_validator(mode="after")
    def check_launch(self) -> Self:
        if len(set(self.tla_launch)) != len(self.tla_launch):
            raise ValueError("the TLA launch roster repeats a position")
        if missing := set(self.tla_launch).difference(self.positions):
            raise ValueError(
                f"TLA launch positions lack admissions: {', '.join(sorted(missing))}"
            )
        return self


@dataclass(frozen=True)
class SuitePosition:
    position: Position
    admission: Admission


@dataclass(frozen=True)
class Suite:
    identity: str
    positions: tuple[SuitePosition, ...]
    subset: Subset


def position_files(root: Path) -> list[Path]:
    return sorted((root / "positions").glob("*/*.json"))


def require_position_path(root: Path, path: Path, position: Position) -> None:
    expected = root / "positions" / f"{position.key}.json"
    if path.resolve() != expected.resolve():
        raise ValueError(f"{position.key} belongs at {expected}")


@cache
def _definition_digests() -> dict[str, dict[str, str]]:
    definitions = json.loads(managym.card_definitions_json())
    rows = managym.content_pool(managym.WORLD_SETUP)["definitions"]
    back_faces = {
        row["registry_name"]: definitions[row["card_def_id"]]
        for row in rows
        if row.get("kind") == "back_face"
    }
    by_reference: dict[str, dict[str, str]] = defaultdict(dict)
    for row in rows:
        definition = definitions[row["card_def_id"]]
        name = row["registry_name"]
        key = row["key"] or name
        back_face = definition.get("back_face")
        digest = canonical_sha256(
            [definition, back_faces[back_face]] if back_face else [definition]
        )
        by_reference[name][key] = digest
        by_reference[key][key] = digest
    return by_reference


def position_digest(position: Position) -> str:
    """Bind the position to both decks and the extra definitions it names."""
    record = position.model_dump(mode="json")
    if position.villain_hidden_cards is None:
        del record["villain_hidden_cards"]
    for side in ("hero", "villain"):
        seat = record["setup"][side]
        for key in ("graveyard", "exile", "tokens"):
            if not seat[key]:
                del seat[key]
        for perm in seat["battlefield"]:
            if perm["ready"] is True:
                del perm["ready"]
            if perm["controller"] is None:
                del perm["controller"]
            if perm["attached_to"] is None:
                del perm["attached_to"]
    references = set(position.decks.hero) | set(position.decks.villain)
    references.update(
        token.key
        for seat in (position.setup.hero, position.setup.villain)
        for token in seat.tokens
    )
    lines = (
        record["prelude"],
        record["win"],
        *record["allow_prefixes"],
        *record["traps"],
    )
    references.update(
        choice[field]
        for line in lines
        for choice in line
        for field in ("card", "attacker")
        if choice.get(field) is not None
    )
    catalog = _definition_digests()
    definitions = {
        key: digest
        for reference in references
        for key, digest in catalog.get(reference, {}).items()
    }
    return canonical_sha256({"position": record, "definitions": definitions})


def read_index(path: Path) -> AdmissionIndex:
    return AdmissionIndex.model_validate_json(path.read_bytes())


def make_admission(position: Position, validation: Validation) -> Admission:
    ladder = validation.ladder
    proof = validation.proof
    if ladder is None or proof is None or review(validation).decision != "accept":
        raise ValueError(f"{position.key} has no complete accepted validation")
    return Admission(
        digest=position_digest(position),
        band=ladder.band,
        ladder=ladder,
        seed=proof.seed,
        nodes=proof.nodes,
    )


def record_admissions(root: Path, accepted: Mapping[Path, Admission]) -> None:
    path = root / INDEX_NAME
    with exclusive_file_lock(path.with_suffix(".lock")):
        index = read_index(path) if path.exists() else AdmissionIndex()
        positions = dict(index.positions)
        for source, admission in accepted.items():
            position = read_position(source)
            require_position_path(root, source, position)
            if position_digest(position) != admission.digest:
                raise ValueError(f"{position.key} changed during validation")
            positions[position.key] = admission
        atomic_json(
            path,
            AdmissionIndex(positions=positions, tla_launch=index.tla_launch).model_dump(
                mode="json"
            ),
        )


def load_suite(root: Path, subset: Subset = "all") -> Suite:
    index = read_index(root / INDEX_NAME)
    remaining = dict(index.positions)
    launch = set(index.tla_launch)
    entries: list[SuitePosition] = []
    for path in position_files(root):
        position = read_position(path)
        require_position_path(root, path, position)
        admission = remaining.pop(position.key, None)
        if admission is None:
            raise ValueError(f"{position.key} is missing from {INDEX_NAME}")
        if admission.digest != position_digest(position):
            raise ValueError(f"{position.key} has a stale admission digest")
        tla = not deck_issues(position, tla=True)
        if position.key in launch and not tla:
            raise ValueError(
                f"TLA launch position {position.key} has an ineligible deck"
            )
        if (
            subset == "all"
            or (subset == "tla" and tla)
            or (subset == "tla-launch" and position.key in launch)
        ):
            entries.append(SuitePosition(position, admission))
    if remaining:
        raise ValueError(
            f"admissions have no position file: {', '.join(sorted(remaining))}"
        )
    if not entries:
        raise ValueError(
            f"the tactics suite has no admitted positions for subset {subset}"
        )
    identity = canonical_sha256(
        {entry.position.key: entry.admission.digest for entry in entries}
    )
    return Suite(identity, tuple(entries), subset)
