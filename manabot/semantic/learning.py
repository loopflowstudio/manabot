"""Card-rule token catalog bound to a running match's content.

The rules engine remains authoritative and is also the only source of card
programs: ``managym.catalog_tokens`` walks each catalog definition (the same
``CardDefinition`` the engine runs) into typed tokens. This module binds that
catalog to a ContentPack manifest of the world's one catalog, so card-token
lookups index exactly the definitions the match runs.

Principal types: ``LearningSchema`` (the checked-in schema the token kinds must
match) and ``BoundSemanticPack`` (a catalog bound to one manifest).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCHEMA_PATH = ROOT / "content/semantic/current/learning_schema.json"
SCHEMA_VERSION = 10

# Labels accepted on read for a policy's semantic vocabulary
# (``ModelConfig.world``). There is one vocabulary, the world's catalog, and
# every label binds it; fresh recipes write ``"world"``. The authored setup
# names are kept byte-for-byte because frozen recipes, regimes, checkpoints and
# architecture receipts record them. The set never grows.
FROZEN_VOCABULARY_LABELS = frozenset(
    {
        "world",
        "tla-baseline-v1",
        "ur-lessons-vs-gw-allies",
        "elemental-combat-v1",
        "elemental-sacrifice-v1",
        "elemental-temur-v1",
        "elemental-world-v2",
        "elemental-world-v1",
        "mtg122-complexity-v1",
    }
)

# Token kinds as numbered by the engine (``cards::tokens::TokenKind``).
TOKEN_KINDS = {
    "padding": 0,
    "structure": 1,
    "field": 2,
    "variant": 3,
    "integer": 4,
    "boolean": 5,
    "text": 6,
    "definition_ref": 7,
    "null": 8,
    "program_kind": 9,
}

# Program spans as numbered by the engine (``cards::tokens::ProgramKind``).
PROGRAM_KINDS = {
    "triggered": 1,
    "mana": 2,
    "triggered_mana": 3,
    "activated": 4,
    "spell": 5,
}


def canonical_json(value: Any) -> str:
    """Sorted keys, no whitespace, UTF-8 without ASCII escaping."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def token_value(name: str) -> int:
    """The engine's stable token value for a Rust name or printed category."""
    import managym  # Native only on this path.

    return int(managym.catalog_token_value(name))


class SemanticProjectionError(ValueError):
    """Base error for invalid semantic inputs or incompatible artifacts."""


class UnknownSchemaError(SemanticProjectionError):
    """A schema version is not supported."""


class ContentPackBindingError(SemanticProjectionError):
    """The catalog cannot bind exactly to a ContentPack manifest."""


class UnadmittedDefinitionError(SemanticProjectionError):
    """A visible runtime definition is absent from the catalog."""


def _mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SemanticProjectionError(f"{context}: expected object")
    return value


def _sequence(value: Any, context: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise SemanticProjectionError(f"{context}: expected array")
    return value


def _integer(value: Any, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SemanticProjectionError(f"{context}: expected integer")
    return value


def _string(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value:
        raise SemanticProjectionError(f"{context}: expected non-empty string")
    return value


def _hash_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SemanticProjectionError(f"{path}: invalid JSON: {error}") from error
    return dict(_mapping(value, str(path)))


def _validate_id_map(
    value: Any, context: str, *, allow_zero: bool = False
) -> dict[str, int]:
    out = {
        _string(key, f"{context}.key"): _integer(item, f"{context}.{key}")
        for key, item in _mapping(value, context).items()
    }
    minimum = 0 if allow_zero else 1
    if any(item < minimum for item in out.values()):
        raise SemanticProjectionError(f"{context}: IDs must be >= {minimum}")
    if len(set(out.values())) != len(out):
        raise SemanticProjectionError(f"{context}: duplicate numeric IDs")
    return out


@dataclass(frozen=True)
class LearningSchema:
    raw: dict[str, Any]
    schema_hash: str
    token_kinds: dict[str, int]
    program_kinds: dict[str, int]

    @classmethod
    def load(cls, path: str | Path = DEFAULT_SCHEMA_PATH) -> "LearningSchema":
        raw = _load_json(Path(path))
        version = _integer(raw.get("schema_version"), "learning_schema.schema_version")
        if version != SCHEMA_VERSION:
            raise UnknownSchemaError(
                f"learning_schema.schema_version: expected {SCHEMA_VERSION}, got {version}"
            )
        layout = _integer(
            raw.get("array_layout_version"), "learning_schema.array_layout_version"
        )
        if layout != 1:
            raise UnknownSchemaError(
                f"learning_schema.array_layout_version: expected 1, got {layout}"
            )
        token_kinds = _validate_id_map(
            raw.get("token_kinds"), "learning_schema.token_kinds", allow_zero=True
        )
        if token_kinds != TOKEN_KINDS:
            raise SemanticProjectionError(
                "learning_schema.token_kinds disagrees with the engine's TokenKind"
            )
        program_kinds = _validate_id_map(
            raw.get("program_kinds"), "learning_schema.program_kinds"
        )
        if program_kinds != PROGRAM_KINDS:
            raise SemanticProjectionError(
                "learning_schema.program_kinds disagrees with the engine's ProgramKind"
            )
        expected_dtypes = {
            "boolean_mask": "bool",
            "index": "int32",
            "token_kind": "uint16",
            "token_value": "int32",
        }
        if raw.get("dtypes") != expected_dtypes:
            raise SemanticProjectionError(
                f"learning_schema.dtypes: expected {expected_dtypes!r}"
            )
        return cls(
            raw=raw,
            schema_hash=_hash_json(raw),
            token_kinds=token_kinds,
            program_kinds=program_kinds,
        )


@dataclass(frozen=True)
class SemanticCatalog:
    token_kind: np.ndarray
    token_value: np.ndarray
    definition_offsets: np.ndarray
    program_offsets: np.ndarray
    definition_program_offsets: np.ndarray
    definition_program_rows: np.ndarray
    definition_ref_source_tokens: np.ndarray
    definition_ref_target_rows: np.ndarray

    @property
    def nbytes(self) -> int:
        return sum(
            int(value.nbytes)
            for value in (
                self.token_kind,
                self.token_value,
                self.definition_offsets,
                self.program_offsets,
                self.definition_program_offsets,
                self.definition_program_rows,
                self.definition_ref_source_tokens,
                self.definition_ref_target_rows,
            )
        )

    @classmethod
    def from_native(cls, raw: Mapping[str, Any]) -> "SemanticCatalog":
        """Read the arrays ``managym.catalog_tokens`` returns."""

        def array(name: str, dtype: type) -> np.ndarray:
            value = np.asarray(_sequence(raw.get(name), name), dtype=dtype)
            value.setflags(write=False)
            return value

        return cls(
            token_kind=array("token_kind", np.uint16),
            token_value=array("token_value", np.int32),
            definition_offsets=array("definition_offsets", np.int32),
            program_offsets=array("program_offsets", np.int32),
            definition_program_offsets=array("definition_program_offsets", np.int32),
            definition_program_rows=array("definition_program_rows", np.int32),
            definition_ref_source_tokens=array(
                "definition_ref_source_tokens", np.int32
            ),
            definition_ref_target_rows=array("definition_ref_target_rows", np.int32),
        )

    @property
    def definitions(self) -> int:
        return len(self.definition_offsets) - 1

    @property
    def programs(self) -> int:
        return len(self.program_offsets) - 1


@dataclass(frozen=True)
class BoundSemanticPack:
    schema: LearningSchema
    content_pack_schema_version: int
    content_pack_hash: str
    binding_hash: str
    semantic_pack_hash: str
    definition_row_by_card_def_id: dict[int, int]
    catalog: SemanticCatalog
    # Diagnostics only: catalog rows' printed names, never tokens.
    registry_names: tuple[str, ...]

    @classmethod
    def bind(
        cls,
        manifest: Mapping[str, Any],
        *,
        schema_path: str | Path | None = None,
    ) -> "BoundSemanticPack":
        """Bind the engine's catalog to a manifest of it.

        The catalog's content digest must equal the manifest's, so the tokens
        describe exactly the definitions the match runs. Manifest IDs join
        catalog rows by definition identity (key, else printed name), so rows
        never depend on ID allocation.
        """

        import managym  # Native only on this path; historical readers stay pure.

        manifest = _mapping(manifest, "content_pack_manifest")
        # Retained default-pack manifests carry `pack_key: None`; an authored
        # pack named its own smaller catalog, which no longer exists.
        if manifest.get("pack_key") is not None:
            raise ContentPackBindingError(
                f"authored content pack {manifest['pack_key']!r} is retired"
            )
        schema = LearningSchema.load(schema_path or DEFAULT_SCHEMA_PATH)
        raw = _mapping(managym.catalog_tokens(), "catalog_tokens")
        pack_schema = _integer(
            manifest.get("schema_version"), "content_pack_manifest.schema_version"
        )
        pack_hash = _string(
            manifest.get("content_digest"), "content_pack_manifest.content_digest"
        )
        if raw.get("content_digest") != pack_hash:
            raise ContentPackBindingError("learning catalog differs from the live pack")
        catalog = SemanticCatalog.from_native(raw)

        # A definition is identified by its key, or by its printed name when
        # it has none (a back face or rules fixture). Two tokens may print one
        # name, and a token may print a card's, so names alone do not bind.
        names = tuple(
            _string(name, "catalog_tokens.registry_names[]")
            for name in _sequence(
                raw.get("registry_names"), "catalog_tokens.registry_names"
            )
        )
        keys = _sequence(raw.get("keys"), "catalog_tokens.keys")
        if len(keys) != len(names):
            raise ContentPackBindingError("catalog keys and names differ in length")
        row_by_identity: dict[str, int] = {}
        for row, (key, name) in enumerate(zip(keys, names, strict=True)):
            identity = name if key is None else _string(key, "catalog_tokens.keys[]")
            if identity in row_by_identity:
                raise ContentPackBindingError(
                    f"duplicate catalog definition {identity!r}"
                )
            row_by_identity[identity] = row

        rows_by_id: dict[int, int] = {}
        for index, raw_definition in enumerate(
            _sequence(manifest.get("definitions"), "content_pack_manifest.definitions")
        ):
            field = f"content_pack_manifest.definitions[{index}]"
            definition = _mapping(raw_definition, field)
            card_def_id = _integer(
                definition.get("card_def_id"), f"{field}.card_def_id"
            )
            key = definition.get("key")
            identity = (
                _string(definition.get("registry_name"), f"{field}.registry_name")
                if key is None
                else _string(key, f"{field}.key")
            )
            if card_def_id in rows_by_id:
                raise ContentPackBindingError(f"duplicate CardDefId {card_def_id}")
            row = row_by_identity.get(identity)
            if row is None:
                raise ContentPackBindingError(
                    f"manifest definition {identity!r} does not bind"
                )
            if row in rows_by_id.values():
                raise ContentPackBindingError(
                    f"duplicate ContentPack definition {identity!r}"
                )
            rows_by_id[card_def_id] = row
        if len(rows_by_id) != catalog.definitions:
            raise ContentPackBindingError("catalog definitions do not all bind")

        binding_hash = _hash_json(
            [
                {"card_def_id": card_def_id, "definition_row": row}
                for card_def_id, row in sorted(rows_by_id.items())
            ]
        )
        semantic_pack_hash = _hash_json(
            {
                "content_pack_hash": pack_hash,
                "content_pack_schema_version": pack_schema,
                "learning_schema_hash": schema.schema_hash,
            }
        )
        return cls(
            schema=schema,
            content_pack_schema_version=pack_schema,
            content_pack_hash=pack_hash,
            binding_hash=binding_hash,
            semantic_pack_hash=semantic_pack_hash,
            definition_row_by_card_def_id=rows_by_id,
            catalog=catalog,
            registry_names=names,
        )

    @classmethod
    def from_env(
        cls,
        env: Any,
        *,
        schema_path: str | Path | None = None,
    ) -> "BoundSemanticPack":
        try:
            manifest = env.content_pack_manifest()
        except AttributeError as error:
            raise ContentPackBindingError(
                "environment does not expose content_pack_manifest()"
            ) from error
        return cls.bind(manifest, schema_path=schema_path)

    @property
    def definition_count(self) -> int:
        return self.catalog.definitions

    def definition_row(self, card_def_id: int) -> int:
        """Return the catalog row for one runtime definition."""

        try:
            return self.definition_row_by_card_def_id[card_def_id]
        except KeyError as error:
            raise UnadmittedDefinitionError(
                f"visible CardDefId {card_def_id} is absent from the learning catalog"
            ) from error

    def program_rows(self, definition_row: int) -> tuple[int, ...]:
        """Return the program rows owned by one definition."""

        if not 0 <= definition_row < self.catalog.definitions:
            raise SemanticProjectionError(
                f"definition row {definition_row} is outside the semantic catalog"
            )
        start = int(self.catalog.definition_program_offsets[definition_row])
        stop = int(self.catalog.definition_program_offsets[definition_row + 1])
        return tuple(
            int(row) for row in self.catalog.definition_program_rows[start:stop]
        )
