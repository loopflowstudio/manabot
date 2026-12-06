"""The learning catalog binds the engine's own card tokens to live packs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from manabot.semantic.learning import (
    DEFAULT_SCHEMA_PATH,
    PROGRAM_KINDS,
    TOKEN_KINDS,
    BoundSemanticPack,
    ContentPackBindingError,
    LearningSchema,
    SemanticProjectionError,
    UnknownSchemaError,
    token_value,
)
import managym

POOL = "world"


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _manifest(*, reverse_ids: bool = False) -> dict:
    pool = managym.content_pool(POOL)
    rows = sorted(pool["definitions"], key=lambda row: row["card_def_id"])
    ids = [row["card_def_id"] for row in rows]
    if reverse_ids:
        ids.reverse()
    return {
        "schema_version": 1,
        "content_digest": pool["content_digest"],
        "definitions": [
            {
                "card_def_id": card_def_id,
                "key": row["key"],
                "registry_name": row["registry_name"],
            }
            for card_def_id, row in zip(ids, rows, strict=True)
        ],
    }


def _row(pack: BoundSemanticPack, name: str) -> int:
    pool = managym.content_pool(POOL)
    card_def_id = next(
        row["card_def_id"]
        for row in pool["definitions"]
        if row["registry_name"] == name
    )
    return pack.definition_row(card_def_id)


def _tokens(
    pack: BoundSemanticPack, offsets: np.ndarray, row: int
) -> list[tuple[int, int]]:
    start, end = int(offsets[row]), int(offsets[row + 1])
    return list(
        zip(
            pack.catalog.token_kind[start:end].tolist(),
            pack.catalog.token_value[start:end].tolist(),
            strict=True,
        )
    )


def _card_tokens(pack: BoundSemanticPack, row: int) -> list[tuple[int, int]]:
    tokens = _tokens(pack, pack.catalog.definition_offsets, row)
    for program in pack.program_rows(row):
        tokens += _tokens(pack, pack.catalog.program_offsets, program)
    return tokens


def _variant(name: str) -> tuple[int, int]:
    return (TOKEN_KINDS["variant"], token_value(name))


def test_catalog_is_deterministic_and_spans_every_definition() -> None:
    first = BoundSemanticPack.bind(_manifest())
    second = BoundSemanticPack.bind(_manifest())
    assert first.schema.raw == _json(DEFAULT_SCHEMA_PATH)
    for field in first.catalog.__dict__:
        assert (
            getattr(first.catalog, field).tobytes()
            == getattr(second.catalog, field).tobytes()
        )
    assert first.catalog.definitions == len(_manifest()["definitions"])
    assert first.catalog.definition_ref_source_tokens.size > 0
    assert first.catalog.definition_ref_source_tokens.size == (
        first.catalog.definition_ref_target_rows.size
    )
    present = set(first.catalog.token_kind.tolist())
    assert present == set(TOKEN_KINDS.values()) - {TOKEN_KINDS["padding"]}
    kinds = {
        int(first.catalog.token_value[int(offset)])
        for offset in first.catalog.program_offsets[:-1]
    }
    assert kinds <= set(PROGRAM_KINDS.values())
    for offset in first.catalog.program_offsets[:-1]:
        assert int(first.catalog.token_kind[int(offset)]) == TOKEN_KINDS["program_kind"]


def test_tokens_are_the_engine_definition_without_identity_or_printed_text() -> None:
    pack = BoundSemanticPack.bind(_manifest())
    values = set(pack.catalog.token_value.tolist())
    for row in managym.content_pool(POOL)["definitions"]:
        # Single-word names such as "Ally" are also printed subtypes.
        if " " in row["registry_name"]:
            assert token_value(row["registry_name"]) not in values
    for field in ("key", "scryfall_id", "name", "text_box"):
        assert (TOKEN_KINDS["field"], token_value(field)) not in set(
            zip(pack.catalog.token_kind.tolist(), values, strict=False)
        )
    bolt = _card_tokens(pack, _row(pack, "Igneous Inspiration"))
    assert _variant("Effect::DealDamage") in bolt
    assert (TOKEN_KINDS["structure"], token_value("TargetSpec")) in bolt
    assert (TOKEN_KINDS["field"], token_value("players")) in bolt
    objects = (TOKEN_KINDS["field"], token_value("objects"))
    assert bolt[bolt.index(objects) + 1] == (
        TOKEN_KINDS["structure"],
        token_value("ObjectClause"),
    )
    assert _variant("ZoneType::Battlefield") in bolt
    assert (TOKEN_KINDS["integer"], 3) in bolt


def test_same_effect_encodes_identically_across_cards() -> None:
    pack = BoundSemanticPack.bind(_manifest())
    draw = [
        _variant("Effect::DrawCards"),
        (TOKEN_KINDS["field"], token_value("count")),
    ]

    def has_draw(tokens: list[tuple[int, int]]) -> bool:
        return any(tokens[i : i + 2] == draw for i in range(len(tokens) - 1))

    drawing = [
        row for row in range(pack.definition_count) if has_draw(_card_tokens(pack, row))
    ]
    assert len(drawing) >= 2


def _references(
    pack: BoundSemanticPack, offsets: np.ndarray, row: int
) -> list[tuple[int, int]]:
    """(token offset, target definition row) for references inside one span."""
    start, end = int(offsets[row]), int(offsets[row + 1])
    return [
        (int(source), int(target))
        for source, target in zip(
            pack.catalog.definition_ref_source_tokens,
            pack.catalog.definition_ref_target_rows,
            strict=True,
        )
        if start <= source < end
    ]


def test_created_tokens_are_definition_references() -> None:
    pack = BoundSemanticPack.bind(_manifest())
    (program,) = pack.program_rows(_row(pack, "Invasion Reinforcements"))
    references = _references(pack, pack.catalog.program_offsets, program)
    assert [target for _, target in references] == [_row(pack, "Ally Token")]


def test_back_faces_are_characteristics_references() -> None:
    pack = BoundSemanticPack.bind(_manifest())
    front = _row(pack, "The Legend of Kuruk")
    references = _references(pack, pack.catalog.definition_offsets, front)
    assert [target for _, target in references] == [_row(pack, "Avatar Kuruk")]
    ((position, _),) = references
    assert int(pack.catalog.token_kind[position]) == TOKEN_KINDS["definition_ref"]


def test_tokens_sharing_a_printed_name_bind_to_their_own_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A definition binds by its key, so two tokens may print one name."""
    catalog = dict(managym.catalog_tokens())
    ally = catalog["keys"].index("token.ally")
    boulder = catalog["keys"].index("token.ballistic_boulder")
    names = list(catalog["registry_names"])
    names[boulder] = names[ally]
    catalog["registry_names"] = names
    monkeypatch.setattr(managym, "catalog_tokens", lambda: catalog)

    manifest = _manifest()
    ids = {row["key"]: row["card_def_id"] for row in manifest["definitions"]}
    for row in manifest["definitions"]:
        if row["key"] == "token.ballistic_boulder":
            row["registry_name"] = names[ally]

    pack = BoundSemanticPack.bind(manifest)
    assert pack.definition_row(ids["token.ally"]) == ally
    assert pack.definition_row(ids["token.ballistic_boulder"]) == boulder
    assert pack.binding_hash == BoundSemanticPack.bind(_manifest()).binding_hash


def test_semantic_pack_hash_is_independent_of_card_def_id_allocation():
    regular = BoundSemanticPack.bind(_manifest())
    permuted = BoundSemanticPack.bind(_manifest(reverse_ids=True))
    assert regular.semantic_pack_hash == permuted.semantic_pack_hash
    assert regular.binding_hash != permuted.binding_hash
    assert regular.catalog.token_kind.tobytes() == permuted.catalog.token_kind.tobytes()
    assert (
        regular.catalog.token_value.tobytes() == permuted.catalog.token_value.tobytes()
    )


def test_unknown_schema_and_content_binding_fail_closed(tmp_path: Path) -> None:
    schema = _json(DEFAULT_SCHEMA_PATH)
    schema["schema_version"] = 999
    bad_schema = tmp_path / "schema.json"
    bad_schema.write_text(json.dumps(schema), encoding="utf-8")
    with pytest.raises(UnknownSchemaError, match="got 999"):
        LearningSchema.load(bad_schema)

    schema = _json(DEFAULT_SCHEMA_PATH)
    schema["token_kinds"]["opcode"] = 10
    bad_kinds = tmp_path / "kinds.json"
    bad_kinds.write_text(json.dumps(schema), encoding="utf-8")
    with pytest.raises(SemanticProjectionError, match="TokenKind"):
        LearningSchema.load(bad_kinds)

    stale = {**_manifest(), "content_digest": "0" * 64}
    with pytest.raises(ContentPackBindingError, match="differs from the live pack"):
        BoundSemanticPack.bind(stale)

    missing = _manifest()
    missing["definitions"].pop()
    with pytest.raises(ContentPackBindingError, match="do not all bind"):
        BoundSemanticPack.bind(missing)

    unknown = _manifest()
    unknown["definitions"][0]["key"] = "lea.not_a_card"
    with pytest.raises(ContentPackBindingError, match="does not bind"):
        BoundSemanticPack.bind(unknown)

    duplicate = _manifest()
    duplicate["definitions"][1]["card_def_id"] = duplicate["definitions"][0][
        "card_def_id"
    ]
    with pytest.raises(ContentPackBindingError, match="duplicate CardDefId"):
        BoundSemanticPack.bind(duplicate)


def test_learning_schema_rejects_the_pre_sideboard_contract(tmp_path: Path) -> None:
    schema = _json(DEFAULT_SCHEMA_PATH)
    schema["schema_version"] = 1
    schema["object_roles"].pop("agent_sideboard")
    path = tmp_path / "old-schema.json"
    path.write_text(json.dumps(schema), encoding="utf-8")
    with pytest.raises(UnknownSchemaError, match="got 1"):
        LearningSchema.load(path)
