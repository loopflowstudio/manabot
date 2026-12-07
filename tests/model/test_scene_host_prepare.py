"""Compare the Rust Scene boundaries with the NumPy preparer."""

from dataclasses import fields, is_dataclass

import numpy as np
import pytest

from manabot.scene import input as scene_input
from manabot.scene.rows import PackedScenes, SceneRows
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.text_observation import priority_root
from managym._managym import _scene
from tests.fixtures.scene_nodes import reordered_opt_rows, replace_packed
from tests.model import scene_reference


def assert_prepared_equal(actual: object, expected: object, path: str = "input") -> int:
    """Compare metadata and every array's dtype, shape and bytes."""
    assert type(actual) is type(expected), path
    if isinstance(expected, np.ndarray):
        assert actual.dtype == expected.dtype, path
        assert actual.shape == expected.shape, path
        assert actual.tobytes() == expected.tobytes(), path
        return 1
    if is_dataclass(expected):
        return sum(
            assert_prepared_equal(
                getattr(actual, field.name),
                getattr(expected, field.name),
                f"{path}.{field.name}",
            )
            for field in fields(expected)
        )
    if isinstance(expected, (tuple, list)):
        return sum(
            assert_prepared_equal(left, right, f"{path}[{index}]")
            for index, (left, right) in enumerate(zip(actual, expected, strict=True))
        )
    assert actual == expected, path
    return 0


def test_packed_table_view_outlives_its_handle() -> None:
    scene = _scene(priority_root(("Opt",), ("Island",)))
    packed = PackedScenes.from_scenes([scene])
    tables = packed.handle.tables()
    restored = PackedScenes.from_tables(tables)
    view = restored.nodes
    del restored, packed
    assert not view.flags.writeable
    assert view.tobytes() == tables["nodes"]
    with pytest.raises(ValueError, match="invalid Scene nodes table length"):
        PackedScenes.from_tables(tables | {"nodes": tables["nodes"][:-1]})


def test_batch_scalar_and_card_entry_points_match_reference() -> None:
    rows = reordered_opt_rows().select(slice(0, 3))
    vocabulary = scene_input.program_vocabulary()
    encoder = "transformer"
    prepared = scene_input.prepare_rows(rows, vocabulary, encoder=encoder)
    reference = scene_reference.prepare_rows(rows, vocabulary, encoder=encoder)
    assert assert_prepared_equal(prepared, reference) == 48
    assert prepared.graph.node_count.base is prepared.programs.numbers.base
    assert prepared.graph.node_kind.base is prepared.offer_slots.base
    assert prepared.graph.edge_offered.base is prepared.legal.base
    assert prepared.graph.node_count.ctypes.data % 64 == 0

    scene = _scene(priority_root(("Opt",), ("Island",)))
    mixed = [rows.scenes[0], scene, rows.scenes[1], rows.scenes[0]]
    assert_prepared_equal(
        scene_input.prepare(mixed, vocabulary, np.asarray, encoder=encoder),
        scene_reference.prepare(mixed, vocabulary, np.asarray, encoder=encoder),
    )
    definitions = prepared.programs.card_definitions
    requested = (*reversed(definitions), definitions[0])
    assert_prepared_equal(
        scene_input.prepare_card_batch(
            requested, vocabulary.catalog, np.asarray, encoder
        ),
        scene_reference.prepare_card_batch(
            requested, vocabulary.catalog, np.asarray, encoder
        ),
    )


@pytest.mark.parametrize(
    ("field", "edits", "message"),
    [
        ("edges", {"start": -1}, "Scene instruction outside its source text"),
        (
            "edges",
            {"label_kind": 65535, "label_value": 0},
            "unadmitted Scene program word (65535, 0)",
        ),
        (
            "edges",
            {"label_kind": TOKEN_KINDS["definition_ref"], "label_value": -1},
            "unadmitted Scene definition reference -1",
        ),
        (
            "nodes",
            {"kind": 65535},
            "Scene node kind is absent from the vocabulary layout",
        ),
        (
            "scenes",
            {"flags": 1},
            "Scene rows and vocabulary have different card frame layouts",
        ),
    ],
)
def test_selected_row_rejection_matches_reference(
    field: str, edits: dict[str, int], message: str
) -> None:
    scene = _scene(priority_root(("Opt",), ("Island",)))
    packed = PackedScenes.from_scenes([scene])
    table = getattr(packed, field).copy()
    index = np.flatnonzero(table["program"] >= 0)[0] if field == "edges" else 0
    for column, value in edits.items():
        table[column][index] = value
    edited = replace_packed(packed, **{field: table})
    rows = SceneRows((packed.row(0), edited.row(0)), 64)
    vocabulary = scene_input.program_vocabulary()
    for prepare in (scene_input.prepare_rows, scene_reference.prepare_rows):
        with pytest.raises(ValueError) as rejected:
            prepare(rows, vocabulary, encoder="transformer")
        assert str(rejected.value) == message


def test_empty_selection_and_action_support_match_reference() -> None:
    scene = _scene(priority_root(("Opt",), ("Island",)))
    vocabulary = scene_input.program_vocabulary()
    for prepare in (scene_input.prepare_rows, scene_reference.prepare_rows):
        with pytest.raises(IndexError, match="tuple index out of range"):
            prepare(SceneRows((), 64), vocabulary, encoder="transformer")
        with pytest.raises(
            ValueError, match="Scene offers exceed the admitted action support"
        ):
            prepare(SceneRows.from_scene(scene, 0), vocabulary, encoder="transformer")
