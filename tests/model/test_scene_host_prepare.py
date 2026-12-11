"""Compare the Rust Scene boundaries with the NumPy preparer."""

from dataclasses import fields, is_dataclass, replace

import numpy as np
import pytest

from manabot.policy.readings import Reading
from manabot.scene import input as scene_input
from manabot.scene.config import Encoder
from manabot.scene.rows import PackedScenes, SceneRows
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choose
from manabot.verify.text_observation import keep_opening_hands, priority_root
import managym
from managym._managym import _scene
from tests.fixtures.scene_nodes import reordered_opt_rows, replace_packed, resolve, word
from tests.model import scene_reference

ENCODERS: tuple[Encoder, ...] = ("gru", "separate-gru", "transformer")
MIDGAME_DECKS = {
    "tla": {
        "Plains": 40,
        **dict.fromkeys(
            (
                "Glider Staff",
                "Avatar Enthusiasts",
                "Air Nomad Legacy",
                "Glider Kids",
                "Momo, Friendly Flier",
            ),
            4,
        ),
    },
    "fdn": {
        "Mountain": 40,
        **dict.fromkeys(
            (
                "Fishing Pole",
                "Quick-Draw Katana",
                "Goblin Boarders",
                "Goblin Surprise",
                "Dropkick Bomber",
            ),
            4,
        ),
    },
}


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


def midgame_rows(set_name: str, card_frames: bool) -> SceneRows:
    """Retain 128 consecutive native decisions from turn five onward."""
    action = managym.ActionEnum
    priorities = (
        action.PRIORITY_PLAY_LAND,
        action.PRIORITY_CAST_SPELL,
        action.PRIORITY_ACTIVATE_ABILITY,
        action.PAY_COST,
        action.PRIORITY_PASS_PRIORITY,
        action.DECLINE_CHOICE,
    )
    env = managym.Env(seed=23, skip_trivial=False)
    observation, _ = env.reset(
        managym.GameSetup(
            [
                managym.PlayerConfig(seat, MIDGAME_DECKS[set_name])
                for seat in ("p0", "p1")
            ]
        )
    )
    observation = keep_opening_hands(env, observation)
    scenes = []
    stack_kinds = set()
    activated_turn = -1
    for _ in range(256):
        turn = observation.turn.turn_number
        if turn >= 5:
            scenes.append(_scene(env, card_frames=card_frames))
            stack_kinds.update(int(item.kind) for item in observation.stack_objects)
            if len(scenes) == 128:
                break

        actions = observation.action_space.actions
        # Play lands and spells promptly, then drive a non-mana ability once
        # per turn so repeatable equip offers leave room for later decisions.
        slot = next(
            (
                i
                for kind in priorities
                for i, offer in enumerate(actions)
                if offer.action_type == kind
                and (
                    kind != action.PRIORITY_ACTIVATE_ABILITY
                    or (not offer.is_mana_ability and activated_turn != turn)
                )
            ),
            None,
        )
        if slot is None:
            slot = next(
                (
                    i
                    for i, offer in enumerate(actions)
                    if offer.action_type
                    in (action.DECLARE_ATTACKER, action.DECLARE_BLOCKER)
                    and offer.declared is False
                ),
                0,
            )
        if actions[slot].action_type == action.PRIORITY_ACTIVATE_ABILITY:
            activated_turn = turn
        observation, _, terminated, truncated, _ = env.step(slot)
        assert not (terminated or truncated)
    assert len(scenes) == 128
    assert {
        int(managym.StackObjectKindEnum.SPELL),
        int(managym.StackObjectKindEnum.ACTIVATED_ABILITY),
    } <= stack_kinds
    packed = PackedScenes.from_scenes(scenes)
    attached = word("variant", "Edge::Attached")
    assert np.any(
        (packed.edges["kind"] == attached[0]) & (packed.edges["value"] == attached[1])
    )
    if set_name == "fdn":
        assert np.any(packed.tokens[:, 0] == TOKEN_KINDS["definition_ref"])
    return SceneRows(tuple(packed.row(i) for i in range(len(scenes))), 64)


@pytest.fixture(scope="module", params=[False, True], ids=["objects", "card-frames"])
def midgames(request: pytest.FixtureRequest) -> tuple[SceneRows, SceneRows, SceneRows]:
    card_frames = request.param
    env = priority_root(("Sorcerous Spyglass",), ("Plains", "Plains"))
    choose(env, "Sorcerous Spyglass")
    resolve(env)
    wide = SceneRows.from_scene(_scene(env, card_frames=card_frames), 64)
    if wide.scenes[0].action_count < 32:
        # Just past a power of 64 card names, the root naming prompt is a few
        # groups; the group below it is wide again.
        env.step(0)
        wide = SceneRows.from_scene(_scene(env, card_frames=card_frames), 64)
    assert wide.scenes[0].action_count >= 32
    return midgame_rows("tla", card_frames), midgame_rows("fdn", card_frames), wide


@pytest.mark.parametrize("encoder", ENCODERS)
@pytest.mark.parametrize("prepare_cards", [False, True], ids=["inference", "learner"])
def test_midgame_batch_matches_reference(
    midgames: tuple[SceneRows, SceneRows, SceneRows],
    encoder: Encoder,
    prepare_cards: bool,
) -> None:
    tla, fdn, wide = midgames
    vocabulary = scene_input.program_vocabulary(tla.scenes[0].card_frames)
    retained = SceneRows.concatenate(midgames)
    rng = np.random.default_rng(23)
    mixed = retained.select(
        rng.permutation([*range(len(retained)), 0, len(tla), len(retained) - 1])
    )
    expected_arrays = (
        (48 if prepare_cards else 37)
        if encoder == "transformer"
        else (44 if prepare_cards else 35)
    )
    for rows in (tla.select(slice(1, -1)), fdn.select(slice(1, -1)), mixed):
        actual = scene_input.prepare_rows(
            rows, vocabulary, encoder=encoder, prepare_cards=prepare_cards
        )
        expected = scene_reference.prepare_rows(
            rows, vocabulary, encoder=encoder, prepare_cards=prepare_cards
        )
        assert assert_prepared_equal(actual, expected) == expected_arrays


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


def test_prepared_arrays_share_aligned_slabs() -> None:
    rows = reordered_opt_rows().select(slice(0, 3))
    vocabulary = scene_input.program_vocabulary()
    prepared = scene_input.prepare_rows(rows, vocabulary, encoder="transformer")
    assert prepared.graph.node_count.base is prepared.programs.numbers.base
    assert prepared.graph.node_kind.base is prepared.offer_slots.base
    assert prepared.graph.edge_offered.base is prepared.legal.base
    assert prepared.graph.node_count.ctypes.data % 64 == 0


@pytest.mark.parametrize("card_frames", [False, True])
@pytest.mark.parametrize("encoder", ENCODERS)
def test_scalar_and_card_entry_points_match_reference(
    card_frames: bool, encoder: Encoder
) -> None:
    rows = reordered_opt_rows(card_frames=card_frames)
    vocabulary = scene_input.program_vocabulary(card_frames)
    scene = _scene(priority_root(("Opt",), ("Island",)), card_frames=card_frames)
    mixed = [rows.scenes[0], scene, rows.scenes[1], rows.scenes[0]]
    scalar = scene_input.prepare(mixed, vocabulary, np.asarray, encoder=encoder)
    assert_prepared_equal(
        scalar, scene_reference.prepare(mixed, vocabulary, np.asarray, encoder=encoder)
    )
    definitions = scalar[0].programs.card_definitions
    requested = (*reversed(definitions), definitions[0])
    assert_prepared_equal(
        scene_input.prepare_card_batch(
            requested, vocabulary.catalog, np.asarray, encoder
        ),
        scene_reference.prepare_card_batch(
            requested, vocabulary.catalog, np.asarray, encoder
        ),
    )


def test_recursive_spans_and_large_signed_readings_match_reference() -> None:
    base = scene_input.program_vocabulary()
    rules = base.catalog.card_rules
    left, right = len(rules), len(rules) + 1
    definition, integer = (TOKEN_KINDS[name] for name in ("definition_ref", "integer"))
    children = (
        (((integer, 256), (definition, right)),),
        (((integer, -511), (definition, left)),),
    )
    catalog = replace(base.catalog, card_rules=(*rules, *children))
    vocabulary = replace(base, catalog=catalog)

    scene = _scene(priority_root(("Opt",), ("Island",)))
    packed = PackedScenes.from_scenes([scene])
    edges = packed.edges.copy()
    span = edges[np.flatnonzero(edges["program"] >= 0)[0]]
    program = np.flatnonzero(np.diff(packed.program_offsets) >= 3)[0]
    span["program"], span["start"], span["end"] = program, 1, 2
    tokens = packed.tokens.copy()
    start = packed.program_offsets[program] + 1
    tokens[start : start + 2] = ((definition, left), (integer, -(2**31)))
    nodes = packed.nodes.copy()
    nodes["definition"][nodes["definition"] >= 0] = left
    player, _ = vocabulary.viewer_column
    log_column = vocabulary.columns[player].index(Reading.LOG)
    players = nodes[(nodes["kind"] == player[0]) & (nodes["value"] == player[1])]
    values = packed.values.copy()
    values[players["value_start"] + log_column] = (2**31 - 1, -256)
    packed = replace_packed(
        packed, tokens=tokens, nodes=nodes, values=values, edges=edges
    )
    rows = SceneRows((packed.row(0),), 64)

    actual = scene_input.prepare_rows(rows, vocabulary, encoder="transformer")
    expected = scene_reference.prepare_rows(rows, vocabulary, encoder="transformer")
    assert assert_prepared_equal(actual, expected) == 48
    assert (
        catalog.card_bank[left:]
        == scene_reference.reference_catalog(catalog).card_bank[left:]
    )
    assert catalog.words[(definition, 0)] in actual.programs.words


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
