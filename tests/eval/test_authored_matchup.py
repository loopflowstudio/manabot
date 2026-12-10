"""The shared arena executes and replays explicitly named authored deck roles."""

from pathlib import Path

import pytest

from manabot.env.match import Match
from manabot.env.observation import ObservationSpace
from manabot.infra.config import MatchConfig
from manabot.infra.identity import canonical_sha256
from manabot.sim.matchup import AuthoredMatchup
from managym import Env, authored_deck_setup
from tests.fixtures.observation_rows import observation_arrays

ROOT = Path(__file__).resolve().parents[2]


def roster() -> AuthoredMatchup:
    return AuthoredMatchup(
        pack_key="tla-jeong-increment-v1",
        role_a="ur_lessons",
        role_b="gw_allies_jeong",
    )


def test_authored_matrix_has_four_roles_and_exact_native_selection() -> None:
    matrix = roster()
    assert [matrix.decks(i) for i in range(0, 8, 2)] == [
        (matrix.role_a, matrix.role_b),
        (matrix.role_b, matrix.role_a),
        (matrix.role_a, matrix.role_a),
        (matrix.role_b, matrix.role_b),
    ]
    for leg in range(8):
        assert matrix.match(leg).world is None
    with pytest.raises(ValueError, match="distinct"):
        AuthoredMatchup(pack_key="anything", role_a="same", role_b="same")
    with pytest.raises(ValueError, match="between"):
        matrix.decks(8)


def test_open_authored_matrix_preserves_serialized_identities() -> None:
    matrix = roster()
    original = {
        "pack_key": matrix.pack_key,
        "role_a": matrix.role_a,
        "role_b": matrix.role_b,
    }
    assert matrix.model_dump() == original
    assert matrix.content_suite == (f"w17-authored-matrix-{canonical_sha256(original)}")
    explicit = AuthoredMatchup(**original, decklists="open")
    assert explicit.model_dump_json() == matrix.model_dump_json()
    for leg in range(8):
        first, second = (
            authored_deck_setup(matrix.pack_key, role) for role in matrix.decks(leg)
        )
        original_match = MatchConfig(
            hero="arena-seat-0",
            villain="arena-seat-1",
            hero_deck=first.decklist,
            villain_deck=second.decklist,
            hero_sideboard=first.sideboard,
            villain_sideboard=second.sideboard,
        )
        assert matrix.match(leg).model_dump_json() == original_match.model_dump_json()


def test_closed_authored_matrix_hides_opponent_decklists_in_every_leg() -> None:
    opened = roster()
    closed = AuthoredMatchup(**opened.model_dump(), decklists="closed")
    assert closed.content_suite != opened.content_suite
    assert closed.model_dump()["decklists"] == "closed"
    assert AuthoredMatchup.model_validate_json(closed.model_dump_json()) == closed
    space = ObservationSpace()
    env = Env(seed=122501)
    for leg in range(8):
        assert closed.match(leg).decklists == "closed"
        env.reset(Match(closed.match(leg)).to_rust())
        for viewer in (0, 1):
            observation = env.observation_for_player(viewer)
            assert observation.decklists_closed
            rows = observation_arrays(space, observation)["decklists"]
            assert rows[0].any()
            assert not rows[1].any()
    with pytest.raises(ValueError):
        AuthoredMatchup.model_validate({**opened.model_dump(), "decklists": "mixed"})
