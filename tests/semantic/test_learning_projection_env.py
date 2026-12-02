from __future__ import annotations

import numpy as np
import pytest

from manabot.env.observation import ObservationSpace
from manabot.semantic.learning import BoundSemanticPack
from manabot.verify.text_observation import keep_opening_hands
import managym
from tests.fixtures.observation_rows import observation_arrays


def _engine() -> managym.Env:
    engine = managym.Env(seed=215, skip_trivial=True)
    obs, _ = engine.reset(
        [
            managym.authored_deck_setup("ur-lessons-vs-gw-allies", key)
            for key in ("gw_allies", "ur_lessons")
        ]
    )
    keep_opening_hands(engine, obs)
    return engine


def _projection_bytes(projection) -> tuple[bytes, ...]:
    return (
        projection.object_definition_rows.tobytes(),
        projection.object_roles.tobytes(),
        projection.object_slots.tobytes(),
        projection.opaque_identity_ids.tobytes(),
        projection.opaque_identity_valid.tobytes(),
    )


def test_exact_environment_manifest_binds_the_selected_matchup():
    absent = managym.Env(seed=1)
    with pytest.raises(managym.AgentError, match="before reset"):
        absent.content_pack_manifest()

    engine = _engine()
    manifest = engine.content_pack_manifest()
    pack = BoundSemanticPack.from_env(engine)

    assert manifest["schema_version"] == pack.content_pack_schema_version
    assert manifest["content_digest"] == pack.content_pack_hash
    assert "pack_key" not in manifest
    assert len(manifest["definitions"]) == pack.definition_count
    assert len(pack.definition_row_by_card_def_id) == pack.definition_count


def test_actual_viewer_projection_hides_determinized_private_cards_and_binds_references() -> (
    None
):
    engine = _engine()
    engine.scenario_clear_hand(0)
    engine.scenario_force_card_in_hand(0, "Invasion Reinforcements")
    visible = engine.scenario_refresh()
    pack = BoundSemanticPack.from_env(engine)

    projection = pack.project_observation(visible, identity_mode="semantic_only")
    assert not projection.opaque_identity_valid.any()
    assert (projection.opaque_identity_ids == -1).all()
    assert any(
        card.characteristics.name == "Invasion Reinforcements"
        for card in visible.agent_cards
    )
    assert all(
        card.characteristics.name != "Invasion Reinforcements"
        for card in visible.opponent_cards
    )

    rows = {
        row["registry_name"]: row["card_def_id"]
        for row in managym.content_pool("world")["definitions"]
    }
    (program_row,) = pack.program_rows(rows["Invasion Reinforcements"])
    ally_row = pack.definition_row(rows["Ally Token"])
    padded_catalog = pack.pad_catalog()
    targets = padded_catalog["definition_ref_target_rows"][program_row]
    mask = padded_catalog["definition_ref_mask"][program_row]
    assert targets[mask].tolist() == [ally_row]

    perspective = int(visible.agent.player_index)
    hidden_variants = []
    for seed in (215_001, 215_002):
        clone = engine.clone_env()
        clone.determinize(seed, perspective=perspective)
        hidden_obs = clone.scenario_refresh()
        hidden_variants.append(
            pack.project_observation(hidden_obs, identity_mode="semantic_only")
        )
    assert _projection_bytes(hidden_variants[0]) == _projection_bytes(projection)
    assert _projection_bytes(hidden_variants[1]) == _projection_bytes(projection)

    encoded = observation_arrays(ObservationSpace(), visible)
    assert set(encoded) == set(ObservationSpace().shapes)
    assert all(
        encoded[key].shape == shape for key, shape in ObservationSpace().shapes.items()
    )
    assert np.asarray(encoded["agent_cards_valid"]).sum() >= 1


def test_available_sideboard_programs_are_visible_before_learn_in_both_seats():
    for keys in (("ur_lessons", "gw_allies"), ("gw_allies", "ur_lessons")):
        engine = managym.Env(seed=0, skip_trivial=False)
        engine.reset(
            [
                managym.authored_deck_setup("ur-lessons-vs-gw-allies", key)
                for key in keys
            ]
        )
        pack = BoundSemanticPack.from_env(engine)
        for viewer, key in enumerate(keys):
            observation = engine.observation_for_player(viewer)
            assert int(observation.action_space.action_space_type) != int(
                managym.ActionSpaceEnum.LEARN
            )
            projection = pack.project_observation(observation)
            mask = (
                projection.object_roles == pack.schema.object_roles["agent_sideboard"]
            )
            assert mask.sum() == (3 if key == "ur_lessons" else 2)
            for row in projection.object_definition_rows[mask]:
                assert pack.program_rows(int(row))
            assert all(
                card.owner_id == observation.agent.id
                for card in observation.agent_sideboard
            )
