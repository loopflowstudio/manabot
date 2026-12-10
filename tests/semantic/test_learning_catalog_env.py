from __future__ import annotations

import pytest

from manabot.semantic.learning import BoundSemanticPack
from manabot.verify.text_observation import keep_opening_hands
import managym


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
            sideboard = observation.agent_sideboard
            assert len(sideboard) == (3 if key == "ur_lessons" else 2)
            for card in sideboard:
                assert pack.program_rows(pack.definition_row(card.registry_key))
            assert all(
                card.owner_id == observation.agent.id
                for card in observation.agent_sideboard
            )
