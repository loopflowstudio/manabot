"""The Torch worker reopens Scene weights on the same native decisions."""

import json
from pathlib import Path

import pytest
import torch

from manabot.backends.torch.arrays import on_device
from manabot.backends.torch.checkpoint import BACKEND
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.infra.config import ObservationConfig
from manabot.policy.checkpoint import (
    UnsupportedPolicy,
    read_metadata,
    read_safetensors,
    write_safetensors,
)
from manabot.scene.config import Encoder
from manabot.scene.rows import SceneRows, SceneSpace
import managym
from managym._managym import _scene


def test_scene_layouts_share_printed_programs() -> None:
    base = ScenePolicy(16, 2, depth=1, card_frames=False)
    frames = ScenePolicy(16, 2, depth=1, card_frames=True)
    assert base.vocabulary.columns != frames.vocabulary.columns
    assert base.vocabulary.catalog is frames.vocabulary.catalog
    assert (
        base.vocabulary.catalog.bound_printed is frames.vocabulary.catalog.bound_printed
    )


@torch.no_grad()
@pytest.mark.parametrize("encoder", ["gru", "transformer"])
@pytest.mark.parametrize("card_frames", [False, True])
def test_scene_checkpoint_reopens_and_rebinds_learned_rows(
    tmp_path: Path, encoder: Encoder, card_frames: bool
) -> None:
    with BACKEND.runtime.scoped(1, "float32", "cpu"):
        check_scene_checkpoint(tmp_path, encoder, card_frames)


def check_scene_checkpoint(tmp_path: Path, encoder: Encoder, card_frames: bool) -> None:
    players = [
        managym.PlayerConfig("p0", {"Island": 12, "Octopus Form": 12}),
        managym.PlayerConfig("p1", {"Mountain": 12, "Firebending Lesson": 12}),
    ]
    env = managym.Env(seed=609)
    env.reset(players)
    space = SceneSpace.from_config(
        ObservationConfig(max_actions=64, action_overflow="first-legal"),
        card_frames=card_frames,
    )
    policy = ScenePolicy(
        160, 5, depth=8, encoder=encoder, space=space, card_frames=card_frames
    ).eval()
    rows = SceneRows.from_scene(
        _scene(env, card_frames=card_frames),
        space.settings.max_actions,
    )
    assert (rows.scenes[0].nodes["count"] > 1).any()

    def scores(agent: ScenePolicy) -> tuple[torch.Tensor, torch.Tensor]:
        return agent.forward_distribution(on_device(agent.prepare(rows), "cpu"))

    expected = scores(policy)
    path = tmp_path / "scene.safetensors"

    BACKEND.save_policy(policy, space, path, player_configs=players)
    meta = read_metadata(path)
    assert meta["policy_input"] == "scene"
    assert meta["architecture"]["card_frames"] is card_frames
    assert meta["hypers"]["agent_hypers"]["card_frames"] is card_frames
    assert "cards" not in meta["writer_catalog"]
    assert "cards.weight" not in read_safetensors(path)[0]
    assert "policy_input_version" not in meta["hypers"]["observation_hypers"]
    restored, restored_space = BACKEND.load_policy(path)
    assert isinstance(restored, ScenePolicy)
    assert restored_space == space
    assert not restored.training
    assert restored.world_binding == meta["world_binding"]

    torch.testing.assert_close(scores(restored), expected, atol=0, rtol=0)

    arrays, metadata = read_safetensors(path)
    legacy = json.loads(metadata["hypers"])
    del legacy["agent_hypers"]["card_frames"]
    metadata["hypers"] = json.dumps(legacy)
    architecture = dict(meta["architecture"])
    del architecture["card_frames"]
    metadata["architecture"] = json.dumps(architecture)
    catalog = json.loads(metadata["writer_catalog"])
    catalog["words"].reverse()
    arrays["words.weight"] = arrays["words.weight"][::-1].copy()
    metadata["writer_catalog"] = json.dumps(catalog)
    write_safetensors(path, arrays, metadata)
    rebound, rebound_space = BACKEND.load_policy(path)
    assert isinstance(rebound, ScenePolicy)
    assert rebound_space == space
    torch.testing.assert_close(scores(rebound), expected, atol=0, rtol=0)

    columns = catalog["columns"]
    board_facts = {
        "lands_played_this_turn",
        "summoning_sick",
        "is_token",
        "exhausted_abilities",
    }
    catalog["columns"] = [
        (kind, [column for column in fields if column[0] not in board_facts])
        for kind, fields in columns
    ]
    metadata["writer_catalog"] = json.dumps(catalog)
    metadata["source"] = json.dumps({"commit": "92e9f4464"})
    write_safetensors(path, arrays, metadata)
    with pytest.raises(
        UnsupportedPolicy, match="different node layout.*written at revision 92e9f4464"
    ):
        BACKEND.load_policy(path)

    catalog["columns"] = columns
    metadata["writer_catalog"] = json.dumps(catalog)
    del architecture["card_content"]
    legacy = json.loads(metadata["hypers"])
    legacy["agent_hypers"]["identity_dropout"] = 0.5
    metadata["architecture"] = json.dumps(architecture)
    metadata["hypers"] = json.dumps(legacy)
    metadata["source"] = json.dumps({"commit": "256cd61df"})
    write_safetensors(path, arrays, metadata)
    with pytest.raises(UnsupportedPolicy, match="written at revision 256cd61df"):
        BACKEND.load_policy(path)

    metadata["architecture"] = json.dumps(meta["architecture"])
    meta["hypers"]["observation_hypers"]["policy_input_version"] = 11
    metadata["hypers"] = json.dumps(meta["hypers"])
    write_safetensors(path, arrays, metadata)
    with pytest.raises(UnsupportedPolicy, match="both Scene and"):
        BACKEND.load_policy(path)
