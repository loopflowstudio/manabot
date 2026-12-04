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
from manabot.scene.rows import PackedScenes, SceneRows, SceneSpace
import managym
from managym._managym import _scene


@torch.no_grad()
@pytest.mark.parametrize("encoder", ["gru", "transformer"])
def test_scene_checkpoint_reopens_and_rebinds_learned_rows(
    tmp_path: Path, encoder: Encoder
) -> None:
    with BACKEND.runtime.scoped(1, "float32", "cpu"):
        check_scene_checkpoint(tmp_path, encoder)


def check_scene_checkpoint(tmp_path: Path, encoder: Encoder) -> None:
    players = [
        managym.PlayerConfig("p0", {"Island": 12, "Octopus Form": 12}),
        managym.PlayerConfig("p1", {"Mountain": 12, "Firebending Lesson": 12}),
    ]
    env = managym.Env(seed=609)
    env.reset(players)
    space = SceneSpace.from_config(
        ObservationConfig(max_actions=64, action_overflow="first-legal")
    )
    policy = ScenePolicy(160, 5, depth=8, encoder=encoder, space=space).eval()
    rows = SceneRows(
        (PackedScenes.from_scenes([_scene(env)]).row(0),), space.settings.max_actions
    )
    assert (rows.scenes[0].nodes["count"] > 1).any()

    def scores(agent: ScenePolicy) -> tuple[torch.Tensor, torch.Tensor]:
        return agent.forward_distribution(on_device(agent.prepare(rows), "cpu"))

    expected = scores(policy)
    path = tmp_path / "scene.safetensors"

    BACKEND.save_policy(policy, space, path, player_configs=players)
    meta = read_metadata(path)
    assert meta["policy_input"] == "scene"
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
    catalog = json.loads(metadata["writer_catalog"])
    catalog["words"].reverse()
    arrays["words.weight"] = arrays["words.weight"][::-1].copy()
    metadata["writer_catalog"] = json.dumps(catalog)
    write_safetensors(path, arrays, metadata)
    rebound, _ = BACKEND.load_policy(path)
    assert isinstance(rebound, ScenePolicy)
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
    architecture = dict(meta["architecture"])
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
