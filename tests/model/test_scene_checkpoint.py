"""The Torch worker reopens Scene weights on the same native decisions."""

import json
from pathlib import Path

import pytest
import torch

from manabot.backends.torch.arrays import on_device
from manabot.backends.torch.checkpoint import BACKEND
from manabot.backends.torch.runtime import create_scene_policy
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.infra.config import ObservationConfig
from manabot.policy.checkpoint import (
    UnsupportedPolicy,
    read_metadata,
    read_safetensors,
    write_safetensors,
)
from manabot.scene.config import SceneConfig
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
@BACKEND.runtime.scoped(1, "float32", "cpu")
@pytest.mark.parametrize("card_frames", [False, True])
def test_scene_checkpoint_reopens_and_rebinds_learned_rows(
    tmp_path: Path, card_frames: bool
) -> None:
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
        16, 2, depth=1, encoder="gru", space=space, card_frames=card_frames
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
    assert "program_encoder" not in meta["architecture"]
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
    del legacy["agent_hypers"]["encoder"]
    del legacy["agent_hypers"]["program_depth"]
    del legacy["agent_hypers"]["mlp_mult"]
    metadata["hypers"] = json.dumps(legacy)
    architecture = dict(meta["architecture"])
    del architecture["card_frames"]
    del architecture["program_depth"]
    del architecture["mlp_mult"]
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
    assert rebound.config == policy.config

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


@torch.no_grad()
@pytest.mark.parametrize("program_depth", [2, 6])
def test_scene_transformer_checkpoint_requires_rotary_architecture(
    tmp_path: Path,
    program_depth: int,
) -> None:
    env = managym.Env(seed=609)
    env.reset(
        [
            managym.PlayerConfig("p0", {"Island": 12, "Octopus Form": 12}),
            managym.PlayerConfig("p1", {"Mountain": 12, "Firebending Lesson": 12}),
        ]
    )
    mlp_mult = None if program_depth == 2 else 4
    policy = ScenePolicy(
        30, 5, depth=1, program_depth=program_depth, mlp_mult=mlp_mult
    ).eval()
    space = policy.observation_space
    config = SceneConfig(30, 5, depth=1, program_depth=program_depth, mlp_mult=mlp_mult)
    assert create_scene_policy(space, config).config == policy.config == config
    assert config.encoder == "transformer" and not config.card_frames
    rows = SceneRows.from_scene(_scene(env), space.settings.max_actions)
    expected = policy.forward_distribution(on_device(policy.prepare(rows), "cpu"))
    path = tmp_path / "transformer.safetensors"
    BACKEND.save_policy(policy, space, path, player_configs=None)
    restored, _ = BACKEND.load_policy(path)
    assert isinstance(restored, ScenePolicy)
    assert restored.config == config
    torch.testing.assert_close(
        restored.forward_distribution(on_device(restored.prepare(rows), "cpu")),
        expected,
        atol=0,
        rtol=0,
    )

    arrays, metadata = read_safetensors(path)
    architecture = json.loads(metadata["architecture"])
    hypers = json.loads(metadata["hypers"])
    for key, value in (("program_depth", program_depth), ("mlp_mult", mlp_mult)):
        assert architecture[key] == hypers["agent_hypers"][key] == value

    if program_depth == 2:
        for key in ("program_depth", "mlp_mult"):
            del architecture[key]
            del hypers["agent_hypers"][key]
        metadata.update(
            architecture=json.dumps(architecture), hypers=json.dumps(hypers)
        )
        write_safetensors(path, arrays, metadata)
        legacy, _ = BACKEND.load_policy(path)
        assert isinstance(legacy, ScenePolicy) and legacy.config == config
        torch.testing.assert_close(
            legacy.forward_distribution(on_device(legacy.prepare(rows), "cpu")),
            expected,
            atol=0,
            rtol=0,
        )

    assert architecture.pop("program_encoder") == "rope_qk_norm"
    # Width 12 / 4 was supported by the padded Transformer and is invalid for RoPE.
    architecture.update(width=12, heads=4)
    hypers["agent_hypers"].update(width=12, heads=4)
    metadata.update(
        architecture=json.dumps(architecture),
        hypers=json.dumps(hypers),
        source=json.dumps({"commit": "b36ba3779c"}),
    )
    write_safetensors(path, arrays, metadata)
    with pytest.raises(
        UnsupportedPolicy, match="program Transformer.*written at revision b36ba3779c"
    ):
        BACKEND.load_policy(path)

    with pytest.raises(ValueError, match="even head width"):
        ScenePolicy(12, 4, encoder="transformer")


@pytest.mark.parametrize(
    "key, default, changed",
    [
        ("program_depth", 2, 3),
        ("mlp_mult", None, 4),
    ],
)
def test_scene_checkpoint_requires_dimensions_in_both_receipts(
    tmp_path: Path,
    key: str,
    default: int | None,
    changed: int,
) -> None:
    policy = ScenePolicy(16, 2, depth=1)
    path = tmp_path / "scene.safetensors"
    BACKEND.save_policy(policy, policy.observation_space, path, player_configs=None)
    arrays, metadata = read_safetensors(path)
    for architecture_value, model_value in (
        ({}, {key: default}),
        ({key: default}, {}),
        ({key: changed}, {key: default}),
        ({key: default}, {key: changed}),
    ):
        architecture = json.loads(metadata["architecture"])
        hypers = json.loads(metadata["hypers"])
        del architecture[key]
        del hypers["agent_hypers"][key]
        architecture.update(architecture_value)
        hypers["agent_hypers"].update(model_value)
        write_safetensors(
            path,
            arrays,
            {
                **metadata,
                "architecture": json.dumps(architecture),
                "hypers": json.dumps(hypers),
            },
        )
        with pytest.raises(ValueError, match="Scene architecture receipt differs"):
            BACKEND.load_policy(path)
