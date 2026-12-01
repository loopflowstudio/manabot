"""Ordinary checkpoint admission binds corrected rules and complete setup."""

from contextlib import closing
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from manabot.backends.torch.checkpoint import load_checkpoint, save_checkpoint
from manabot.backends.torch.policy import ActorCritic
from manabot.env.match import Match
from manabot.env.observation import ObservationSpace
from manabot.infra.config import MatchConfig, ModelConfig, RewardConfig
from manabot.infra.source import source_commit
from manabot.model.interface import world_fields
from manabot.model.world import checkpoint_world, validate_checkpoint_world
from manabot.sim.policy_provider import provider
from managym.policy import PolicyRegistry, PolicySpec
from tests.model.checkpoint_fixture import read_checkpoint, write_checkpoint


def selected_match():
    return Match(
        MatchConfig.authored("ur-lessons-vs-gw-allies", "ur_lessons", "gw_allies")
    )


def checkpoint():
    space = ObservationSpace()
    agent = ActorCritic(
        space,
        ModelConfig(
            hidden_dim=8, num_attention_heads=2, world="ur-lessons-vs-gw-allies"
        ),
    )
    return {
        "model_state_dict": agent.state_dict(),
        "parameter_names": [name for name, _ in agent.named_parameters()],
        "bc": {"value_semantic": "signed_outcome"},
        "hypers": {
            "agent_hypers": agent.config.checkpoint_payload(),
            "observation_hypers": space.config.model_dump(),
        },
        **world_fields(space, agent.readings, selected_match().to_rust()),
    }


def test_ordinary_loader_and_play_accept_full_setup_in_either_seat(
    tmp_path: Path,
) -> None:
    path = tmp_path / "policy.pt"
    payload = checkpoint()
    write_checkpoint(payload, path)
    agent, space = load_checkpoint(str(path))
    assert agent.world_binding == payload["world_binding"]
    registry = PolicyRegistry(providers={"manabot": provider})
    key = registry.register(PolicySpec("manabot", str(path)))
    for match in (selected_match(), selected_match().swapped()):
        with closing(registry.load(key, match.to_rust(), seat=1, seed=0)) as policy:
            assert policy.descriptor.id == key
    assert space.shapes["actions"][0] == 512


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "rules",
        "object_stride",
        "input_version",
        "action_width",
        "renamed",
        "seat_width",
        "pack",
    ],
)
def test_ordinary_loader_rejects_incompatible_binding_before_weights(
    tmp_path: Path, change: str
) -> None:
    payload = checkpoint()
    if change == "missing":
        del payload["world_binding"]
    else:
        binding = payload["world_binding"]
        if change == "rules":
            binding["rules"] = "discard-only"
        elif change == "object_stride":
            binding["input_schema"]["agent_permanents"]["shape"][0] += 1
        elif change == "input_version":
            binding["policy_input_version"] = 1
        elif change == "action_width":
            binding["input_schema"]["actions"]["shape"][1] += 1
        elif change == "renamed":
            payload["input_columns"]["actions"][0] = "renamed"
        elif change == "seat_width":
            binding["input_schema"]["agent_player"]["shape"][-1] -= 1
            payload["input_columns"]["agent_player"].pop()
            payload["input_readings"]["agent_player"].pop()
        else:
            binding["content_manifest"]["content_digest"] = "old"
    payload["model_state_dict"] = {}  # Admission must precede weight loading.
    path = tmp_path / "bad.pt"
    write_checkpoint(payload, path)
    reason = {
        "object_stride": "agent_permanents columns",
        "action_width": "actions columns",
        "renamed": "actions columns.*renamed",
        "seat_width": "between seats",
    }.get(change, "binding")
    with pytest.raises(ValueError, match=reason):
        load_checkpoint(str(path))


def test_retained_manifests_load_only_when_they_name_no_authored_pack() -> None:
    payload = checkpoint()
    manifest = payload["world_binding"]["content_manifest"]
    assert "pack_key" not in manifest
    manifest["pack_key"] = None
    validate_checkpoint_world(payload, ObservationSpace())
    # Earlier revisions recorded a world label in both places; it is not compared.
    assert "world" not in payload["world_binding"] and "world_version" not in manifest
    payload["world_binding"]["world"] = manifest["world_version"] = "w3"
    validate_checkpoint_world(payload, ObservationSpace())
    manifest["pack_key"] = "ur-lessons-vs-gw-allies"
    with pytest.raises(ValueError, match="binding differs"):
        validate_checkpoint_world(payload, ObservationSpace())


def test_same_shapes_do_not_admit_another_matchup():
    payload = checkpoint()
    with pytest.raises(ValueError, match="world/setup/input"):
        validate_checkpoint_world(payload, ObservationSpace(), Match().to_rust())
    changed = deepcopy(selected_match())
    changed.hero_sideboard.clear()
    with pytest.raises(ValueError, match="world/setup/input"):
        validate_checkpoint_world(payload, ObservationSpace(), changed.to_rust())


@pytest.mark.parametrize("consumer", ["policy", "puct", "rollout", "value", "play"])
def test_loaded_consumers_reject_another_actual_setup(
    tmp_path: Path, consumer: str
) -> None:
    from manabot.env.env import Env
    from manabot.env.match import Reward
    from manabot.sim.rollout import BatchedSampler, PolicyRolloutMCPlayer
    from manabot.sim.search.flat_mc import AgentMatchupPlayer
    from manabot.sim.search.puct import AgentLeafEvaluator, DeterminizedPuctPlayer
    from manabot.sim.search.value import ValueScorer, VGreedyPlayer

    path = tmp_path / "policy.pt"
    torch.save(checkpoint(), path)
    if consumer == "play":
        registry = PolicyRegistry(providers={"manabot": provider})
        key = registry.register(PolicySpec("manabot", str(path)))
        with pytest.raises(ValueError, match="setup differs"):
            registry.admit(key, Match().to_rust())
        return
    agent, space = load_checkpoint(str(path))
    players = {
        "policy": lambda: AgentMatchupPlayer(agent),
        "puct": lambda: DeterminizedPuctPlayer(
            simulations=1, worlds=1, evaluator=AgentLeafEvaluator(agent, space)
        ),
        "rollout": lambda: PolicyRolloutMCPlayer(1, BatchedSampler(agent)),
        "value": lambda: VGreedyPlayer(ValueScorer(agent)),
    }
    env = Env(Match(), space, Reward(RewardConfig()))
    obs, _ = env.reset(seed=0)
    with pytest.raises(ValueError, match="setup differs"):
        players[consumer]().act(env, obs)


@pytest.mark.parametrize("deck", ["ur_lessons", "gw_allies"])
def test_mirror_checkpoint_reload_preserves_explicit_native_pack(
    tmp_path: Path, deck: str
) -> None:
    space = ObservationSpace()
    match = Match(MatchConfig.authored("ur-lessons-vs-gw-allies", deck, deck))
    payload = checkpoint()
    payload["world_binding"] = checkpoint_world(match.to_rust(), space)
    path = tmp_path / "mirror.pt"
    write_checkpoint(payload, path)
    agent, _ = load_checkpoint(str(path))
    assert agent.world_binding == payload["world_binding"]
    validate_checkpoint_world(payload, space, match.to_rust())
    with pytest.raises(ValueError, match="world/setup/input"):
        validate_checkpoint_world(payload, space, selected_match().to_rust())


def test_a_refused_checkpoint_names_its_revision_and_the_changed_buffer() -> None:
    payload = checkpoint()
    payload["source"] = {"commit": "7c1e9a2", "dirty": False, "etude_run": "3a1380d9"}
    schema = payload["world_binding"]["input_schema"]
    schema["agent_permanents"]["shape"] = [40, 37]
    with pytest.raises(ValueError) as refused:
        validate_checkpoint_world(payload, ObservationSpace())
    message = str(refused.value)
    assert "agent_permanents columns" in message
    assert (
        "written at revision 7c1e9a2, Etude run 3a1380d9; run it from there" in message
    )

    del payload["source"]
    with pytest.raises(ValueError, match="records no source revision"):
        validate_checkpoint_world(payload, ObservationSpace())


def test_a_saved_checkpoint_records_the_revision_that_wrote_it(
    tmp_path: Path,
) -> None:
    space = ObservationSpace()
    agent = ActorCritic(space, ModelConfig())
    path = tmp_path / "policy.pt"
    save_checkpoint(agent, space, path, player_configs=Match().to_rust())
    source = read_checkpoint(path, weights_only=False)["source"]
    assert source["commit"] == source_commit()
    assert set(source) == {"commit", "dirty", "etude_experiment", "etude_run"}


def test_setup_binding_checks_the_saved_player_projection(tmp_path: Path) -> None:
    payload = checkpoint()
    state = payload["model_state_dict"]
    key = "player_embedding.projection.0.weight"
    state[key] = state[key][:, :-1]
    path = tmp_path / "wrong-width.safetensors"
    write_checkpoint(payload, path)
    with pytest.raises(ValueError, match="player columns differ from its projection"):
        load_checkpoint(str(path))
