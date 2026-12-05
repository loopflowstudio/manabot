"""Exact ten-deck admission through native, Academy and ordinary policy inputs."""

from collections import Counter
from copy import deepcopy
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from manabot.backends.torch.checkpoint import (
    BACKEND as TORCH_BACKEND,
    load_checkpoint,
    save_checkpoint,
)
from manabot.backends.torch.policy import ActorCritic
from manabot.env.env import Env
from manabot.env.match import Match, Reward
from manabot.env.observation import ObservationSpace
from manabot.infra.config import (
    MatchConfig,
    ModelConfig,
    ObservationConfig,
    RewardConfig,
)
from manabot.model.catalog import inspect_checkpoint
from manabot.model.world import (
    checkpoint_world,
    validate_agent_setup,
    validate_checkpoint_world,
)
from manabot.semantic.learning import BoundSemanticPack
from manabot.verify.text_observation import keep_opening_hands
import managym
from managym.academy.curated_pack import ELEMENTAL_WORLD_PACK, curated_pack_for_matchup
from managym.academy.server import GameSession, _parse_game_config
from managym.experience import LegacyPermanentView
from managym.experience_projection import describe_actions, serialize_observation
from tests.fixtures.observation_rows import observation_arrays
from tests.model.prepared_routes import device_input

PACK = "elemental-world-v2"


def test_exact_accepted_lists_match_inventory() -> None:
    accepted = json.loads(
        Path("tests/semantic/fixtures/elemental/decks.json").read_text()
    )
    with Path("tests/semantic/fixtures/elemental/cube-snapshot.csv").open(
        newline=""
    ) as stream:
        inventory = Counter(row["name"] for row in csv.DictReader(stream))
    basics = {"Plains", "Island", "Swamp", "Mountain", "Forest"}
    assert len(accepted["decks"]) == 10
    assert set(managym.authored_deck_keys(PACK)) == set(ELEMENTAL_WORLD_PACK.deck_ids)
    names: set[str] = set()
    for deck in accepted["decks"]:
        setup = managym.authored_deck_setup(PACK, "elemental_" + deck["key"].lower())
        assert setup.decklist == deck["main"]
        assert setup.sideboard == deck["lesson_pool"]
        assert sum(setup.decklist.values()) == 40
        for name, count in (Counter(setup.decklist) + Counter(setup.sideboard)).items():
            names.add(name)
            assert name in basics or count <= min(4, inventory[name])
    assert len(names - basics) == 89


@pytest.mark.parametrize("left", ELEMENTAL_WORLD_PACK.deck_ids)
def test_both_seats_and_mirrors_preserve_complete_academy_setups(left: str) -> None:
    for right in ELEMENTAL_WORLD_PACK.deck_ids:
        config = _parse_game_config(
            {
                "hero_deck": left,
                "villain_deck": right,
                "villain_type": "random",
                "seed": 164,
            }
        )
        assert curated_pack_for_matchup(left, right) is ELEMENTAL_WORLD_PACK
        configs = config.to_rust()
        for key, actual in zip((left, right), configs, strict=True):
            expected = managym.authored_deck_setup(PACK, key)
            assert actual.decklist == expected.decklist
            assert actual.sideboard == expected.sideboard
            assert actual.world is None
        engine = managym.Env(seed=164)
        engine.reset(configs)
        assert "pack_key" not in engine.content_pack_manifest()


def test_full_roster_checkpoint_admits_every_pair_and_rejects_drift() -> None:
    space = ObservationSpace()
    pair = Match(MatchConfig.authored(PACK, "elemental_ug", "elemental_bg"))
    binding = checkpoint_world(pair.to_rust(), space)
    assert len(binding["setups"]) == 10
    assert validate_checkpoint_world({"world_binding": binding}, space) == binding
    agent = SimpleNamespace(world_binding=binding)
    for key in managym.authored_deck_keys(PACK):
        configs = Match(MatchConfig.authored(PACK, key, key)).to_rust()
        validate_agent_setup(agent, configs)
        assert (
            validate_checkpoint_world({"world_binding": binding}, space, configs)
            == binding
        )
    bad = list(pair.to_rust())
    bad[0] = managym.PlayerConfig("wrong pool", bad[0].decklist, {})
    with pytest.raises(ValueError, match="outside checkpoint"):
        validate_agent_setup(agent, bad)
    with pytest.raises(ValueError, match="retired"):
        managym.PlayerConfig("legacy", bad[0].decklist, {}, PACK)
    drifted = deepcopy(binding)
    drifted["setups"][0]["sideboard"] = {}
    with pytest.raises(ValueError, match="invalid setup|binding differs"):
        validate_checkpoint_world({"world_binding": drifted}, space)
    stale = deepcopy(binding)
    stale["world"] = "w9"
    # A world label from an earlier revision is not compared.
    validate_checkpoint_world({"world_binding": stale}, space)


def test_ordinary_policy_has_complete_programs_and_trains_on_a_real_offer(
    tmp_path: Path,
) -> None:
    torch.set_num_threads(1)
    space = ObservationSpace()
    env = Env(
        Match(MatchConfig.authored(PACK, "elemental_ug", "elemental_bg")),
        space,
        Reward(RewardConfig()),
        seed=164,
    )
    observation, _ = env.reset(seed=164)
    agent = ActorCritic(space, ModelConfig(hidden_dim=16, world=PACK, policy_film=True))
    native = managym.Env(seed=164)
    native.reset(
        Match(MatchConfig.authored(PACK, "elemental_ug", "elemental_bg")).to_rust()
    )
    pack = BoundSemanticPack.from_env(native)
    assert pack.definition_count == managym.CARD_DEFINITION_COUNT
    assert pack.schema.raw["schema_version"] == 10
    pack.pad_catalog()
    policy, value = agent(device_input(agent, observation))
    action_count = len(observation.action_space.actions)
    assert torch.isfinite(policy[:, :action_count]).all()
    assert torch.isfinite(value).all()
    loss = value.sum() - policy[:, :action_count].mean()
    loss.backward()
    assert any(
        p.grad is not None and bool((p.grad != 0).any()) for p in agent.parameters()
    )
    _, _, _, truncated, info = env.step(0)
    assert not truncated
    assert not info["action_space_truncated"]
    path = tmp_path / "elemental.pt"
    save_checkpoint(agent, space, path, player_configs=env.match.to_rust())
    summary = inspect_checkpoint(path, backend=TORCH_BACKEND)
    assert summary.compatible
    assert len(summary.setups) == 10
    restored, _ = load_checkpoint(str(path))
    restored_policy, restored_value = restored(device_input(restored, observation))
    torch.testing.assert_close(restored_policy, policy)
    torch.testing.assert_close(restored_value, value)


def test_elemental_names_cannot_fall_back_to_an_uncompiled_mixed_world() -> None:
    with pytest.raises(ValueError, match="Elemental roster"):
        _parse_game_config(
            {
                "hero_deck": "elemental_ug",
                "villain_deck": "ur_lessons",
                "villain_type": "random",
            }
        )


def test_avatar_grant_reaches_native_python_and_academy_views() -> None:

    engine = managym.Env(seed=164, skip_trivial=False)
    obs, _ = engine.reset(
        [
            managym.authored_deck_setup(PACK, key)
            for key in ("elemental_gw", "elemental_ug")
        ]
    )
    obs = keep_opening_hands(engine, obs)
    for _ in range(20):
        if int(obs.turn.step) == 3:
            break
        action = next(
            row
            for row in describe_actions(obs)
            if row["type"] == "PRIORITY_PASS_PRIORITY"
        )
        obs = engine.step(action["index"])[0]
    engine.scenario_clear_hand(0)
    engine.scenario_clear_hand(1)
    engine.scenario_force_card_in_hand(0, "Enter the Avatar State")
    engine.scenario_force_battlefield(0, "Compassionate Healer", True)
    engine.scenario_force_battlefield(0, "Plains", True)
    obs = engine.scenario_refresh()
    cast = next(
        row
        for row in describe_actions(obs)
        if row["description"] == "Cast Enter the Avatar State"
    )
    obs = engine.step(cast["index"])[0]
    for _ in range(20):
        view = engine.observation_for_player(0)
        if any(row.temp_subtypes for row in view.agent_permanents):
            break
        actions = describe_actions(obs)
        action = next(
            (
                row
                for row in actions
                if row["description"] == "Target Compassionate Healer"
            ),
            None,
        )
        if action is None:
            action = next(
                row for row in actions if row["type"] == "PRIORITY_PASS_PRIORITY"
            )
        obs = engine.step(action["index"])[0]
    else:
        pytest.fail("Avatar grant did not resolve")
    encoded = observation_arrays(ObservationSpace(ObservationConfig()), view)
    assert encoded["agent_permanents"][0, 26] == 1
    payload = serialize_observation(view)
    permanent = next(
        row
        for row in payload["agent"]["battlefield"]
        if row["name"] == "Compassionate Healer"
    )
    assert LegacyPermanentView.model_validate(permanent).temp_subtypes == ["Avatar"]


def test_academy_records_a_real_elemental_command_with_the_exact_pack(
    tmp_path: Path,
) -> None:

    session = GameSession(tmp_path)
    update = session.new_game(
        {
            "hero_deck": "elemental_ug",
            "villain_deck": "elemental_bg",
            "villain_type": "passive",
            "seed": 164,
            "auto_pass": False,
        }
    )
    frame = update["recovery"]["frame"]
    assert frame["asset_pack"] == ELEMENTAL_WORLD_PACK.reference
    result = session.hero_command(
        {
            "command_id": "elemental-human",
            "match_id": frame["match_id"],
            "expected_revision": frame["revision"],
            "prompt_id": frame["prompt"]["id"],
            "offer_id": frame["offers"][0]["id"],
            "answers": [],
        }
    )
    assert result["status"] == "accepted"
    assert session.env is not None
    assert "pack_key" not in session.env.content_pack_manifest()
    assert session.trace is not None
    assert (
        session.trace.config.hero_sideboard
        == managym.authored_deck_setup(PACK, "elemental_ug").sideboard
    )
    assert (
        session.trace.config.villain_sideboard
        == managym.authored_deck_setup(PACK, "elemental_bg").sideboard
    )
    session.close(end_reason="declared-validation")


@pytest.mark.parametrize("left,right", [("ug", "bg"), ("bg", "ug")])
def test_elemental_complete_games_use_the_ordinary_training_encoder(
    left: str, right: str
) -> None:
    space = ObservationSpace()
    env = Env(
        Match(MatchConfig.authored(PACK, "elemental_" + left, "elemental_" + right)),
        space,
        Reward(RewardConfig()),
        seed=164,
    )
    observation, _ = env.reset(seed=164)
    rng = np.random.default_rng(164)
    for _ in range(5000):
        batch = managym.encode_observation_batch([observation], space.layout)
        action_count = int(batch.action_counts[0])
        assert action_count == len(observation.action_space.actions)
        observation, _, terminal, truncated, info = env.step(
            int(rng.integers(action_count))
        )
        assert not truncated
        assert not info["action_space_truncated"]
        assert not info["card_space_truncated"]
        assert not info["permanent_space_truncated"]
        if terminal:
            return
    pytest.fail(
        f"{left}/{right} did not terminate within the 5000-action encoder smoke cap"
    )


def test_retained_professor_offer_completes_payment_and_replays_exactly() -> None:
    # The retained path deliberately floats green through Prophetic Prism.
    # Replay its choices on the usable surface, through the same four-land root.
    prefix = (
        2,
        2,
        0,
        0,
        4,
        2,
        2,
        5,
        1,
        0,
        2,
        2,
        2,
        6,
        2,
        3,
        2,
        0,
        1,
        0,
        1,
        0,
        4,
        0,
        0,
        8,
        0,
        0,
        0,
        0,
        1,
        4,
        6,
        2,
        2,
        5,
        0,
        0,
    )
    digests: list[str] = []
    for _ in range(2):
        env = managym.Env(seed=2165384, skip_trivial=True)
        setup = managym.GameSetup(
            [
                managym.authored_deck_setup(PACK, key)
                for key in ("elemental_wb", "elemental_ug")
            ],
            mana_floats=("usable", "usable"),
        )
        obs, _ = env.reset(setup)
        obs = keep_opening_hands(env, obs)
        for action in prefix:
            obs, _, _, _, _ = env.step(action)
        root = env.state_digest()
        branch = env.clone_env()
        for choice in (
            "Cast Gnarled Professor",
            "Activate ability: Prophetic Prism",
            "Pay the cost",
            "Pay the cost",
        ):
            action = next(
                i
                for i, offer in enumerate(describe_actions(obs))
                if offer["description"] == choice
            )
            obs, _, _, _, _ = branch.step(action)
        assert any(
            p.characteristics.name == "Gnarled Professor" for p in obs.agent_permanents
        )
        decline = next(
            i
            for i, action in enumerate(obs.action_space.actions)
            if action.action_type == 10
        )
        branch.step(decline)
        assert env.state_digest() == root
        digests.append(branch.state_digest())
    assert digests[0] == digests[1]
