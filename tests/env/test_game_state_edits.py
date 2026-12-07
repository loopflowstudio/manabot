"""Replayable edits through scalar and recorded vector Python APIs."""

from contextlib import closing
import json
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import ValidationError
import pytest

import managym
from managym.decision import Command, DecisionFrame
from managym.possible_worlds import PossibleWorldSpace
from managym.recording import GameInputs, GameStateEdits, RecordedVectorEnv, read_record
from managym.replay import walk
from managym.statistics import reduce_cards


def chooser(env: managym.Env) -> managym.Observation:
    seat = env.current_agent_index()
    assert seat is not None
    return env.observation_for_player(seat)


def play_default(obs: managym.Observation) -> int:
    for kind in (
        managym.ActionEnum.PRIORITY_PLAY_LAND,
        managym.ActionEnum.PRIORITY_CAST_SPELL,
        managym.ActionEnum.PRIORITY_PASS_PRIORITY,
    ):
        for index, action in enumerate(obs.action_space.actions):
            if action.action_type == kind:
                return index
    return 0


def setup() -> managym.GameSetup:
    deck = {"Mountain": 28, "Gray Ogre": 8, "Hill Giant": 4}
    return managym.GameSetup([managym.PlayerConfig(str(seat), deck) for seat in (0, 1)])


@pytest.fixture
def blocking_game() -> managym.Env:
    env = managym.Env(seed=42, decision_memory=True, decision_memory_include_own=True)
    env.reset(setup())
    for _ in range(300):
        obs = chooser(env)
        kind = obs.action_space.action_space_type
        if kind == managym.ActionSpaceEnum.DECLARE_BLOCKER:
            assert sum(p.attacking for p in obs.opponent_permanents) >= 2
            return env
        if kind == managym.ActionSpaceEnum.DECLARE_ATTACKER:
            # Wait for a full history and a combat with alternate block targets.
            history = json.loads(obs.toJSON()).get("policy_history", [])
            attackers = sum(
                p.attacking or (not p.tapped and not p.is_summoning_sick)
                for p in obs.agent_permanents
                if p.characteristics.card_types.is_creature
            )
            blockers = sum(
                not p.tapped
                for p in obs.opponent_permanents
                if p.characteristics.card_types.is_creature
            )
            attack = len(history) == 32 and attackers >= 2 and blockers >= 2
            env.step(
                next(
                    i
                    for i, action in enumerate(obs.action_space.actions)
                    if action.declared == attack
                )
            )
        else:
            env.step(play_default(obs))
    pytest.fail("seeded game did not reach a choice between blockers")


def test_edits_round_trip_at_declare_blockers(
    blocking_game: managym.Env, tmp_path: Path
) -> None:
    env = blocking_game
    obs = chooser(env)
    root = env.snapshot()
    before = root.to_replay_json()
    orig = json.loads(obs.toJSON())
    card_links = [
        ref["Card"]
        for row in orig["policy_history"]
        for role in ("source", "target")
        if isinstance(ref := row[role], dict) and "Card" in ref
    ]
    links = {ref["context_id"] for ref in card_links} - {None}
    moved = next(
        p
        for p in obs.opponent_permanents
        if p.attacking and p.characteristics.name == "Hill Giant"
    )
    assert moved.id in links or moved.object_id in links
    focal_id = obs.action_space.actions[0].focus[0]
    land = next(p for p in obs.agent_permanents if p.characteristics.card_types.is_land)
    edit = managym.GameStateEdit
    edits = (
        edit.move_permanent(moved.id, to="library_bottom"),
        edit.set_tapped(land.id, not land.tapped),
        edit.set_damage(focal_id, 1),
        edit.set_counters(focal_id, kind="plus_one_plus_one", count=2),
        edit.set_life(obs.opponent.player_index, 5),
    )
    frame = DecisionFrame.from_json(env.semantic_decision_frame_json())
    stale = Command("before-edit", frame.revision, frame.offers[0]["id"])

    probe = env.clone_env()
    updated = probe.edit_game_state(edits)
    edited = json.loads(updated.toJSON())
    remaining = {p.id: p for p in updated.agent_permanents}
    assert remaining[focal_id].damage == 1
    assert remaining[focal_id].plus1_counters == 2
    assert remaining[land.id].tapped != land.tapped
    assert updated.opponent.life == 5
    assert moved.id not in {p.id for p in updated.opponent_permanents}
    before_focus = {tuple(action.focus) for action in obs.action_space.actions}
    assert (focal_id, moved.id) in before_focus
    assert {tuple(action.focus) for action in updated.action_space.actions} == (
        before_focus - {(focal_id, moved.id)}
    )
    assert updated.decision_memory_json() == obs.decision_memory_json()
    for key in ("turn", "stack_objects", "recent_events"):
        assert edited.get(key) == orig.get(key)
    for before_player, after_player in (
        (orig["agent"], edited["agent"]),
        (orig["opponent"], edited["opponent"]),
    ):
        for key in ("mana", "turn_history"):
            assert before_player.get(key) == after_player.get(key)

    for key in ("agent_permanents", "opponent_permanents"):
        touched = {moved.id, focal_id, land.id}
        assert [p for p in edited[key] if p["id"] not in touched] == [
            p for p in orig[key] if p["id"] not in touched
        ]
    for ref in card_links:
        if ref["context_id"] in (moved.id, moved.object_id):
            ref["context_id"] = None
    assert len(edited["policy_history"]) == 32
    assert edited["policy_history"] == orig["policy_history"]
    frozen = probe.decision_memory_counts()
    probe.step(0)
    assert probe.decision_memory_counts() == frozen
    assert (
        managym.GameSnapshot.from_replay_json(
            probe.snapshot().to_replay_json()
        ).state_digest
        == probe.state_digest()
    )

    for options in (
        managym.RestoreOptions.exact(game_state_edits=edits),
        managym.RestoreOptions.shuffle_libraries(19, game_state_edits=edits),
        managym.RestoreOptions.determinize(
            obs.agent.player_index, 19, game_state_edits=edits
        ),
    ):
        branch = root.restore(options)
        branch_obs = chooser(branch)
        owner = branch_obs.opponent
        bottom = owner.zone_counts[managym.ZoneEnum.LIBRARY] - 1
        assert owner.known_library[bottom] == moved.registry_key
        world_space = PossibleWorldSpace.from_engine(
            branch, branch_obs.agent.player_index
        )
        assert dict(world_space.known_library)[moved.characteristics.name] == 1
        with pytest.raises(managym.AgentError, match="stale"):
            branch.execute_semantic_command_json(stale.to_json())
        frame = DecisionFrame.from_json(branch.semantic_decision_frame_json())
        command = Command("after-edit", frame.revision, frame.offers[0]["id"])
        raw = branch.snapshot().to_replay_json()
        cold = managym.GameSnapshot.from_replay_json(raw).restore()
        assert cold.state_digest() == branch.state_digest()
        assert (
            cold.semantic_decision_frame_json() == branch.semantic_decision_frame_json()
        )
        assert chooser(cold).toJSON() == branch_obs.toJSON()
        for live in (branch, cold):
            live.execute_semantic_command_json(command.to_json())
        assert cold.state_digest() == branch.state_digest()
        assert branch.decision_memory_counts()[frame.actor][0] > frozen[frame.actor][0]
        path = tmp_path / "edited.json"
        path.write_text(branch.snapshot().to_replay_json())
        record = read_record(path)
        intervention = record.games[0].interventions[0]
        assert isinstance(intervention, GameStateEdits)
        assert (
            intervention.model_dump()["edits"]
            == json.loads(raw)["interventions"][0]["edits"]
        )
        replay = walk(record)
        decisions = list(replay)
        assert replay.stop is not None and replay.stop.status == "interrupted", (
            replay.stop
        )
        assert decisions[-1].interventions[0] == intervention
        assert replay.env.state_digest() == branch.state_digest()

    assert env.snapshot().to_replay_json() == before


def test_edit_errors_leave_the_boundary_and_journal_intact(
    blocking_game: managym.Env,
) -> None:
    env = blocking_game
    obs = chooser(env)
    root = env.snapshot()
    before = root.to_replay_json()
    focal = obs.action_space.actions[0].focus[0]
    edit = managym.GameStateEdit
    life = edit.set_life(obs.agent.player_index, 7)
    assert env.edit_game_state([]).toJSON() == obs.toJSON()
    for bad, message in (
        (edit.set_damage(999_999, 1), "unknown permanent"),
        (edit.set_tapped(focal, True), "current declarer ineligible"),
    ):
        with pytest.raises(managym.AgentError, match=message):
            env.edit_game_state([life, bad])
        assert env.snapshot().to_replay_json() == before
    with pytest.raises(managym.AgentError, match="forced_first_action"):
        root.restore(
            managym.RestoreOptions.exact(forced_first_action=0, game_state_edits=[life])
        )
    with pytest.raises(managym.AgentError, match="nonnegative"):
        edit.set_damage(focal, -1)
    with pytest.raises(managym.AgentError, match="nonnegative"):
        edit.set_counters(focal, "stun", -1)
    with pytest.raises(managym.AgentError, match="unknown counter"):
        edit.set_counters(focal, "missing", 2)
    with pytest.raises(managym.AgentError, match="unknown variant"):
        edit.move_permanent(focal, to="missing")  # type: ignore[arg-type]
    with pytest.raises(managym.AgentError, match="player"):
        edit.set_life(-1, 7)
    with pytest.raises(managym.AgentError, match="before reset"):
        managym.Env().edit_game_state([life])


def check_vector_restore(
    players: managym.GameSetup,
    root: managym.GameSnapshot,
    options: managym.RestoreOptions,
    scalar: managym.Env,
) -> GameInputs:
    """Load the same branch in a vector slot and advance both by one action."""
    with closing(
        RecordedVectorEnv(num_envs=1, decision_memory_include_own=True)
    ) as vector:
        vector.set_observation_layout(
            {
                "rewards": np.zeros(1),
                "terminated": np.zeros(1, dtype=np.uint8),
                "truncated": np.zeros(1, dtype=np.uint8),
            },
            layout=managym.ObservationLayout(),
        )
        vector.reset_all_into_buffers(players)
        [loaded] = vector.load_slots_into_buffers(
            [managym.SlotLoad.snapshot(0, root, options)]
        )
        assert loaded.source_digest == root.state_digest
        assert vector.native.state_digests() == [scalar.state_digest()]
        [loaded_obs] = vector.native.decision_observations([True])
        assert (
            loaded_obs is not None and loaded_obs.toJSON() == chooser(scalar).toJSON()
        )
        vector.step_into_buffers([0])
        scalar.step(0)
        assert vector.native.state_digests() == [scalar.state_digest()]
        return vector.game_inputs(0)


@pytest.fixture
def priority_game() -> managym.Env:
    env = managym.Env(seed=42, decision_memory=True, decision_memory_include_own=True)
    env.reset(setup())
    for _ in range(16):
        obs = chooser(env)
        if (
            obs.action_space.action_space_type == managym.ActionSpaceEnum.PRIORITY
            and any(p.characteristics.card_types.is_land for p in obs.agent_permanents)
        ):
            return env
        env.step(play_default(obs))
    pytest.fail("seeded game did not reach priority with a land")


def test_edited_priority_branch_loads_in_a_recorded_vector(
    priority_game: managym.Env,
) -> None:
    env = priority_game
    obs = chooser(env)
    root = env.snapshot()
    land = next(p for p in obs.agent_permanents if p.characteristics.card_types.is_land)
    edits = [managym.GameStateEdit.move_permanent(land.id)]
    options = managym.RestoreOptions.exact(game_state_edits=edits)
    scalar = root.restore(options)
    probe = env.clone_env()
    assert probe.edit_game_state(edits).toJSON() == chooser(scalar).toJSON()
    assert scalar.state_digest() == probe.state_digest()
    assert chooser(scalar).agent.zone_counts[managym.ZoneEnum.GRAVEYARD] == (
        obs.agent.zone_counts[managym.ZoneEnum.GRAVEYARD] + 1
    )

    inputs = check_vector_restore(setup(), root, options, scalar)
    [intervention] = inputs.interventions
    assert isinstance(intervention, GameStateEdits)
    assert intervention.at_action == len(inputs.actions) - 1


def test_battlefield_additions_round_trip_at_declare_attackers(tmp_path: Path) -> None:
    deck = {"Mountain": 24, "Gray Ogre": 10, "Hill Giant": 4, "Pacifism": 2}
    players = managym.GameSetup(
        [managym.PlayerConfig(str(seat), deck) for seat in (0, 1)]
    )
    env = managym.Env(seed=42, decision_memory=True, decision_memory_include_own=True)
    env.reset(players)
    for _ in range(150):
        obs = chooser(env)
        if (
            obs.action_space.action_space_type
            == managym.ActionSpaceEnum.DECLARE_ATTACKER
        ):
            hand_names = {
                card.characteristics.name
                for card in obs.agent_cards
                if card.zone == managym.ZoneEnum.HAND
            }
            host = next(
                (
                    p
                    for p in obs.opponent_permanents
                    if p.characteristics.card_types.is_creature
                ),
                None,
            )
            if host is not None and {"Gray Ogre", "Pacifism"} <= hand_names:
                break
            env.step(
                next(
                    i for i, a in enumerate(obs.action_space.actions) if not a.declared
                )
            )
        else:
            env.step(play_default(obs))
    else:
        pytest.fail("seeded game did not reach attackers with the cards for the edit")

    root = env.snapshot()
    before = root.to_replay_json()
    edit = managym.GameStateEdit
    seat = obs.agent.player_index
    land = next(p for p in obs.agent_permanents if p.characteristics.card_types.is_land)
    edits = [
        edit.create_token("token.spirit", seat),
        edit.move_to_battlefield(seat, "Gray Ogre", "hand", tapped=True),
        edit.move_to_battlefield(
            obs.opponent.player_index,
            "Hill Giant",
            "library",
            controller=seat,
            ready=False,
        ),
        edit.move_to_battlefield(seat, "Pacifism", zone="hand", attached_to=host.id),
        edit.move_permanent(land.id),
    ]
    with pytest.raises(managym.AgentError, match="attachment"):
        env.edit_game_state([*edits, edit.move_permanent(host.id)])
    assert env.state_digest() == root.state_digest
    assert env.snapshot().to_replay_json() == before

    probe = env.clone_env()
    updated = probe.edit_game_state(edits)
    assert (
        updated.action_space.action_space_type
        == managym.ActionSpaceEnum.DECLARE_ATTACKER
    )
    previous_ids = {p.id for p in obs.agent_permanents}
    added = {
        p.characteristics.name: p
        for p in updated.agent_permanents
        if p.id not in previous_ids
    }
    assert set(added) == {"Spirit Token", "Gray Ogre", "Hill Giant", "Pacifism"}
    spirit = added["Spirit Token"]
    assert spirit.is_token and not spirit.tapped and not spirit.is_summoning_sick
    assert not spirit.entered_this_turn
    ogre = added["Gray Ogre"]
    assert ogre.object_id in {
        card.id
        for card in obs.agent_cards
        if card.zone == managym.ZoneEnum.HAND
        and card.characteristics.name == "Gray Ogre"
    }
    assert ogre.tapped
    giant = added["Hill Giant"]
    assert giant.owner_id == obs.opponent.player_index and giant.controller_id == seat
    assert giant.is_summoning_sick and giant.entered_this_turn and not giant.tapped
    assert added["Pacifism"].attached_to == host.id
    assert updated.agent.zone_counts[managym.ZoneEnum.HAND] == (
        obs.agent.zone_counts[managym.ZoneEnum.HAND] - 2
    )
    assert updated.opponent.zone_counts[managym.ZoneEnum.LIBRARY] == (
        obs.opponent.zone_counts[managym.ZoneEnum.LIBRARY] - 1
    )
    assert updated.decision_memory_json() == obs.decision_memory_json()

    branch = root.restore(managym.RestoreOptions.exact(game_state_edits=edits))
    assert branch.state_digest() == probe.state_digest()
    raw = branch.snapshot().to_replay_json()
    cold = managym.GameSnapshot.from_replay_json(raw).restore()
    assert cold.state_digest() == branch.state_digest()
    assert chooser(cold).toJSON() == updated.toJSON()
    attackers = set()
    while (
        current := chooser(branch)
    ).action_space.action_space_type == managym.ActionSpaceEnum.DECLARE_ATTACKER:
        actions = current.action_space.actions
        attackers.update(a.focus[0] for a in actions if a.declared)
        decline = next(i for i, a in enumerate(actions) if not a.declared)
        branch.step(decline)
        cold.step(decline)
    assert spirit.id in attackers
    assert not {ogre.id, giant.id} & attackers
    assert cold.state_digest() == branch.state_digest()

    path = tmp_path / "battlefield.json"
    path.write_text(branch.snapshot().to_replay_json())
    record = read_record(path)
    [intervention] = record.games[0].interventions
    assert isinstance(intervention, GameStateEdits)
    assert [item.kind for item in intervention.edits] == [
        "create_token",
        "move_to_battlefield",
        "move_to_battlefield",
        "move_to_battlefield",
        "move_permanent",
    ]
    assert intervention.model_dump() == json.loads(raw)["interventions"][0]
    replay = walk(record, capture_cards=True)
    for _ in replay:
        pass
    assert replay.stop is not None and replay.stop.status == "interrupted"
    assert replay.env.state_digest() == branch.state_digest()
    cards = replay.cards()
    assert {
        ("Spirit Token", None, "Battlefield"),
        ("Gray Ogre", "Hand", "Battlefield"),
        ("Hill Giant", "Library", "Battlefield"),
        ("Pacifism", "Hand", "Battlefield"),
        ("Mountain", "Battlefield", "Graveyard"),
    } <= {
        (move.card.name, move.from_, move.card.zone)
        for move in cards.capture.moves
        if move.cause == "move"
    }
    assert any(
        row.name == "Spirit Token" and row.seat == seat for row in reduce_cards(cards)
    )

    options = managym.RestoreOptions.determinize(seat, 19, game_state_edits=edits)
    sampled = root.restore(options)
    assert (
        json.loads(chooser(sampled).toJSON())["agent_permanents"]
        == json.loads(updated.toJSON())["agent_permanents"]
    )
    inputs = check_vector_restore(players, root, options, sampled)
    assert [
        item for item in inputs.interventions if isinstance(item, GameStateEdits)
    ] == [intervention]

    assert env.snapshot().to_replay_json() == before


@pytest.mark.parametrize(
    ("zone", "zone_id"),
    [
        ("graveyard", managym.ZoneEnum.GRAVEYARD),
        ("exile", managym.ZoneEnum.EXILE),
    ],
)
def test_move_to_battlefield_from_public_zone(
    priority_game: managym.Env,
    zone: Literal["graveyard", "exile"],
    zone_id: managym.ZoneEnum,
) -> None:
    env = priority_game
    obs = chooser(env)
    land = next(p for p in obs.agent_permanents if p.characteristics.card_types.is_land)
    edit = managym.GameStateEdit
    seat = obs.agent.player_index
    name = land.characteristics.name
    outside = env.edit_game_state([edit.move_permanent(land.id, to=zone)])
    move = edit.move_to_battlefield(seat, name, zone)
    before = env.snapshot().to_replay_json()
    with pytest.raises(managym.AgentError, match=f"no .* in player {seat}'s {zone}"):
        env.edit_game_state([move, move])
    assert env.snapshot().to_replay_json() == before
    updated = env.edit_game_state([move])
    assert updated.agent.zone_counts[zone_id] == outside.agent.zone_counts[zone_id] - 1
    returned = next(
        p for p in updated.agent_permanents if p.object_id == land.object_id
    )
    assert returned.id != land.id


def test_automatic_source_replaces_the_hidden_hand_card_before_determinize(
    tmp_path: Path,
) -> None:
    players = managym.GameSetup(
        [
            managym.PlayerConfig("a", {"Mountain": 40}),
            managym.PlayerConfig(
                "b", {"Mountain": 38, "Hill Giant": 1, "Gray Ogre": 1}
            ),
        ]
    )
    env = managym.Env(seed=2, decision_memory_include_own=True)
    env.reset(players)
    for _ in range(2):
        env.step(0)
    before = chooser(env)
    assert before.action_space.action_space_type == managym.ActionSpaceEnum.PRIORITY
    assert before.agent.player_index == 0
    hand = managym.ZoneEnum.HAND
    library = managym.ZoneEnum.LIBRARY
    opponent_hand = {
        card.id: card.characteristics.name
        for card in env.observation_for_player(1).agent_cards
        if card.zone == hand
    }
    [ogre] = [card_id for card_id, name in opponent_hand.items() if name == "Gray Ogre"]
    root = env.snapshot()

    edit = managym.GameStateEdit.move_to_battlefield
    with pytest.raises(managym.AgentError, match="no .* in player 1's library"):
        root.restore(
            managym.RestoreOptions.determinize(
                0, 19, game_state_edits=[edit(1, "Gray Ogre", "library")]
            )
        )
    edits = [edit(1, "Gray Ogre")]
    exact = root.restore(managym.RestoreOptions.exact(game_state_edits=edits))
    new_hand = {
        card.id: card.characteristics.name
        for card in exact.observation_for_player(1).agent_cards
        if card.zone == hand
    }
    assert opponent_hand.keys() - new_hand.keys() == {ogre}
    [replacement] = new_hand.keys() - opponent_hand.keys()

    options = managym.RestoreOptions.determinize(0, 19, game_state_edits=edits)
    sampled = root.restore(options)
    for branch in (exact, sampled):
        edited = chooser(branch)
        [permanent] = edited.opponent_permanents
        assert permanent.characteristics.name == "Gray Ogre"
        assert edited.opponent.zone_counts[hand] == before.opponent.zone_counts[hand]
        assert (
            edited.opponent.zone_counts[library]
            == before.opponent.zone_counts[library] - 1
        )
        raw = branch.snapshot().to_replay_json()
        assert (
            managym.GameSnapshot.from_replay_json(raw).state_digest
            == branch.state_digest()
        )

    path = tmp_path / "hand-replacement.json"
    path.write_text(exact.snapshot().to_replay_json())
    replay = walk(read_record(path), capture_cards=True)
    for _ in replay:
        pass
    entry, refill = replay.cards().capture.moves[-2:]
    assert (entry.card.name, entry.from_, entry.card.zone) == (
        "Gray Ogre",
        "Hand",
        "Battlefield",
    )
    assert (refill.card.name, refill.from_, refill.card.zone, refill.cause) == (
        new_hand[replacement],
        "Library",
        "Hand",
        "selection",
    )

    inputs = check_vector_restore(players, root, options, sampled)
    [intervention] = [
        item for item in inputs.interventions if isinstance(item, GameStateEdits)
    ]
    [move] = intervention.edits
    assert move.kind == "move_to_battlefield"
    assert move.zone is None
    journal = json.loads(path.read_text())
    [wire_edit] = journal["interventions"][-1]["edits"]
    assert wire_edit["zone"] is None


@pytest.fixture
def hand_refill_game() -> managym.Env:
    env = managym.Env(seed=1)
    env.reset(
        managym.GameSetup(
            [
                managym.PlayerConfig("a", {"Mountain": 40}),
                managym.PlayerConfig("b", {"Gray Ogre": 1, "Hill Giant": 7}),
            ]
        )
    )
    for _ in range(2):
        env.step(0)
    assert chooser(env).agent.player_index == 0
    move = managym.GameStateEdit.move_to_battlefield
    env.edit_game_state([move(1, "Hill Giant", "hand")] * 6)
    opponent = env.observation_for_player(1)
    assert [
        card.characteristics.name
        for card in opponent.agent_cards
        if card.zone == managym.ZoneEnum.HAND
    ] == ["Gray Ogre"]
    assert opponent.agent.zone_counts[managym.ZoneEnum.LIBRARY] == 1
    return env


@pytest.mark.parametrize("zone", [None, "library"])
def test_hand_refill_leaves_the_last_library_card_for_later_edits(
    hand_refill_game: managym.Env, zone: Literal["library"] | None
) -> None:
    env = hand_refill_game
    old_ids = {p.id for p in chooser(env).opponent_permanents}
    move = managym.GameStateEdit.move_to_battlefield
    updated = env.edit_game_state([move(1, "Gray Ogre"), move(1, "Hill Giant", zone)])
    assert {
        p.characteristics.name
        for p in updated.opponent_permanents
        if p.id not in old_ids
    } == {"Gray Ogre", "Hill Giant"}
    assert updated.opponent.zone_counts[managym.ZoneEnum.HAND] == 0
    assert updated.opponent.zone_counts[managym.ZoneEnum.LIBRARY] == 0
    raw = env.snapshot().to_replay_json()
    assert managym.GameSnapshot.from_replay_json(raw).state_digest == env.state_digest()


@pytest.mark.parametrize("bottom_first", [True, False])
def test_hand_refill_leaves_a_card_bottomed_in_the_same_batch(
    hand_refill_game: managym.Env, bottom_first: bool
) -> None:
    env = hand_refill_game
    edit = managym.GameStateEdit
    before = env.edit_game_state([edit.move_to_battlefield(1, "Hill Giant", "library")])
    assert before.opponent.zone_counts[managym.ZoneEnum.LIBRARY] == 0
    giant = before.opponent_permanents[0]
    bottom = edit.move_permanent(giant.id, to="library_bottom")
    take_hand = edit.move_to_battlefield(1, "Gray Ogre")
    edits = [bottom, take_hand] if bottom_first else [take_hand, bottom]
    updated = env.edit_game_state(edits)
    assert updated.opponent.zone_counts[managym.ZoneEnum.HAND] == 0
    assert updated.opponent.zone_counts[managym.ZoneEnum.LIBRARY] == 1
    assert giant.id not in {p.id for p in updated.opponent_permanents}
    assert any(
        p.characteristics.name == "Gray Ogre" for p in updated.opponent_permanents
    )
    raw = env.snapshot().to_replay_json()
    assert managym.GameSnapshot.from_replay_json(raw).state_digest == env.state_digest()


def test_token_definitions_describe_same_name_tokens_by_key() -> None:
    tokens = {row["key"]: row for row in managym.token_definitions()}
    assert tokens.keys() == {
        row["key"]
        for row in managym.content_pool("world")["definitions"]
        if row["kind"] == "token"
    }
    spirit, plain, flying = (
        tokens[f"token.{key}"] for key in ("spirit", "plain_spirit", "flying_spirit")
    )
    assert spirit["name"] == plain["name"] == flying["name"] == "Spirit Token"
    assert "non-Spirit" in spirit["text_box"]
    assert plain["text_box"] == ""
    assert flying["colors"] == ["W"]
    assert flying["keywords"] == ["flying"]
    assert flying["types"] == ["Creature"]
    assert flying["subtypes"] == ["Spirit"]
    assert (flying["power"], flying["toughness"]) == (1, 1)
    assert tokens["token.treasure"]["power"] is None
    for token in tokens.values():
        managym.GameStateEdit.create_token(token["key"], 0)


def test_battlefield_edit_constructor_errors() -> None:
    edit = managym.GameStateEdit
    for key in ("Spirit Token", "lea.gray_ogre"):
        with pytest.raises(managym.AgentError, match="unknown token key"):
            edit.create_token(key, 0)
    with pytest.raises(managym.AgentError, match="controller"):
        edit.create_token("token.spirit", -1)
    with pytest.raises(managym.AgentError, match="controller"):
        edit.move_to_battlefield(0, "Gray Ogre", controller=2)
    with pytest.raises(managym.AgentError, match="player"):
        edit.move_to_battlefield(2, "Gray Ogre")
    with pytest.raises(managym.AgentError, match="controller"):
        edit.move_to_battlefield(1, "Gray Ogre", controller=-1)
    for zone in ("stack", "hand_or_library"):
        with pytest.raises(managym.AgentError, match="invalid zone"):
            edit.move_to_battlefield(1, "Gray Ogre", zone)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("name", "attached_to", "message"),
    [
        ("lea.gray_ogre", None, "unknown card"),
        ("Gray Oger", None, "unknown card"),
        ("Spirit Token", None, "unknown card"),
        ("Avatar Kyoshi", None, "not a front-face card"),
        ("Ragnarok, Divine Deliverance", None, "not a front-face card"),
        ("Lightning Bolt", None, "cannot enter the battlefield"),
        ("Sozin's Comet", None, "cannot enter the battlefield"),
        ("Pacifism", None, "an Aura requires attached_to"),
        ("Gray Ogre", 7, "attached_to requires an Aura"),
    ],
)
def test_move_to_battlefield_validates_card_at_construction(
    name: str, attached_to: int | None, message: str
) -> None:
    with pytest.raises(managym.AgentError, match=message):
        managym.GameStateEdit.move_to_battlefield(0, name, attached_to=attached_to)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        ({"kind": "set_tapped", "permanent": 42, "tapped": 1}, "valid boolean"),
        (
            {
                "kind": "create_token",
                "key": "token.spirit",
                "controller": "0",
                "ready": True,
                "tapped": False,
            },
            "valid integer",
        ),
        (
            {
                "kind": "move_to_battlefield",
                "player": 0,
                "name": "Gray Ogre",
                "zone": "hand",
                "controller": None,
                "ready": 1,
                "tapped": False,
            },
            "valid boolean",
        ),
        (
            {
                "kind": "move_to_battlefield",
                "player": 0,
                "name": "Gray Ogre",
                "zone": "hand_or_library",
                "ready": True,
                "tapped": False,
            },
            "Input should be",
        ),
        (
            {
                "kind": "move_to_battlefield",
                "player": 0,
                "name": "Gray Ogre",
                "zone": "library",
                "ready": True,
                "tapped": False,
                "owner": 1,
            },
            "Extra inputs",
        ),
        ({"kind": "add_to_battlefield", "card": 42}, "union_tag_invalid"),
        (
            {"kind": "add_from_library", "player": 0, "name": "Gray Ogre"},
            "union_tag_invalid",
        ),
    ],
)
def test_game_state_edits_record_rejects_untyped_payloads(
    edit: dict[str, str | int | bool | None], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        GameStateEdits.model_validate(
            {
                "op": "game_state_edits",
                "at_action": 0,
                "edits": [edit],
            }
        )


def test_edits_read_as_their_constructor_calls() -> None:
    edits = [
        managym.GameStateEdit.move_permanent(42, to="library_bottom"),
        managym.GameStateEdit.set_tapped(7, True),
        managym.GameStateEdit.set_damage(7, 3),
        managym.GameStateEdit.set_counters(7, "plus_one_plus_one", 2),
        managym.GameStateEdit.set_life(1, 5),
        managym.GameStateEdit.create_token("token.spirit", 0),
        managym.GameStateEdit.move_to_battlefield(0, "Pacifism", "hand", attached_to=7),
        managym.GameStateEdit.move_to_battlefield(
            1,
            "Bender's Waterskin",
            None,
            controller=0,
            ready=False,
            tapped=True,
        ),
        managym.GameStateEdit.clear_hand(0),
        managym.GameStateEdit.move_card(0, "Hill Giant", to="hand", zone="library"),
        managym.GameStateEdit.move_card(1, "Gray Ogre", to="graveyard"),
        managym.GameStateEdit.move_card(0, "Mountain", to="exile", zone="library"),
        managym.GameStateEdit.move_card(
            1, "Mountain", to="library_bottom", zone="library"
        ),
    ]
    namespace = {"GameStateEdit": managym.GameStateEdit}
    for edit in edits:
        assert eval(repr(edit), namespace) == edit
    move = managym.GameStateEdit.move_to_battlefield
    assert move(1, "Gray Ogre") == move(1, "Gray Ogre", None)
    assert managym.GameStateEdit.set_life(1, 5) != managym.GameStateEdit.set_life(0, 5)
    assert len(set(edits + edits)) == len(edits)


def test_clear_hand_and_move_card_round_trip_and_validate(tmp_path: Path) -> None:
    env = managym.Env(seed=7)
    obs, _ = env.reset(setup())
    while obs.turn.turn_number == 0:
        obs, *_ = env.step(0)

    edit = managym.GameStateEdit
    with pytest.raises(
        managym.AgentError, match="cannot move a card from hand to hand"
    ):
        edit.move_card(0, "Hill Giant", to="hand", zone="hand")
    with pytest.raises(managym.AgentError, match="unknown variant"):
        edit.move_card(0, "Hill Giant", to="missing")  # type: ignore[arg-type]
    with pytest.raises(managym.AgentError, match="player"):
        edit.clear_hand(2)

    obs = env.edit_game_state([edit.clear_hand(0), edit.clear_hand(1)])
    assert obs.agent.zone_counts[managym.ZoneEnum.HAND] == 0
    assert obs.opponent.zone_counts[managym.ZoneEnum.HAND] == 0

    obs = env.edit_game_state(
        [
            edit.move_card(0, "Hill Giant", to="hand", zone="library"),
            edit.move_card(0, "Gray Ogre", to="graveyard", zone="library"),
            edit.move_card(0, "Mountain", to="exile", zone="library"),
            edit.move_card(1, "Hill Giant", to="library_bottom", zone="library"),
        ]
    )
    assert [
        c.characteristics.name
        for c in obs.agent_cards
        if c.zone == managym.ZoneEnum.HAND
    ] == ["Hill Giant"]
    assert obs.agent.zone_counts[managym.ZoneEnum.GRAVEYARD] == 1
    assert obs.agent.zone_counts[managym.ZoneEnum.EXILE] == 1

    raw = env.snapshot().to_replay_json()
    cold = managym.GameSnapshot.from_replay_json(raw).restore()
    assert cold.state_digest() == env.state_digest()
    path = tmp_path / "hand_setup.json"
    path.write_text(raw)
    record = read_record(path)
    assert len(record.games[0].interventions) == 2
    replay = walk(record)
    list(replay)
    assert replay.stop is not None and replay.stop.status == "interrupted"
    assert replay.env.state_digest() == env.state_digest()
