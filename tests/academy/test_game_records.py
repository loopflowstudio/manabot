"""Managym records open as closed Academy recordings without a bot provider."""

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

import managym
from managym.academy import server, trace
from managym.academy.launch import read_games
from managym.academy.watch import import_game, import_record
from managym.decision import Command, DecisionFrame
from managym.recording import (
    RecordedVectorEnv,
    ScalarCapture,
    read_record,
    runtime_identities,
)
from managym.replay import walk
from tests.academy.recordings import choice_at, recording_index
from tests.fixtures.recorded_commands import record_until_object_candidate


@pytest.mark.parametrize("vector", [False, True])
def test_mixed_disclosure_record_replays_and_imports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, vector: bool
) -> None:
    from managym.recording import read_records

    monkeypatch.setattr(trace, "TRACES_DIR", tmp_path / "traces")
    setup = managym.GameSetup(
        [managym.PlayerConfig(name=str(i), decklist={"Mountain": 12}) for i in (0, 1)],
        decklists="mixed",
    )
    path = tmp_path / "games.jsonl"
    if vector:
        capture = RecordedVectorEnv(num_envs=1, seed=7, games_path=path)
        capture.reset_all(setup)
        for _ in range(1000):
            if capture.step([0])[0][2]:
                break
        else:
            raise AssertionError("bounded fixture did not complete")
        capture.reset_all(setup)
        capture.step([0])
        capture.close()
    else:
        scalar = ScalarCapture(seed=7, games_path=path)
        env = managym.Env(seed=7)
        scalar.reset(env, setup)
        scalar.step(env, 0)
        scalar.close()
    records = list(read_records(path))
    assert len(records) == (2 if vector else 1)
    for record in records:
        game = record.games[0]
        expected = managym.resolve_decklists(setup, game.seed)
        assert {player.disclosure for player in game.players} == {expected}
        replay = walk(record)
        assert len(list(replay)) == len(game.actions)
        assert replay.stop is not None
        assert game.end is not None
        assert replay.stop.status == game.end.status
        imported = import_game(record.model_dump(mode="json", by_alias=True))
        assert imported["id"] not in server.LIVE_GAMES


def test_interrupted_record_import_is_closed_and_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trace, "TRACES_DIR", tmp_path / "traces")
    players = [
        managym.PlayerConfig(name=str(i), decklist={"Mountain": 12}) for i in (0, 1)
    ]
    path = tmp_path / "game.jsonl"
    env = managym.Env(seed=7)
    capture = ScalarCapture(
        seed=7,
        games_path=path,
        context={
            "source_kind": "training",
            "players": ["private-label-0", "private-label-1"],
        },
    )
    capture.reset(env, players)
    capture.step(env, 0, annotation={"value": 0.31})
    capture.close()
    selected = read_games(path)[0]
    imported = import_game(selected._record)
    assert imported["stop"] == "interrupted"
    from managym.academy.attempts import AttemptStore

    retained = AttemptStore(trace.TRACES_DIR / "play.sqlite").load(imported["id"])
    assert retained["recording_import"]["stop"]["status"] == "interrupted"
    assert "stop" not in retained["config"]["opponent"]
    assert imported["id"] not in server.LIVE_GAMES
    shown = choice_at(imported["id"], 0)
    assert [
        player["name"] for player in recording_index(imported["id"])["players"]
    ] == ["0", "1"]
    assert recording_index(imported["id"])["source_kind"] == "training"
    assert shown["outputs"]["value"] == 0.31
    assert recording_index(imported["id"])["winner"] is None
    assert imported["id"] not in server.LIVE_GAMES
    # The launcher opens the recording in a browser that holds no credential.
    anonymous = TestClient(server.app).get(f"/api/traces/{imported['id']}/recording")
    assert anonymous.status_code == 200, anonymous.text
    assert "private-label" not in anonymous.text
    assert "private-label" not in json.dumps(shown)


def test_retained_exposure_receipt_opens_without_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trace, "TRACES_DIR", tmp_path / "traces")
    vector = managym.VectorEnv(num_envs=1, seed=7)
    vector.enable_exposure_capture()
    vector.reset_all(
        [managym.PlayerConfig(name=str(i), decklist={"Mountain": 12}) for i in (0, 1)]
    )
    for _ in range(1000):
        result = vector.step([0])
        if result[0][2]:
            break
    else:
        raise AssertionError("bounded fixture did not complete")
    game = json.loads(vector.current_exposure([True])[0])
    receipt = {
        "schema": "training-exposure-v1",
        "phase": "training",
        "stream": 0,
        "game": game,
        "skip_trivial": True,
        "identities": runtime_identities(),
        "context": {},
        "seconds": 0,
    }
    path = tmp_path / "receipt.jsonl"
    path.write_text(json.dumps(receipt) + "\n")
    imported = import_game(read_games(path)[0]._record)
    assert imported["stop"] == "complete"
    assert imported["id"] not in server.LIVE_GAMES


def test_diverged_transition_never_persists_its_consequences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trace, "TRACES_DIR", tmp_path / "traces")
    path = tmp_path / "game.jsonl"
    env = managym.Env(seed=7)
    capture = ScalarCapture(seed=7, games_path=path)
    capture.reset(
        env,
        [managym.PlayerConfig(name=str(i), decklist={"Mountain": 12}) for i in (0, 1)],
    )
    capture.step(env, 0)
    capture.step(env, 0)
    capture.step(env, 0)
    capture.close()
    record = read_record(path)
    record.games[0].digests[2] = "edited-next-state"
    imported = import_record(record)
    assert imported["stop"] == "diverged"
    assert choice_at(imported["id"], 0)["decision"] is not None
    assert recording_index(imported["id"])["winner"] is None
    assert imported["id"] not in server.LIVE_GAMES


@pytest.mark.parametrize(
    "policies",
    [("agent", "heuristic:64"), ("heuristic:64", "agent"), ("random", "agent")],
)
def test_native_vector_game_replay_keeps_both_acting_views(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    policies: tuple[str, str],
) -> None:
    agent = policies.index("agent")
    monkeypatch.setattr(trace, "TRACES_DIR", tmp_path / "traces")
    path = tmp_path / "native.jsonl"
    setup = managym.GameSetup(
        [
            managym.PlayerConfig("Red", {"Mountain": 8, "Gray Ogre": 4}),
            managym.PlayerConfig("White", {"Plains": 8, "Savannah Lions": 4}),
        ],
        decklists="closed",
    )
    capture = RecordedVectorEnv(
        num_envs=1,
        seed=7,
        games_path=path,
        player_policies=policies,
        context={"source_kind": "evaluation"},
    )
    capture.reset_all(setup)
    for _ in range(100):
        _, _, done, _, _ = capture.step([0], annotations=[{"value": 0.25}])[0]
        if done:
            break
    else:
        pytest.fail("native-seat fixture did not end")
    capture.close()
    record = read_record(path)
    replay = walk(record, capture_cards=True)
    decision_count = sum(1 for _ in replay)
    exposure = replay.cards().capture.exposure
    assert exposure is not None
    client = TestClient(server.app)
    response = client.post(
        "/api/watch/import",
        content=path.read_bytes(),
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 200, response.text
    imported = response.json()
    trace_id = imported["id"]
    assert imported["stop"] == "complete"
    assert imported["count"] == len(exposure.choices) > decision_count > 2
    assert trace_id not in server.LIVE_GAMES

    recorded, _ = server._recording_read(trace_id)
    positions = [
        position for position in recorded.positions if position.kind == "choice"
    ]
    for position, choice in zip(positions, exposure.choices, strict=True):
        decision = recorded.read(position.key)["decision"]
        assert (decision["viewer"], decision["offer_id"]) == (
            choice.actor,
            choice.selected,
        )
    end = record.games[0].end
    assert end is not None and recorded.payload["winner"] == end.winner

    first = choice_at(trace_id, 0)
    assert first["decision"]["viewer"] == 0
    agent_ordinals = [
        i for i, choice in enumerate(exposure.choices) if choice.actor == agent
    ]
    assert choice_at(trace_id, agent_ordinals[0])["outputs"]["value"] == 0.25
    native_ordinal = next(
        position.event_index
        for position in reversed(positions)
        if recorded.metadata(position)["actor"] != agent
    )
    native = choice_at(trace_id, native_ordinal)
    assert recording_index(trace_id)["source_kind"] == "evaluation"
    assert native["outputs"]["unavailable"] == "not retained"
    assert native["observation"]["agent"]["player_index"] == 1 - agent
    assert native["observation"]["opponent"]["hand"] == []
    assert native["history"]
    assert all(event["seq"] < native["cursor"] for event in native["history"])
    spectator = choice_at(trace_id, native_ordinal, reveal=True)
    assert spectator["decision"] == native["decision"]
    assert spectator["history"] == native["history"]
    assert (
        client.get(f"/api/traces/{trace_id}/positions/{native['key']}").json()["viewer"]
        == 1 - agent
    )

    # Corrupt the second transition's target boundary. Its automatic reply
    # must disappear with the unverified external action.
    record.games[0].digests[2] = "edited-next-state"
    rejected = import_record(record)
    assert rejected["stop"] == "diverged"
    assert rejected["count"] == agent_ordinals[1]
    replay_index = client.get(f"/api/traces/{rejected['id']}/recording")
    assert replay_index.status_code == 200, replay_index.text
    assert replay_index.json()["record_stop"]["index"] == rejected["count"]
    prefix = walk(record, capture_choices=True)
    assert len(list(prefix)) == 1
    assert prefix.stop is not None and prefix.stop.index == 1
    assert prefix.choices() == [
        (choice.actor, choice.selected)
        for choice in exposure.choices[: rejected["count"]]
    ]


@pytest.mark.parametrize("edit", ["determinize", "move_permanent"])
def test_native_record_imports_after_card_state_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edit: str
) -> None:
    monkeypatch.setattr(trace, "TRACES_DIR", tmp_path / "traces")
    env = managym.Env(seed=7, player_policies=("agent", "heuristic:64"))
    obs, _ = env.reset(
        [managym.PlayerConfig(str(i), {"Mountain": 8, "Gray Ogre": 4}) for i in (0, 1)]
    )
    for _ in range(8):
        land = next(
            (
                i
                for i, action in enumerate(obs.action_space.actions)
                if action.action_type == managym.ActionEnum.PRIORITY_PLAY_LAND
            ),
            None,
        )
        obs, *_ = env.step(0 if land is None else land)
        if land is not None:
            break
    else:
        pytest.fail("seeded game did not reach a land play")
    if edit == "determinize":
        env.determinize(seed=35, perspective=obs.agent.player_index)
        marker = "determinize"
    else:
        permanent = obs.agent_permanents[0]
        env.edit_game_state(
            [managym.GameStateEdit.move_permanent(permanent.id, to="library_bottom")]
        )
        marker = "game_state_edits"
    env.step(0)

    imported = import_game(json.loads(env.snapshot().to_replay_json()))
    assert imported["stop"] == "interrupted"
    assert imported["count"] > 2
    recording, _ = server._recording_read(imported["id"])
    assert [
        kinds
        for position in recording.positions
        if position.kind == "choice"
        and (kinds := recording.metadata(position)["branched"])
    ] == [[marker]]


@pytest.mark.parametrize("branch_op", ["reseed", "determinize"])
@pytest.mark.parametrize("trailing_force", [False, True])
def test_native_random_replay_preserves_rng_and_marks_forced_branch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    branch_op: str,
    trailing_force: bool,
) -> None:
    monkeypatch.setattr(trace, "TRACES_DIR", tmp_path / "traces")
    env = managym.Env(seed=42, player_policies=("random", "heuristic"))
    env.reset(
        [managym.PlayerConfig(str(i), {"Mountain": 8, "Gray Ogre": 4}) for i in (0, 1)]
    )
    env.step(None)
    options = (
        managym.RestoreOptions.exact(reseed=35, forced_first_action=0)
        if branch_op == "reseed"
        else managym.RestoreOptions.determinize(1, 35, forced_first_action=0)
    )
    branch = env.snapshot().restore(options)
    if not trailing_force:
        branch.step(None)
    imported = import_game(json.loads(branch.snapshot().to_replay_json()))
    assert imported["stop"] == "interrupted"
    assert imported["count"] == (2 if trailing_force else 3)
    recording, _ = server._recording_read(imported["id"])
    choices = [
        position for position in recording.positions if position.kind == "choice"
    ]
    assert [recording.metadata(position)["branched"] for position in choices] == (
        [None, [branch_op]] if trailing_force else [None, [branch_op], None]
    )
    assert [choice_at(imported["id"], i)["decision"]["viewer"] for i in (0, 1)] == [
        0,
        1,
    ]


def test_native_opening_preserves_the_external_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trace, "TRACES_DIR", tmp_path / "traces")
    env = managym.Env(seed=7, player_policies=("random", "agent"))
    env.reset(
        [managym.PlayerConfig(str(i), {"Mountain": 8, "Gray Ogre": 4}) for i in (0, 1)]
    )
    frame = DecisionFrame.from_json(env.semantic_decision_frame_json())
    command = Command("after-native-opening", frame.revision, frame.offers[-1]["id"])
    env.execute_semantic_command_json(command.to_json())
    imported = import_game(json.loads(env.snapshot().to_replay_json()))

    recording, _ = server._recording_read(imported["id"])
    assert imported["stop"] == "interrupted"
    *opening, external = [
        recording.read(position.key)["decision"]
        for position in recording.positions
        if position.kind == "choice"
    ]
    assert opening and all(choice["viewer"] == 0 for choice in opening)
    assert external["viewer"] == 1 and external["offer_id"] == command.offer_id
    assert (
        recording.payload["events"][-1]["decision"]["native_command"]
        == command.to_json()
    )


def test_original_command_import_and_stale_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trace, "TRACES_DIR", tmp_path / "traces")
    path = tmp_path / "commands.jsonl"
    env = managym.Env(seed=23)
    capture = ScalarCapture(seed=23, games_path=path)
    frame, ordinal = record_until_object_candidate(env, capture)
    command = Command(
        "original-command",
        frame.revision,
        frame.offers[0]["id"],
        object_preconditions=(frame.object_candidates[0],),
    )
    capture.command(env, command.to_json(), annotation={"value": 0.5})
    capture.close()
    record = read_record(path)
    imported = import_record(record)
    assert imported["stop"] == "interrupted"
    shown = choice_at(imported["id"], ordinal)
    assert shown["outputs"]["value"] == 0.5
    retained = server.trace_store.load_trace(imported["id"])
    assert (
        retained["events"][ordinal]["decision"]["native_command"] == command.to_json()
    )

    edited = json.loads(record.games[0].actions[-1])
    edited["expected_revision"] += 1
    record.games[0].actions[-1] = json.dumps(edited)
    rejected = import_record(record)
    assert rejected["stop"] == "diverged"
    assert len(server.trace_store.load_trace(rejected["id"])["events"]) == ordinal
    assert rejected["id"] not in server.LIVE_GAMES


def test_journal_listing_projects_the_complete_file(tmp_path: Path) -> None:
    from managym.recording import records_from_source

    path = tmp_path / "journal.jsonl"
    capture = ScalarCapture(seed=7, journal_path=path)
    env = managym.Env(seed=7)
    capture.reset(
        env,
        [managym.PlayerConfig(name=str(i), decklist={"Mountain": 12}) for i in (0, 1)],
    )
    capture.step(env, 0)
    capture.close()
    rows = read_games(path)
    assert len(rows) == 1
    row = rows[0]
    assert (row.seed, row.stream, row.players, row.decisions, row.ended) == (
        7,
        0,
        ("0", "1"),
        1,
        "interrupted",
    )
    assert row.digest == read_record(path).sha256
    checkpoint = json.loads(path.read_text().splitlines()[0])
    with pytest.raises(ValueError, match="complete file"):
        records_from_source(checkpoint)


def test_malformed_native_row_never_falls_back_to_bot_import() -> None:
    with pytest.raises(ValueError):
        import_game({"schema": "managym-game-v1", "decisions": []})


def test_imported_state_edit_marks_the_verified_replay_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trace, "TRACES_DIR", tmp_path / "traces")
    env = managym.Env(seed=7)
    obs, _ = env.reset(
        [managym.PlayerConfig(str(seat), {"Mountain": 12}) for seat in (0, 1)]
    )
    for _ in range(8):
        if any(
            action.action_type == managym.ActionEnum.PRIORITY_PLAY_LAND
            for action in obs.action_space.actions
        ):
            break
        obs, *_ = env.step(0)
    else:
        pytest.fail("seeded game did not reach a land play")
    seat = obs.agent.player_index
    env.edit_game_state(
        [
            managym.GameStateEdit.create_token("token.spirit", seat),
            managym.GameStateEdit.move_to_battlefield(seat, "Mountain"),
        ]
    )
    env.step(0)

    imported = import_game(json.loads(env.snapshot().to_replay_json()))
    assert imported["stop"] == "interrupted"
    recording, _ = server._recording_read(imported["id"])
    marked = [
        kinds
        for position in recording.positions
        if position.kind == "choice"
        and (kinds := recording.metadata(position)["branched"])
    ]
    assert marked == [["game_state_edits"]]


def test_search_outputs_open_without_private_runner_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trace, "TRACES_DIR", tmp_path / "traces")
    path = tmp_path / "evaluation.jsonl"
    env = managym.Env(seed=7)
    capture = ScalarCapture(
        seed=7,
        games_path=path,
        context={
            "source_kind": "evaluation",
            "evaluation": {"token": "private-runner-context"},
        },
    )
    observation, _ = capture.reset(
        env, [managym.PlayerConfig(str(i), {"Mountain": 12}) for i in (0, 1)]
    )
    count = len(observation.action_space.actions)
    capture.step(
        env,
        0,
        annotation={
            "probabilities": [1 / count] * count,
            "search_scores": [0.25] * count,
            "belief": {
                "model": "physical",
                "digest": "public-summary",
                "condition_mass": 1.0,
                "sampled_worlds": 2,
            },
            "extra": {"evaluation": {"local_update_receipt": "private-search-receipt"}},
        },
    )
    capture.close()
    imported = import_game(read_record(path).model_dump(mode="json", by_alias=True))
    shown = choice_at(imported["id"], 0)
    assert shown["outputs"]["search_scores"] == [0.25] * count
    assert shown["outputs"]["belief"]["sampled_worlds"] == 2
    assert recording_index(imported["id"])["source_kind"] == "evaluation"
    public = json.dumps(shown)
    assert "private-search-receipt" not in public
    assert "private-runner-context" not in public


def test_journaled_clear_hand_and_move_card_setup_imports_in_academy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trace, "TRACES_DIR", tmp_path / "traces")
    deck = {"Mountain": 37, "Gray Ogre": 1, "Hill Giant": 1, "Lightning Bolt": 1}
    setup = managym.GameSetup(
        [managym.PlayerConfig("hero", deck), managym.PlayerConfig("villain", deck)]
    )
    env = managym.Env(seed=0)
    obs, _ = env.reset(setup)
    while obs.turn.turn_number == 0:
        obs, *_ = env.step(0)
    edit = managym.GameStateEdit
    env.edit_game_state([edit.clear_hand(0), edit.clear_hand(1)])
    env.edit_game_state(
        [
            edit.move_card(0, "Lightning Bolt", to="hand", zone="library"),
            edit.move_card(0, "Gray Ogre", to="graveyard", zone="library"),
            edit.move_to_battlefield(0, "Mountain", zone="library", ready=True),
            edit.set_life(1, 3),
        ]
    )
    env.step(0)
    imported = import_game(json.loads(env.snapshot().to_replay_json()))
    assert imported["stop"] == "interrupted"
    shown = inspect_watch(imported["id"], imported["count"] - 1)
    obs_view = shown["observation"]
    assert obs_view["opponent"]["life"] == 3
    assert [card["name"] for card in obs_view["agent"]["hand"]] == ["Lightning Bolt"]
    assert [card["name"] for card in obs_view["agent"]["graveyard"]] == ["Gray Ogre"]
