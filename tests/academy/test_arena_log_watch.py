"""A GRE recording reads through Academy without a rules execution path."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

import managym
from managym.academy import arena_watch, server
from managym.academy.arena_watch import persist_game, project_state
from managym.academy.attempts import AttemptStore
from managym.academy.card_art import CardArt
from managym.academy.card_faces import imported_matches
from managym.academy.launch import AcademyLaunchError, read_games
from managym.arena_card_table import ArenaCardCatalog, find_card_table, read_card_table
from managym.arena_log_reader import ArenaLogGame, read_arena_games
from managym.experience import LegacyHeroObservation
from managym.experience_projection import serialize_observation
from managym.export_arena import export_log
from managym.recording import ScalarCapture, read_record

CLIENT_LOG = Path(__file__).parents[1] / "fixtures/arena_logs/client.log"
LANDS_LOG = CLIENT_LOG.parent / "17lands/games/dafore-powered-cube.log.gz"
BROADCAST_LOG = CLIENT_LOG.parent / "broadcast/broadcast.log"
PRO_LOG = CLIENT_LOG.parent / "pro_games/arena_logs/duke-steuer-g5.log"


def test_gre_annotations_belong_to_the_update_that_carried_them() -> None:
    def gre(timestamp: str, state: dict[str, object]) -> str:
        message = {"gameStateMessage": state, "systemSeatIds": [1]}
        event = {"greToClientEvent": {"greToClientMessages": [message]}}
        return f"[UnityCrossThreadLogger]{timestamp} {json.dumps(event)}\n"

    source = gre(
        "2026-12-02T15:00:00.123Z",
        {
            "type": "GameStateType_Full",
            "gameStateId": 1,
            "annotations": [{"id": 25}],
            "persistentAnnotations": [{"id": 17}],
        },
    ) + gre(
        "2026-12-02 15:00:01",
        {
            "type": "GameStateType_Diff",
            "gameStateId": 2,
            "prevGameStateId": 1,
        },
    )
    source += '[UnityCrossThreadLogger]LogBusinessEvents {"GameNumber":1,"WinningTeamId":2,"WinningType":"ResultType_WinLoss"}\n'
    (game,) = read_arena_games(source)
    first, second = game.states
    assert first.timestamp == "2026-12-02T15:00:00.123Z"
    assert second.timestamp == "2026-12-02 15:00:01"
    assert first.message["annotations"] == [{"id": 25}]
    assert "annotations" not in second.message
    assert second.message["persistentAnnotations"] == [{"id": 17}]
    assert game.complete and game.winner == 2


def board_at(
    game: ArenaLogGame, state_id: int, cards: ArenaCardCatalog
) -> LegacyHeroObservation:
    state = next(
        state for state in game.states if state.message["gameStateId"] == state_id
    )
    acting, _ = project_state(state, game.viewer, cards)
    return acting


def test_client_diffs_retain_the_viewer_board() -> None:
    first, second = read_arena_games(CLIENT_LOG.read_text())
    assert len(first.states) == 313
    assert len(second.states) == 626
    assert (first.viewer, first.winner, second.viewer, second.winner) == (2, 1, 2, 2)
    assert first.states[0].timestamp == "11/7/2026 7:54:54 PM"

    names = ArenaCardCatalog()
    opening = board_at(second, 2, names)
    assert opening.agent.library_count == 33
    assert len(opening.agent.hand) == opening.opponent.hand_hidden_count == 7
    assert opening.opponent.hand == []
    assert opening.agent.hand[0].name == "Card #106240"

    stack = board_at(second, 42, names)
    assert stack.stack_objects and stack.stack_objects[0].label == "Card #106403"
    assert stack.turn.step == "PRECOMBAT_MAIN_STEP"
    assert not board_at(second, 44, names).stack_objects

    combat = board_at(second, 210, names)
    assert combat.turn.turn_number == 9
    assert combat.turn.step == "COMBAT_DECLARE_BLOCKERS"
    assert (combat.agent.life, combat.opponent.life) == (17, 18)
    battlefield = {
        card.id: card for card in combat.agent.battlefield + combat.opponent.battlefield
    }
    assert battlefield[258].blocking == 204
    assert battlefield[273].attached_to == 210
    assert battlefield[210].plus1_counters == 1 and battlefield[210].counters == {}
    assert battlefield[204].attacking and not battlefield[204].tapped
    assert battlefield[268].attacking and battlefield[268].tapped

    damage = board_at(second, 334, names)
    battlefield = {
        card.id: card for card in damage.agent.battlefield + damage.opponent.battlefield
    }
    assert battlefield[316].is_token
    assert battlefield[296].damage == 2


def test_log_uses_recorded_watch_without_starting_a_game(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_env(*args: object, **kwargs: object) -> None:
        pytest.fail("Arena Watch must not start an engine game")

    monkeypatch.setattr(managym, "Env", no_env)
    monkeypatch.setattr(server.trace_store, "TRACES_DIR", tmp_path)
    rows = read_games(CLIENT_LOG)
    first = rows[0]
    assert isinstance(first._record, ArenaLogGame)
    store = AttemptStore(tmp_path / "play.sqlite")
    attempt = persist_game(store, first._record)
    assert persist_game(store, first._record) == attempt
    with pytest.raises(ValueError, match="^game_is_watch: "):
        server.GameSession(tmp_path).resume(attempt)
    with TestClient(server.app) as client:
        path = f"/api/traces/{attempt}"
        response = client.get(f"{path}/recording")
        assert response.status_code == 200
        index = response.json()
        assert index["source_kind"] == "mtg_arena_log"
        assert index["opponent"] is None
        assert index["status"] == "completed"
        assert index["started_at"] == "2026-11-07T19:54:54"
        assert index["ended_at"] == "2026-11-07T19:58:14"
        assert index["watch"] and not index["can_produce"]
        assert index["winner"] == 0 and index["starting_human_seat"] == 1
        assert [
            (player["player_id"], player["kind"], player["deck"])
            for player in index["players"]
        ] == [(f"arena-log:{name}", "human", "") for name in first.players]
        keys = [position["key"] for position in index["positions"]]
        assert keys == ["start", *(f"after:{i}" for i in range(index["total"] - 1))]
        assert not any(position["can_reveal"] for position in index["positions"])
        start = client.get(f"{path}/positions/start").json()
        assert start["cursor"] == 0 and not start["history"]
        for side in ("agent", "opponent"):
            counts = start["observation"][side]["zone_counts"]
            assert counts["GRAVEYARD"] == counts["EXILE"] == 0
        final = client.get(f"{path}/positions/{keys[-1]}").json()
        assert final["decision"] is None and final["outputs"] is None
        assert final["viewer"] == 1 and final["observation"]["game_over"]
        assert final["observation"]["opponent"]["hand"] == []
        assert final["cursor"] > 0
        assert any(
            event["kind"]["kind"] == "turn_started" for event in final["history"]
        )
        assert client.get(f"{path}/numbers").json() == {"numbers": None}


def test_watch_upload_selects_one_game_from_a_client_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_env(*args: object, **kwargs: object) -> None:
        pytest.fail("Arena log upload must not start an engine game")

    monkeypatch.setattr(managym, "Env", no_env)
    monkeypatch.setattr(server.trace_store, "TRACES_DIR", tmp_path)
    log = CLIENT_LOG.read_text()
    first, second = read_games(CLIENT_LOG)
    route = "/api/watch/import/arena-log"
    with TestClient(server.app) as client:
        response = client.post(route, json={"log": log})
        assert response.status_code == 200
        assert response.json() == {"games": [list(first.players), list(second.players)]}
        assert client.get("/api/traces").json() == []

        response = client.post(route, json={"log": log, "game": 2})
        assert response.status_code == 400
        assert "Select a game listed in the log" in response.json()["detail"]

        response = client.post(route, json={"log": log, "game": 1})
        assert response.status_code == 200
        assert response.json() == {"id": f"arena-log-{second.digest}"}
        index = client.get(f"/api/traces/{response.json()['id']}/recording").json()
        assert index["source_kind"] == "mtg_arena_log"
        assert index["winner"] == index["starting_human_seat"] == 1

        response = client.post(route, json={"log": "No events."})
        assert response.status_code == 400
        assert "no MTG Arena game states found" in response.json()["detail"]


def test_interrupted_gzip_and_empty_are_distinct(tmp_path: Path) -> None:
    lines = CLIENT_LOG.read_text().splitlines(keepends=True)
    path = tmp_path / "interrupted.log.gz"
    path.write_bytes(gzip.compress("".join(lines[:10]).encode()))
    (row,) = read_games(path)
    assert isinstance(row._record, ArenaLogGame)
    assert row.ended == "interrupted" and row._record.winner is None
    store = AttemptStore(tmp_path / "play.sqlite")
    attempt = persist_game(store, row._record)
    trace = store.load(attempt)
    assert trace and trace["end_reason"] == "record_interrupted"
    assert trace["final_observation"]["game_over"] is False
    assert not store.unfinished(attempt)

    empty = tmp_path / "empty.log"
    empty.write_text("[UnityCrossThreadLogger] unrelated event\n{}\n")
    with pytest.raises(AcademyLaunchError, match="no MTG Arena game states found"):
        read_games(empty)


def test_17lands_discovers_ancestor_card_faces_and_caches_art(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = find_card_table(LANDS_LOG)
    assert table == LANDS_LOG.parents[1] / "cards.json"
    (game,) = read_arena_games(gzip.decompress(LANDS_LOG.read_bytes()).decode())
    assert game.players == ("Opponent", "Dafore")
    store = AttemptStore(tmp_path / "play.sqlite")
    cards = read_card_table(table.read_bytes())
    attempt = persist_game(store, game, cards=cards)
    # 17Lands omits GRE `viewers`; the owner still sees its private hand.
    opening = board_at(game, 4, cards)
    assert len(opening.agent.hand) == 7 and opening.agent.hand_hidden_count is None
    assert "Dauthi Voidwalker" in [card.name for card in opening.agent.hand]
    assert opening.opponent.hand == [] and opening.opponent.hand_hidden_count == 7
    revealed = board_at(game, 137, cards)
    assert [card.name for card in revealed.opponent.hand] == [
        "Jet Collector",
        "Malcolm, Alluring Scoundrel",
        "Swamp",
        "Brazen Borrower",
        "Fallen Shinobi",
    ]
    hidden_again = board_at(game, 138, cards).opponent
    assert hidden_again.hand == [] and hidden_again.hand_hidden_count == 5
    moonshadow = board_at(game, 76, cards).agent.battlefield
    assert next(card for card in moonshadow if card.name == "Moonshadow").counters == {
        "-1/-1": 6
    }
    exile = board_at(game, 332, cards).opponent.exile
    assert next(
        card for card in exile if card.name == "Malcolm, Alluring Scoundrel"
    ).counters == {"Void": 1}
    battlefield = board_at(game, 418, cards).opponent.battlefield
    assert next(
        card for card in battlefield if card.name == "Tamiyo, Collector of Tales"
    ).counters == {"Loyalty": 5}
    monkeypatch.setattr(server.trace_store, "TRACES_DIR", tmp_path)
    identity = json.loads(table.read_bytes())["83634"]["scryfall_id"]
    jpeg = b"\xff\xd8example"
    fetched: list[str] = []

    def fetch(url: str, accept: str) -> bytes:
        fetched.append(url)
        return b'{"artist":"Example Artist"}' if accept == "application/json" else jpeg

    art = CardArt(tmp_path / "art", fetch=fetch)
    monkeypatch.setattr(server, "card_art", lambda: art)
    with TestClient(server.app) as client:
        path = f"/api/traces/{attempt}"
        index = client.get(f"{path}/recording", params={"offset": 200}).json()
        assert index["total"] == 232 and index["winner"] == 1
        last = index["positions"][-1]["key"]
        frame = client.get(f"{path}/positions/{last}").json()
        assert frame["viewer"] == 1 and not frame["can_reveal"]
        assert any(
            card["name"] == "Mox Emerald"
            for card in frame["observation"]["opponent"]["battlefield"]
        )

        face = client.get("/api/card-faces", params={"names": "Mox Emerald"}).json()
        assert face["Mox Emerald"]["type_line"] == "Artifact"
        assert fetched == []
        image = "/api/card-art/art/mox-emerald.jpg"
        assert client.get(image).content == client.get(image).content == jpeg
        assert fetched == [
            f"https://api.scryfall.com/cards/{identity}",
            f"https://cards.scryfall.io/art_crop/front/{identity[0]}/{identity[1]}/{identity}.jpg",
        ]
        credits = client.get(
            "/api/card-art/credits", params={"names": "Mox Emerald"}
        ).json()
        assert credits["Mox Emerald"]["artist"] == "Example Artist"


def test_broadcast_keeps_both_hands_in_the_spectator_board(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (game,) = read_arena_games(BROADCAST_LOG.read_text())
    assert game.players == ("Bottom Player", "Top Player")
    assert game.viewer == 1 and game.complete and game.winner == 1
    cards = read_card_table(BROADCAST_LOG.with_name("cards.json").read_bytes())
    store = AttemptStore(tmp_path / "play.sqlite")
    attempt = persist_game(store, game, cards=cards)
    monkeypatch.setattr(server.trace_store, "TRACES_DIR", tmp_path)
    with TestClient(server.app) as client:
        path = f"/api/traces/{attempt}"
        index = client.get(f"{path}/recording").json()
        assert index["starting_human_seat"] == 0 and index["winner"] == 0
        assert [player["name"] for player in index["players"]] == list(game.players)
        assert all(position["can_reveal"] for position in index["positions"])
        start = f"{path}/positions/start"
        acting = client.get(start).json()["observation"]
        assert acting["agent"]["hand"][0]["name"] == "Approach of the Second Sun"
        assert acting["opponent"]["hand"] == []
        assert acting["opponent"]["hand_hidden_count"] == 2
        revealed = client.get(start, params={"reveal": True}).json()["observation"]
        assert revealed["opponent"]["hand"][0]["name"] == "Breeding Pool"
        assert revealed["opponent"]["hand_hidden_count"] == 1
        assert revealed["agent"]["hand"] == acting["agent"]["hand"]
        last = index["positions"][-1]["key"]
        final = client.get(f"{path}/positions/{last}", params={"reveal": True}).json()[
            "observation"
        ]
        (permanent,) = final["opponent"]["battlefield"]
        assert permanent["name"] == "Breeding Pool" and permanent["tapped"]
        assert permanent["types"]["is_land"]
        assert final["opponent"]["hand_hidden_count"] == 1

    before, after = BROADCAST_LOG.read_text().rsplit('"systemSeatIds":[1,2]', 1)
    (game,) = read_arena_games(before + '"systemSeatIds":[2]' + after)
    assert game.states[-1].viewer_seats == (2,)
    board, analysis = project_state(game.states[-1], game.viewer, cards)
    assert not board.agent.hand and analysis is None


def test_incomplete_table_fails_and_invalid_printing_preserves_the_face(
    tmp_path: Path,
) -> None:
    (game,) = read_arena_games(BROADCAST_LOG.read_text())
    store = AttemptStore(tmp_path / "play.sqlite")
    with pytest.raises(ValueError, match="Card #-2 is missing"):
        persist_game(
            store,
            game,
            cards=read_card_table('{"-1":{"name":"Approach"}}'),
        )
    table = read_card_table(
        '{"-1":{"name":"Approach","scryfall_id":"../../not-a-uuid"}}'
    )
    assert table.identify({"grpId": -1}).scryfall_id is None


def test_growing_the_card_table_reuses_the_recording_without_reprojection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (game,) = read_arena_games(BROADCAST_LOG.read_text())
    source = json.loads(BROADCAST_LOG.with_name("cards.json").read_bytes())
    # Imported faces apply only to names the engine does not define.
    source["-2"]["name"] = "Unprinted Pool"
    db = tmp_path / "play.sqlite"
    store = AttemptStore(db)
    cards = read_card_table(json.dumps(source))
    attempt = persist_game(store, game, cards=cards)

    source["-1"]["name"] = "Renamed"
    source["-2"]["type_line"] = "Land"
    changed = read_card_table(json.dumps(source))
    assert persist_game(store, game, cards=changed) != attempt
    assert (
        imported_matches(db, ["Unprinted Pool"])["Unprinted Pool"].face["type_line"]
        == "Land"
    )

    # The same recording still refreshes its faces after another import.
    def no_projection(*args: object, **kwargs: object) -> None:
        pytest.fail("A retained recording needs no new boards")

    monkeypatch.setattr(arena_watch, "project_state", no_projection)
    source["-1"]["name"] = "Approach of the Second Sun"
    source["-2"]["type_line"] = "Land — Forest Island"
    source["-100"] = {"name": "Unused"}
    grown = read_card_table(json.dumps(source))
    assert persist_game(store, game, cards=grown) == attempt
    matches = imported_matches(db, ["Unprinted Pool", "Unused"])
    assert matches.keys() == {"Unprinted Pool"}
    assert matches["Unprinted Pool"].face["type_line"] == "Land — Forest Island"


def test_duke_steuer_transcript_reaches_the_recorded_result(tmp_path: Path) -> None:
    (game,) = read_arena_games(PRO_LOG.read_text())
    assert game.players == ("Reid Duke", "Nathan Steuer")
    assert len(game.states) == 26
    table = find_card_table(PRO_LOG)
    assert table is not None
    store = AttemptStore(tmp_path / "play.sqlite")
    with pytest.raises(ValueError, match="open the log with its cards.json"):
        persist_game(store, game)
    attempt = persist_game(store, game, cards=read_card_table(table.read_bytes()))
    trace = store.load(attempt)
    assert trace is not None and trace["winner"] == 0
    opening = trace["events"][0]["analysis_observation"]
    assert [len(opening[side]["hand"]) for side in ("agent", "opponent")] == [7, 5]
    assert opening["agent"]["zone_counts"]["GRAVEYARD"] == 0
    assert "LIBRARY" not in opening["agent"]["zone_counts"]
    assert "EXILE" not in opening["agent"]["zone_counts"]
    assert "HAND" not in trace["events"][12]["observation"]["agent"]["zone_counts"]
    assert any(
        "Nathan Steuer -1 life" in (event["action_description"] or "")
        for event in trace["events"]
    )
    final = trace["final_observation"]
    assert final["game_over"] and final["turn"]["turn_number"] == 12
    assert (final["agent"]["life"], final["opponent"]["life"]) == (20, 19)
    near = {card["name"]: card for card in final["agent"]["battlefield"]}
    assert near["Shark"]["is_token"]
    wurm = near["Worldspine Wurm"]
    assert (wurm["power"], wurm["toughness"]) == (30, 30)
    far = [card["name"] for card in final["opponent"]["battlefield"]]
    assert far.count("Lotus Field") == 2


def test_exporter_round_trips_visible_zone_counts(tmp_path: Path) -> None:
    env = managym.Env(seed=7)
    path = tmp_path / "game.jsonl"
    capture = ScalarCapture(seed=7, games_path=path)
    obs, _ = capture.reset(
        env,
        [managym.PlayerConfig(name=str(i), decklist={"Mountain": 12}) for i in (0, 1)],
    )
    native = serialize_observation(obs)
    while not env.is_game_over():
        capture.step(env, 0)
    capture.close()

    (game,) = read_arena_games(export_log(read_record(path)))
    assert game.complete and game.viewer == 1
    opening, _ = project_state(game.states[0], game.viewer, ArenaCardCatalog())
    assert opening.agent.library_count == native["agent"]["library_count"]
    assert len(opening.agent.hand) == len(native["agent"]["hand"])
    assert (
        opening.opponent.hand_hidden_count == native["opponent"]["zone_counts"]["HAND"]
    )
    # The exporter records the opening deal at turn 1 upkeep. The native
    # observation captured above is still at its opening mulligan decision.
    assert opening.turn.turn_number == 1
    assert (opening.turn.phase, opening.turn.step) == (
        "BEGINNING",
        "BEGINNING_UPKEEP",
    )
