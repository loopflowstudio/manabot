"""Watch records choices once and preserves the privacy of each acting seat."""

from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

from fastapi import HTTPException
from fastapi.testclient import TestClient
import pytest

from managym.academy import server
from managym.academy.recording import Recording
from managym.academy.watch import (
    WatchCreated,
    WatchRequest,
    create_watch,
    step_watch,
)
from managym.experience_projection import serialize_observation
from tests.academy.recordings import choice_at, recording_index


@pytest.fixture
def watch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[WatchCreated]:
    monkeypatch.setattr(server.trace_store, "TRACES_DIR", tmp_path)
    result = create_watch(WatchRequest(players=["random", "random"], seed=42))
    yield result
    server.end_game(result["id"], "test")


def test_watch_opening_choice_for_second_seat_preserves_acting_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server.trace_store, "TRACES_DIR", tmp_path)
    result = create_watch(WatchRequest(players=["random", "passive"], seed=7))
    try:
        game = server._live_game_for_trace(result["id"]).game
        assert game.obs is not None
        assert game.obs.agent.player_index == 0
        step_watch(result["id"], 0)
        assert game.obs is not None and game.obs.agent.player_index == 1
        recovery = game.current_recovery("explicit_resync")
        assert recovery["frame"]["projection"]["agent"]["player_index"] == 0
        assert recovery["frame"]["prompt"] is None
        assert recovery["frame"]["offers"] == []
        step_watch(result["id"], 1)
        row = choice_at(result["id"], 1)
        assert row["decision"]["viewer"] == 1
        assert row["observation"]["agent"]["player_index"] == 1
        assert row["observation"]["opponent"]["hand"] == []
    finally:
        server.end_game(result["id"], "test")


def test_watch_steps_are_exact_and_actor_safe(watch: WatchCreated) -> None:
    trace_id = watch["id"]
    client = TestClient(server.app)
    actors: set[int] = set()
    for revision in range(20):
        result = step_watch(trace_id, revision)
        assert result["revision"] == revision + 1
        row = choice_at(trace_id, revision, reveal=False)
        actors.add(row["decision"]["viewer"])
        assert row["key"] == f"choice:{revision}"
        assert row["observation"]["opponent"]["hand"] == []
        assert not row["revealed"]
        history = row["history"]
        assert len(history) <= 100
        assert all(event["seq"] < row["cursor"] for event in history)
        game = server._live_game_for_trace(trace_id).game
        track = game.trace.presentation_tracks[str(row["decision"]["viewer"])]
        assert history == track[max(0, row["cursor"] - 100) : row["cursor"]]
        outputs = row["outputs"]
        assert sum(outputs["probabilities"]) == pytest.approx(1)
        assert outputs["probabilities"][outputs["action"]] > 0
        assert row == choice_at(trace_id, revision, reveal=False)
        spectator = choice_at(trace_id, revision, reveal=True)
        assert spectator["revealed"]
        assert spectator["decision"] == row["decision"]
        assert spectator["outputs"] == row["outputs"]
        assert spectator["history"] == row["history"]
        assert spectator["observation"]["opponent"]["hand"] == (
            game.trace.events[revision].opponent_hand
        )
        if revision == 0:
            assert spectator["observation"]["agent"]["hand"]
            assert spectator["observation"]["opponent"]["hand"]
            assert (
                client.get(
                    f"/api/traces/{trace_id}/positions/choice:0?reveal=true"
                ).json()
                == spectator
            )
    assert actors == {0, 1}
    address = row["key"]
    assert client.get(f"/api/traces/{trace_id}/positions/{address}").status_code == 200
    response = client.post(
        f"/api/watch/{trace_id}/step",
        json={"revision": 0},
    )
    assert response.status_code == 409
    assert len(server._live_game_for_trace(trace_id).game.trace.events) == 20
    metadata = server._live_game_for_trace(trace_id).game.attempt_store.metadata(
        trace_id
    )
    assert [player["kind"] for player in metadata["players"]] == ["bot", "bot"]


def hands_by_seat(observation: dict[str, Any]) -> dict[int, list[Any]]:
    return {
        observation[side]["player_index"]: observation[side]["hand"]
        for side in ("agent", "opponent")
    }


def without_hands(observation: dict[str, Any]) -> dict[str, Any]:
    return {
        **observation,
        **{
            side: {
                key: value
                for key, value in observation[side].items()
                if key not in ("hand", "hand_hidden_count")
            }
            for side in ("agent", "opponent")
        },
    }


def test_watch_shows_both_hands_at_every_position(watch: WatchCreated) -> None:
    trace_id = watch["id"]
    client = TestClient(server.app)
    url = f"/api/traces/{trace_id}"
    game = server._live_game_for_trace(trace_id).game

    def live_hands() -> dict[int, list[Any]]:
        return {
            seat: serialize_observation(game.env.observation_for_player(seat))["agent"][
                "hand"
            ]
            for seat in (0, 1)
        }

    # Before any step the only position is the board itself.
    opening = client.get(f"{url}/positions/latest?reveal=true").json()
    assert hands_by_seat(opening["observation"]) == live_hands()
    assert all(live_hands().values())

    for revision in range(20):
        step_watch(trace_id, revision)
    positions = client.get(f"{url}/recording").json()["positions"]
    assert {position["kind"] for position in positions} == {
        "choice",
        "consequences",
        "state",
    }
    reads: list[dict[str, Any]] = []
    for position in positions:
        assert position["can_reveal"]
        acting = client.get(f"{url}/positions/{position['key']}").json()
        shown = client.get(f"{url}/positions/{position['key']}?reveal=true").json()
        assert shown["revealed"] and not acting["revealed"]
        board = shown["observation"]
        assert all(
            not board[side].get("hand_hidden_count") for side in ("agent", "opponent")
        )
        assert (
            sum(map(len, hands_by_seat(board).values()))
            == board["agent"]["zone_counts"]["HAND"]
            + board["opponent"]["zone_counts"]["HAND"]
        )
        if position["kind"] != "choice":
            # Only the hands differ: the board keeps this position's seats,
            # decision context and inspected cards, never the next step's.
            assert without_hands(board) == without_hands(acting["observation"])
        assert {**shown, "observation": None, "revealed": None} == {
            **acting,
            "observation": None,
            "revealed": None,
        }
        reads.append(shown)
    # The board after a step is the board the next choice is made on.
    for before, after in zip(reads, reads[1:]):
        if before["kind"] == "consequences" and after["kind"] != "consequences":
            assert hands_by_seat(before["observation"]) == hands_by_seat(
                after["observation"]
            )
    assert hands_by_seat(reads[-1]["observation"]) == live_hands()

    # The other hand is stored for the spectator view and never exported.
    stored = game.attempt_store.load(trace_id)
    assert stored["final_opponent_hand"] == live_hands()[1]
    exported = client.get(f"{url}/positions/latest").text
    assert "final_opponent_hand" not in exported
    assert '"opponent_hand"' not in exported

    # A record written before the final hand was stored draws the acting view
    # at its last position.
    older = Recording(
        trace_id,
        {key: value for key, value in stored.items() if key != "final_opponent_hand"},
    )
    assert not older.can_reveal(older.by_key["latest"])
    assert older.can_reveal(older.by_key["after:0"])
    with pytest.raises(ValueError, match="spectator_view_unavailable"):
        older.read("latest", reveal=True)


def test_search_captures_actual_scores(watch: WatchCreated) -> None:
    from managym.bots import FlatSearchPolicy, choose_bot

    game = server._live_game_for_trace(watch["id"]).game
    # Forced actions bypass search; reach a real choice before checking scores.
    for revision in range(64):
        if len(game.obs.action_space.actions) > 1:
            break
        step_watch(watch["id"], revision)
    assert len(game.obs.action_space.actions) > 1
    outputs = choose_bot(FlatSearchPolicy(sims=1, max_steps=2), game.env, game.obs)
    assert len(outputs.search_scores) == len(game.obs.action_space.actions)
    assert outputs.action == max(
        range(len(outputs.search_scores)), key=outputs.search_scores.__getitem__
    )


def test_arena_import_keeps_source_and_rejects_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import copy

    from manabot.eval.match import play_cell
    from manabot.sim.replay import read_trace
    from managym.academy.watch import import_game
    from tests.eval.arena_fixture import arena_fixture

    monkeypatch.setattr(server.trace_store, "TRACES_DIR", tmp_path / "academy")
    contract = arena_fixture()
    _, trace, receipt = play_cell(
        key=contract.key,
        player_a=contract.anchors[0],
        player_b=contract.anchors[1],
        deal_seeds=(777,),
        out_dir=tmp_path / "arena",
    )
    assert receipt["passed"]
    source = read_trace(Path(trace["path"]))[0]
    assert source.get("failure") is None
    canonical = import_game(source["record"])
    assert canonical["finished"] and canonical["count"] == len(source["decisions"])
    assert recording_index(canonical["id"])["source_kind"] == "evaluation"
    # The historical Command envelope remains a reader contract of its own.
    from manabot.infra.identity import canonical_sha256

    source.pop("record")
    source.pop("game_trace_sha256")
    source["game_trace_sha256"] = canonical_sha256(source)
    original = copy.deepcopy(source)
    result = import_game(source)
    assert source == original
    assert result["finished"]
    assert result["count"] == len(source["decisions"])
    inspected = choice_at(result["id"], 0)
    assert inspected["decision"]["frame"]["projection"]["opponent"]["hand"] == []
    assert not inspected["outputs"]["probabilities"]
    revealed = choice_at(result["id"], 0, reveal=True)
    assert revealed["revealed"]
    assert revealed["observation"]["opponent"]["hand"]
    # Saved acting-seat inspection outlives the controllers.
    server.end_game(result["id"], "test")
    second_seat = next(
        index
        for index, decision in enumerate(source["decisions"])
        if decision["actor"] == 1
    )
    saved = choice_at(result["id"], second_seat)
    response = TestClient(server.app).get(
        f"/api/traces/{result['id']}/positions/{saved['key']}"
    )
    assert response.status_code == 200
    assert response.json()["viewer"] == 1
    source["decisions"][0]["command"]["offer_id"] += 1
    with pytest.raises(ValueError, match="Game trace digest mismatches"):
        import_game(source)


@pytest.mark.parametrize("compound", [False, True])
def test_checkpoint_outputs_are_from_the_chosen_inference(
    tmp_path: Path,
    compound: bool,
) -> None:
    """Flat checkpoints play; removed compound checkpoints fail before play."""
    import torch

    from manabot.backends.torch.policy import ActorCritic
    from manabot.env.observation import ObservationSpace
    from manabot.infra.config import ModelConfig
    from manabot.model.interface import world_fields
    from manabot.sim.policy_provider import provider
    from managym.bots import choose_bot
    from managym.policy import PolicyRegistry, PolicySpec

    config = server._parse_game_config(
        {
            "hero_deck": "interactive",
            "villain_deck": "interactive",
            "villain_type": "random",
            "seed": 42,
        }
    )
    space = ObservationSpace()
    spec = ModelConfig(hidden_dim=16)
    agent = ActorCritic(space, spec)
    agent_hypers = spec.model_dump()
    if compound:
        agent_hypers["compound_decisions"] = True
    checkpoint = tmp_path / "agent.pt"
    torch.save(
        {
            "hypers": {
                "observation_hypers": space.config.model_dump(),
                "agent_hypers": agent_hypers,
            },
            "model_state_dict": agent.state_dict(),
            **world_fields(space, agent.readings, config.to_rust()),
            "bc": {"value_semantic": "signed_outcome"},
        },
        checkpoint,
    )
    registry = PolicyRegistry(providers={"manabot": provider})
    key = registry.register(
        PolicySpec("manabot", str(checkpoint), {"deterministic": True})
    )
    if compound:
        with pytest.raises(ValueError, match="no longer executable"):
            registry.admit(key, config.to_rust())
        return
    with closing(registry.load(key, config.to_rust(), seat=0, seed=42)) as policy:
        engine = server.managym.Env(seed=42)
        observation, _ = engine.reset(config.to_rust())
        digest = engine.state_digest()
        decision = choose_bot(policy, engine, observation)
        assert decision.value is not None
        assert engine.state_digest() == digest
        assert len(decision.probabilities) == len(observation.action_space.actions)
        assert sum(decision.probabilities) == pytest.approx(1)
        # Softmax can round distinct logits to tied probabilities. The selected
        # logit maximum need not be the first displayed probability maximum.
        assert decision.probabilities[decision.action] == max(decision.probabilities)


@pytest.mark.parametrize("kind", ["greedy", "heuristic"])
def test_training_watch_players_keep_their_declared_identity(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server.trace_store, "TRACES_DIR", tmp_path)
    result = create_watch(WatchRequest(players=[kind, kind], seed=42))
    try:
        assert step_watch(result["id"], 0)["revision"] == 1
        row = choice_at(result["id"], 0)
        assert [
            player["name"] for player in recording_index(result["id"])["players"]
        ] == [
            kind.title(),
            kind.title(),
        ]
        assert row["outputs"]["probabilities"] == []
    finally:
        server.end_game(result["id"], "test")


@pytest.mark.parametrize(
    "players",
    [
        ("checkpoint", "heuristic"),
        ("checkpoint", "checkpoint"),
        ("heuristic", "checkpoint"),
    ],
)
def test_checkpoint_watch_records_exact_seats_and_policy_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, players: tuple[str, str]
) -> None:
    from managym.academy.opponent import policy_registry
    from managym.policy import PolicySpec
    from tests.academy.test_play_modes import _write_tiny_checkpoint

    checkpoint = tmp_path / "model.pt"
    _write_tiny_checkpoint(checkpoint)
    digest = policy_registry().register(PolicySpec("manabot", str(checkpoint)))
    monkeypatch.setenv("ACADEMY_PLAY_CHECKPOINTS", str(checkpoint))
    monkeypatch.setenv("MANABOT_RUNS_DIR", str(tmp_path / "absent"))
    monkeypatch.setattr(server.trace_store, "TRACES_DIR", tmp_path / "traces")
    selected = [f"policy:{digest}" if p == "checkpoint" else p for p in players]
    created = create_watch(WatchRequest(players=selected, seed=42))
    try:
        seen: set[int] = set()
        for revision in range(24):
            step_watch(created["id"], revision)
            row = choice_at(created["id"], revision)
            seat = row["decision"]["viewer"]
            seen.add(seat)
            identities = recording_index(created["id"])["players"]
            if players[seat] == "checkpoint":
                assert identities[seat]["version"] == digest
                assert identities[seat]["inference"]["sha256"] == digest
                assert row["outputs"]["value"] is not None
                assert sum(row["outputs"]["probabilities"]) == pytest.approx(1)
            assert choice_at(created["id"], revision)["outputs"] == row["outputs"]
        assert seen == {0, 1}
    finally:
        server.end_game(created["id"], "test")


def test_checkpoint_watch_refuses_incompatible_and_wrong_decks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    from managym.academy.opponent import policy_registry
    from managym.policy import PolicySpec
    from tests.academy.test_play_modes import _write_tiny_checkpoint
    from tests.model.checkpoint_fixture import read_checkpoint, write_checkpoint

    checkpoint = tmp_path / "model.pt"
    _write_tiny_checkpoint(checkpoint)
    monkeypatch.setenv("ACADEMY_PLAY_CHECKPOINTS", str(checkpoint))
    monkeypatch.setenv("MANABOT_RUNS_DIR", str(tmp_path / "absent"))
    digest = policy_registry().register(PolicySpec("manabot", str(checkpoint)))
    with pytest.raises(HTTPException, match="was trained on"):
        create_watch(
            WatchRequest(
                players=["random", f"policy:{digest}"],
                hero_deck="interactive",
                villain_deck="interactive",
            )
        )
    data = read_checkpoint(checkpoint, weights_only=True)
    data["world_binding"]["policy_input_version"] = 1
    write_checkpoint(data, checkpoint)
    digest = policy_registry().register(PolicySpec("manabot", str(checkpoint)))
    with pytest.raises(HTTPException, match="policy_input_version"):
        create_watch(WatchRequest(players=[f"policy:{digest}", "random"]))


def test_unified_watch_reads_are_bounded_and_do_not_produce(
    watch: WatchCreated,
) -> None:
    trace_id = watch["id"]
    client = TestClient(server.app)
    game = server._live_game_for_trace(trace_id).game
    for revision in range(2):
        step_watch(trace_id, revision)
    url = f"/api/traces/{trace_id}"
    response = client.get(f"{url}/recording?limit=2")
    assert response.status_code == 200
    index = response.json()
    assert index["can_produce"]
    assert index["revision"] == game.revision
    assert index["next_offset"] == 2
    assert len(index["positions"]) == 2
    key = index["positions"][0]["key"]
    choice = client.get(f"{url}/positions/{key}").json()
    assert choice["kind"] == "choice"
    assert not choice["observation"]["opponent"]["hand"]
    assert all(event["seq"] < choice["cursor"] for event in choice["history"])
    assert len(choice["history"]) <= 100
    assert len(choice["history_labels"]) == len(choice["history"])
    # The index names each position as its read does: a score needs no reads.
    summary = index["positions"][0]
    assert summary["label"] == next(
        offer["label"]
        for offer in choice["decision"]["frame"]["offers"]
        if offer["id"] == choice["decision"]["offer_id"]
    )
    assert summary["revision"] == choice["decision"]["revision"]
    assert summary["value"] == (choice["outputs"] or {}).get("value")
    after = client.get(f"{url}/positions/after:0").json()
    assert index["positions"][1]["label"] == after["description"]
    assert isinstance(index["positions"][1]["revision"], int)
    reveal = client.get(f"{url}/positions/{key}?reveal=true").json()
    assert reveal["revealed"]
    assert reveal["history"] == choice["history"]
    assert reveal["history_labels"] == choice["history_labels"]
    assert reveal["outputs"] == choice["outputs"]
    assert client.get(f"{url}/positions/after:1").json()["kind"] == "consequences"
    latest = client.get(f"{url}/positions/latest?reveal=true").json()
    assert latest["revealed"] and latest["observation"]["opponent"]["hand"]
    assert client.get(f"{url}/positions/absent").status_code == 404
    assert len(game.trace.events) == 2
    server.end_game(trace_id, "expired")
    interrupted = client.get(f"{url}/recording").json()
    assert interrupted["status"] == "stopped"
    assert not interrupted["can_produce"]
    assert client.get(f"{url}/positions/{key}").json()["decision"] == choice["decision"]
