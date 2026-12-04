from functools import partial
import json
from multiprocessing.connection import Connection
from pathlib import Path
import time
from typing import Any

import pytest
import torch

from manabot.backends.torch.checkpoint import BACKEND as TORCH_BACKEND
from manabot.eval.evaluate import evaluation_runtime_fingerprints
from manabot.eval.match import derive_seed, play_cell
from manabot.eval.models import MatchRow
from manabot.infra.provenance import engine_source_paths, source_bundle_sha256
from manabot.policy.game_input import game_input
from manabot.sim.registration import PlayerRegistration
from manabot.sim.replay import read_trace, replay_games
from managym import AgentError
from tests.eval.arena_fixture import arena_fixture

ROOT = Path(__file__).resolve().parents[2]


def test_comparison_alias_shares_seed_without_changing_default_identity() -> None:
    contract = arena_fixture()
    key = contract.key
    default = derive_seed(key, ("candidate-a", "random-v1"), 61001, "candidate-a")
    assert default != derive_seed(
        key, ("candidate-b", "random-v1"), 61001, "candidate-b"
    )
    aliases = {"candidate-a": "guidance-arm", "candidate-b": "guidance-arm"}
    assert derive_seed(
        key,
        ("candidate-a", "random-v1"),
        61001,
        "candidate-a",
        comparison_seed_aliases=aliases,
    ) == derive_seed(
        key,
        ("candidate-b", "random-v1"),
        61001,
        "candidate-b",
        comparison_seed_aliases=aliases,
    )


def test_same_deal_seat_swap_retains_and_replays_commands(tmp_path: Path) -> None:
    contract = arena_fixture()
    random, scripted = contract.anchors[:2]
    rows, trace, replay = play_cell(
        key=contract.key,
        player_a=random,
        player_b=scripted,
        deal_seeds=(777,),
        out_dir=tmp_path,
    )
    assert len(rows) == 2
    assert {row["leg"] for row in rows} == {0, 1}
    assert {row["deal_seed"] for row in rows} == {777}
    assert {row["player_a_seat"] for row in rows} == {0, 1}
    assert all(row["replay_passed"] for row in rows)
    assert all(MatchRow.model_validate(row) for row in rows)
    # Without first-legal overflow, rows and their digests gain no cutoff key.
    assert not any("policy_actions" in row for row in rows)
    assert "policy_actions" not in MatchRow.model_validate(rows[0]).model_dump()
    counted = {**rows[0], "policy_actions": {"decisions": 7, "dropped_actions": 1}}
    assert MatchRow.model_validate(counted).policy_actions is not None
    assert replay["passed"]
    games = read_trace(Path(trace["path"]))
    assert replay_games(games).passed
    assert all(game["decisions"] for game in games)
    assert all(
        decision["command_sha256"] and decision["chosen_offer"]
        for game in games
        for decision in game["decisions"]
    )
    from copy import deepcopy

    from manabot.eval.card_metrics import normalize, reduce_cards
    from manabot.infra.identity import canonical_sha256
    from manabot.sim.card_evidence import GameTrace, capture_verified_game
    from manabot.sim.evaluation_records import stored_game
    from managym.recording import read_records

    records = list(read_records(Path(trace["path"])))
    assert len(records) == 2
    persisted = [
        json.loads(line) for line in Path(trace["path"]).read_text().splitlines()
    ]
    assert all(
        row["schema"] == "managym-game-v1" and "decisions" not in row
        for row in persisted
    )
    assert not list((tmp_path / "traces").glob("*"))
    for game, record in zip(games, records, strict=True):
        assert game["game_trace_sha256"] == record.sha256
        legacy = deepcopy(game)
        legacy.pop("record")
        legacy.pop("game_trace_sha256")
        legacy["game_trace_sha256"] = canonical_sha256(legacy)
        captured = capture_verified_game(GameTrace(data=stored_game(game)))
        retained = capture_verified_game(GameTrace(data=legacy))
        participants = tuple(game["seat_players"])
        assert normalize(reduce_cards(captured, participants)) == normalize(
            reduce_cards(retained, participants)
        )


def test_replay_rejects_a_command_that_was_not_exactly_retained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from manabot.sim import replay

    contract = arena_fixture()
    _, trace, _ = play_cell(
        key=contract.key,
        player_a=contract.anchors[0],
        player_b=contract.anchors[1],
        deal_seeds=(778,),
        out_dir=tmp_path,
    )
    games = read_trace(Path(trace["path"]))
    project = replay.audit_view
    projections = 0

    def project_once(
        data: dict[str, Any], *, digest: str | None = None
    ) -> dict[str, Any]:
        nonlocal projections
        projections += 1
        return project(data, digest=digest)

    monkeypatch.setattr(replay, "audit_view", project_once)
    assert replay_games([games[0]["record"]]).passed
    assert projections == 1

    games[0]["decisions"][0]["command"]["command_id"] = "fabricated"
    receipt = replay_games(games)
    assert not receipt.passed
    assert receipt.command_mismatches > 0
    assert receipt.trace_mismatches > 0


def test_runtime_fingerprints_reuse_the_catalog_without_reusing_match_or_abi() -> None:
    from manabot.env.match import Match
    from manabot.env.observation import ObservationSpace
    from manabot.infra.config import ObservationConfig
    from manabot.infra.identity import canonical_sha256
    from manabot.infra.provenance import process_fingerprints, runtime_fingerprints
    from manabot.sim.matchup import selected_match
    import managym

    first = runtime_fingerprints()
    hits = process_fingerprints.cache_info().hits
    setup = selected_match().model_copy(update={"decklists": "closed"})
    space = ObservationSpace(ObservationConfig(max_actions=64))
    second = runtime_fingerprints(match_config=setup, observation_space=space)
    assert process_fingerprints.cache_info().hits == hits + 1
    game = managym.Env(seed=11, skip_trivial=True)
    game.reset(Match(setup).to_rust())
    content = game.content_pack_manifest()
    assert first["content_manifest_sha256"] == second["content_manifest_sha256"]
    assert second["content_manifest_sha256"] == canonical_sha256(content)
    assert second["matchup"] == setup.model_dump()
    for key in ("matchup_sha256", "observation_abi_sha256", "action_abi_sha256"):
        assert first[key] != second[key]


def test_evaluation_fingerprint_covers_the_extension_entry_point() -> None:
    previous_threads = torch.get_num_threads()
    try:
        runtime = evaluation_runtime_fingerprints()
    finally:
        torch.set_num_threads(previous_threads)

    sources = engine_source_paths()
    extension = ROOT / "managym/src/extension.rs"
    assert extension in sources
    assert runtime["engine_source_sha256"] == source_bundle_sha256(sources)


def selected_players():
    from manabot.infra.identity import canonical_sha256
    from manabot.sim.matchup import SELECTED_SUITE, selected_match

    contract = arena_fixture()
    key = contract.key.model_copy(update={"content_suite": SELECTED_SUITE})
    players = [
        player.model_copy(
            update={
                "content_suite": SELECTED_SUITE,
                "matchup_sha256": canonical_sha256(selected_match().model_dump()),
            }
        )
        for player in contract.anchors[:2]
    ]
    return key, players


def test_selected_four_game_block_preserves_decks_sideboards_and_replay(tmp_path):
    from manabot.eval.rating import bootstrap_population
    from manabot.sim.matchup import selected_match
    from manabot.sim.replay import replay_environment

    key, (random, scripted) = selected_players()
    rows, trace, receipt = play_cell(
        key=key,
        player_a=random,
        player_b=scripted,
        deal_seeds=(83002,),
        out_dir=tmp_path,
    )
    assert len(rows) == 4
    assert {
        (r["seat_decks"][r["player_a_seat"]], r["player_a_seat"]) for r in rows
    } == {(deck, seat) for deck in ("ur_lessons", "gw_allies") for seat in (0, 1)}
    assert all(MatchRow.model_validate(row) for row in rows)
    assert all(row["failure"] is None for row in rows)
    assert receipt["passed"]
    games = read_trace(Path(trace["path"]))
    setup = selected_match()
    for game in games:
        env, _ = replay_environment(game)
        ur_seat = game["seat_decks"].index("ur_lessons")
        assert env.match.hero_sideboard == (
            setup.hero_sideboard if ur_seat == 0 else setup.villain_sideboard
        )
        assert env.match.villain_sideboard == (
            setup.villain_sideboard if ur_seat == 0 else setup.hero_sideboard
        )
        assert env._engine.state_digest() == game["initial_state_digest"]
    assert bootstrap_population(rows, seed=83, replicates=5)["failures"] == 0
    games[0]["match_hypers"]["hero_sideboard"] = {}
    assert not replay_games(games).passed


def test_selected_registration_cannot_claim_other_matchup(tmp_path):
    import pytest

    key, (first, second) = selected_players()
    wrong = first.model_copy(update={"matchup_sha256": "0" * 64})
    with pytest.raises(ValueError, match="not bound"):
        play_cell(
            key=key, player_a=wrong, player_b=second, deal_seeds=(83,), out_dir=tmp_path
        )
    assert not list(tmp_path.iterdir())


def test_game_cap_retains_all_four_failed_prefixes_without_draw_credit(tmp_path):
    import pytest

    from manabot.eval.rating import fit_population

    key, (first, second) = selected_players()
    rows, trace, receipt = play_cell(
        key=key,
        player_a=first,
        player_b=second,
        deal_seeds=(83,),
        out_dir=tmp_path,
        max_commands=1,
    )
    assert len(rows) == 4
    assert all(MatchRow.model_validate(row) for row in rows)
    assert all(
        row["termination_reason"] == "command_cap" and row["score_a"] is None
        for row in rows
    )
    assert receipt["passed"]  # Prefix replay is distinct from successful completion.
    assert all(len(game["decisions"]) == 1 for game in read_trace(Path(trace["path"])))
    with pytest.raises(ValueError, match="do not drop"):
        fit_population(rows)
    draw = {
        **rows[0],
        "failure": None,
        "termination_reason": "draw",
        "terminated": True,
        "score_a": 0.5,
    }
    assert MatchRow.model_validate(draw).score_a == 0.5
    with pytest.raises(ValueError):
        MatchRow.model_validate({**draw, "terminated": False})
    forfeit = {
        **rows[0],
        "termination_reason": "crash",
        "failed_player_id": first.player_id,
        "score_a": 0.0,
    }
    assert MatchRow.model_validate(forfeit).score_a == 0.0
    assert (
        fit_population([forfeit, {**forfeit, "leg": 1, "player_a_seat": 1}]).rows[0][
            "score_a"
        ]
        == 0.0
    )


def _dead_worker(
    connection, game, registrations, checkpoint_paths, max_commands, *_endpoint
):
    import os

    connection.send(("phase", game["seat_players"][0]))
    os._exit(7)


@pytest.mark.parametrize("exit_between_polls", [False, True])
def test_native_worker_crash_and_timeout_are_retained(
    monkeypatch: pytest.MonkeyPatch, exit_between_polls: bool
) -> None:
    from copy import deepcopy

    import manabot.sim.match as match

    _, players = selected_players()
    game = {"seat_players": [p.player_id for p in players], "decisions": []}
    monkeypatch.setattr(
        match, "GAME_WORKER", "tests.eval.test_evaluation_match:_dead_worker"
    )
    if exit_between_polls:
        original_poll = Connection.poll

        def poll_before_worker_exit(
            connection: Connection, timeout: float | None = 0.0
        ) -> bool:
            ready = original_poll(connection, timeout)
            if ready and timeout:
                # Model a timed poll that missed the final phase just before
                # the worker exited. The next nonblocking poll sees its bytes.
                time.sleep(0.1)
                return False
            return ready

        monkeypatch.setattr(Connection, "poll", poll_before_worker_exit)
    # A frozen supervisor clock: the crash, not child startup, ends the game.
    frozen = time.monotonic()

    class _Clock:
        time = staticmethod(time.time)

        @staticmethod
        def monotonic() -> float:
            return frozen

    with monkeypatch.context() as clock:
        clock.setattr("manabot.sim.supervision.time", _Clock)
        crashed = match.play_game(deepcopy(game), players, {}, 10000, 20)
    assert crashed["termination_reason"] == "crash", crashed
    assert crashed["failed_player_id"] == players[0].player_id, crashed
    assert crashed["winner"] is None
    timed_out = match.play_game(deepcopy(game), players, {}, 10000, 0.001)
    assert timed_out["termination_reason"] == "timeout"
    assert timed_out["failed_player_id"] is None
    assert timed_out["winner"] is None


def play_with_failing_player_build(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    events: list[tuple[str, dict[str, object]]],
) -> None:
    """Run one game whose first player raises `error` while being built."""
    from manabot.sim.native_game import execute_game

    _, players = selected_players()
    game = {"player_seeds": {p.player_id: 1 for p in players}}

    def fail(*args: object, **kwargs: object) -> None:
        raise error

    monkeypatch.setattr("manabot.sim.native_game.build_code_player", fail)
    execute_game(game, players, {}, 1, events.append)


def test_python_policy_error_propagates_without_a_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, dict[str, object]]] = []
    with pytest.raises(RuntimeError, match="policy failed"):
        play_with_failing_player_build(
            monkeypatch, RuntimeError("policy failed"), events
        )
    assert all(kind != "result" for kind, _ in events)


def test_native_policy_error_retains_the_responsible_player(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, dict[str, object]]] = []
    play_with_failing_player_build(monkeypatch, AgentError("policy failed"), events)
    result = events[-1][1]
    assert result["termination_reason"] == "crash"
    assert result["failed_player_id"] == selected_players()[1][0].player_id
    assert "policy failed" in result["failure"]


def test_checkpoint_observation_bounds_survive_selected_replay(tmp_path: Path) -> None:
    import torch

    from manabot.backends.torch.checkpoint import save_checkpoint
    from manabot.backends.torch.policy import ActorCritic
    from manabot.env.observation import ObservationSpace
    from manabot.eval.evaluate import (
        validate_player_compatibility,
        validate_registered_player,
    )
    from manabot.infra.config import ModelConfig, ObservationConfig
    from manabot.infra.identity import file_sha256
    from manabot.infra.provenance import runtime_fingerprints
    from manabot.sim.matchup import selected_match
    from manabot.sim.registration import PlayerRegistration
    from manabot.sim.replay import replay_environment

    key, (random, _) = selected_players()
    space = ObservationSpace(
        ObservationConfig(
            max_actions=128,
            max_cards_per_player=96,
            max_permanents_per_player=64,
            max_relations=64,
            max_effects=32,
            max_effect_details=256,
            max_effect_members=128,
        )
    )
    torch.manual_seed(83)
    agent = ActorCritic(space, ModelConfig(world="ur-lessons-vs-gw-allies"))
    path = tmp_path / "fixture.pt"
    from manabot.env.match import Match

    save_checkpoint(
        agent, space, path, player_configs=Match(selected_match()).to_rust()
    )
    runtime = runtime_fingerprints(
        match_config=selected_match(), observation_space=space
    )
    candidate = PlayerRegistration.model_validate(
        {
            **random.model_dump(),
            "player_id": "checkpoint-fixture-83",
            "world": "w2",
            "role": "challenger",
            "runner_kind": "checkpoint",
            "source_sha256": None,
            "checkpoint_sha256": file_sha256(path),
            "checkpoint_bytes": path.stat().st_size,
            "parameter_count": sum(p.numel() for p in agent.parameters()),
            "training_seed": 83,
            "artifact_id": "untrained-fixture-seed-83",
            "evidence_class": "fixture",
            "player_spec": {
                "kind": "checkpoint",
                "deterministic": False,
                "device": "cpu",
                "batch_size": 1,
            },
            "observation_abi_sha256": runtime["observation_abi_sha256"],
            "action_abi_sha256": runtime["action_abi_sha256"],
        }
    )
    validate_player_compatibility(candidate, key, runtime)
    assert {"writer_revision", "stored_programs"}.isdisjoint(candidate.model_dump())
    paths, loaded_space = validate_registered_player(
        candidate, path, backend=TORCH_BACKEND
    )
    assert loaded_space.shapes == space.shapes
    rows, trace, receipt = play_cell(
        key=key,
        player_a=candidate,
        player_b=random,
        deal_seeds=(831,),
        out_dir=tmp_path,
        checkpoint_paths=paths,
        max_commands=2,
    )
    assert receipt["passed"]
    for game in read_trace(Path(trace["path"])):
        env, _ = replay_environment(game)
        assert env.obs_space.shapes == space.shapes
        assert game["termination_reason"] == "command_cap"
    path.write_bytes(b"changed")
    import pytest

    with pytest.raises(RuntimeError, match="SHA-256"):
        validate_registered_player(candidate, path, backend=TORCH_BACKEND)


def test_shared_writer_keeps_eval_pending_unknown_and_torn_records_fail_closed(
    tmp_path: Path,
) -> None:
    from manabot.sim.replay import read_game_journal
    from managym.journal import DurableJournal

    path = tmp_path / "private/game.jsonl"
    journal = DurableJournal(path)
    journal.append(
        ["game", {"decisions": [], "failure": None, "winner": None}], create=True
    )
    journal.append(["pending", {"command": "retained-command"}])
    retained = read_game_journal(path)
    assert retained["failure"] == "execution_outcome_unknown"
    assert retained["pending_decision"] == {"command": "retained-command"}
    assert path.stat().st_mode & 0o777 == 0o600
    with path.open("ab") as output:
        output.write(b'["decision",')
    with pytest.raises(json.JSONDecodeError):
        read_game_journal(path)


def _capture_loss_worker(
    connection: Connection,
    game: dict[str, Any],
    registrations: list[PlayerRegistration],
    checkpoint_paths: dict[str, str],
    max_commands: int,
    *_endpoint: object,
) -> None:
    """Stop inside a captured call, with no resource pressure or polling loop."""
    import os

    import manabot.sim.native_game as native

    original = native.replay_environment

    class LostNative:
        def __init__(self, engine: object) -> None:
            self.engine = engine

        def __getattr__(self, name: str) -> Any:
            return getattr(self.engine, name)

        def step(self, action: int) -> None:
            if game.get("block_native"):
                # Expire the supervisor's injected deadline only once blocked.
                Path(game["blocked_marker"]).touch()
                connection.recv()
            os._exit(7)

    def environment(*args: Any, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        env, observation = original(*args, **kwargs)
        env._engine = LostNative(env._engine)
        return env, observation

    native.replay_environment = environment
    native.execute_game(
        game, registrations, checkpoint_paths, max_commands, connection.send
    )


@pytest.mark.parametrize("block_native", [False, True])
def test_canonical_journal_retains_worker_loss_at_native_boundary(
    tmp_path: Path, block_native: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from manabot.infra.identity import canonical_sha256
    from manabot.sim.matchup import selected_match
    from manabot.sim.supervision import supervise_game
    from managym.recording import read_record
    from managym.replay import walk

    _, players = selected_players()
    game = dict(
        match_id="controlled-native-loss",
        deal_seed=83,
        leg=0,
        seat_players=[p.player_id for p in players],
        player_seeds={p.player_id: 7 for p in players},
        match_hypers=selected_match().model_dump(),
        decisions=[],
        block_native=block_native,
        blocked_marker=str(tmp_path / "blocked"),
        integrity=dict(
            private_exposures=0, root_mutations=0, illegal_actions=0, truncations=0
        ),
    )
    path = tmp_path / "failure.jsonl"
    marker = tmp_path / "blocked"

    class _Clock:
        """The game's budget lasts until the worker is blocked in native code."""

        time = staticmethod(time.time)

        @staticmethod
        def monotonic() -> float:
            return 1e9 if marker.exists() else 0.0

    monkeypatch.setattr("manabot.sim.supervision.time", _Clock)
    settled = supervise_game(
        game,
        players,
        {},
        1,
        3,
        path,
        worker="tests.eval.test_evaluation_match:_capture_loss_worker",
    )
    record = read_record(path)
    assert record.boundary is not None and record.boundary.phase == "executing"
    assert record.games[0].committed == 0
    assert len(record.games[0].actions) == 1
    assert len(settled["decisions"]) == 0
    assert settled["pending_decision"]["frame_sha256"]
    assert settled["termination_reason"] == ("timeout" if block_native else "crash")
    assert settled["game_trace_sha256"] == record.sha256
    assert canonical_sha256(
        record.context["evaluation"]["runtime_identities"]
    ) == canonical_sha256(settled["runtime_identities"])
    replay = walk(record)
    assert list(replay) == []
    assert replay.stop is not None and replay.stop.status == "interrupted"


def test_player_crash_is_an_interrupted_record(monkeypatch: pytest.MonkeyPatch) -> None:
    from manabot.sim.matchup import selected_match
    from manabot.sim.native_game import execute_game
    from managym.recording import GameRecord
    from managym.replay import walk

    _, players = selected_players()

    class BrokenPlayer:
        def act(self, env: object, obs: object) -> int:
            raise AgentError("private policy detail")

    monkeypatch.setattr(
        "manabot.sim.native_game.build_code_player", lambda *a, **kw: BrokenPlayer()
    )
    game = dict(
        match_id="player-crash",
        deal_seed=83,
        leg=0,
        seat_players=[p.player_id for p in players],
        player_seeds={p.player_id: 7 for p in players},
        match_hypers=selected_match().model_dump(),
        decisions=[],
        integrity=dict(
            private_exposures=0, root_mutations=0, illegal_actions=0, truncations=0
        ),
    )
    messages: list[tuple[str, Any]] = []
    execute_game(game, players, {}, 1, messages.append)
    result = messages[-1][1]
    record = GameRecord.model_validate(result["record"])
    assert record.error_class is None and record.error is None
    assert record.execution_outcome == "last_command_succeeded"
    assert not record.needs_reproduction
    assert record.context["evaluation"]["termination_reason"] == "crash"
    assert "private policy detail" in record.context["evaluation"]["failure"]
    end = record.games[0].end
    assert end is not None and end.status == "interrupted" and end.reason == "crash"
    assert "terminated" not in record.context["evaluation"]
    assert "winner" not in record.context["evaluation"]
    replay = walk(record)
    assert list(replay) == []
    assert replay.stop is not None and replay.stop.status == "interrupted"


def test_runner_failure_after_terminal_step_voids_the_view_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from manabot.env.observation import ObservationSpace
    from manabot.infra.config import ObservationConfig
    from manabot.sim.evaluation_records import audit_view
    from manabot.sim.matchup import selected_match
    from manabot.sim.native_game import execute_game
    from managym.recording import GameRecord

    cutoff = ObservationSpace(ObservationConfig(action_overflow="first-legal"))
    monkeypatch.setattr("manabot.sim.native_game.game_input", partial(game_input, cutoff))
    _, players = selected_players()
    game = dict(
        match_id="late-runner-failure",
        deal_seed=83,
        leg=0,
        seat_players=[p.player_id for p in players],
        player_seeds={p.player_id: 7 for p in players},
        match_hypers=selected_match().model_dump(),
        decisions=[],
        integrity=dict(
            private_exposures=0, root_mutations=0, illegal_actions=0, truncations=0
        ),
    )
    messages: list[tuple[str, Any]] = []
    execute_game(game, players, {}, 10_000, messages.append)
    data = messages[-1][1]["record"]
    end = GameRecord.model_validate(data).games[0].end
    assert end is not None and end.status == "complete"
    assert audit_view(data)["terminated"] is True
    metadata = data["context"]["evaluation"]
    cutoff_context = metadata["policy_action_cutoff"]["context"]["evaluation"]
    assert cutoff_context["termination_reason"] == metadata["termination_reason"]

    data["context"]["evaluation"]["failure"] = "send failed"
    data["context"]["evaluation"]["termination_reason"] = "crash"
    view = audit_view(data)
    assert view["terminated"] is False and view["winner"] is None
    assert view["record"]["games"][0]["end"]["status"] == "complete"
