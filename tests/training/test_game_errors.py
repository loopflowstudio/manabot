"""Deterministic failures through the ordinary collector and update boundary."""

from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Literal

import numpy as np
import pytest
import torch

import manabot.backends.torch as torch_backend
from manabot.backends.torch.collection import (
    CollectionSession as TorchCollectionSession,
)
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.policy import ActorCritic
from manabot.backends.torch.rl import transition_gae
from manabot.env.decision_settings import DecisionSettings
from manabot.env.match import Match, Reward
from manabot.env.observation import ObservationSpace, step_buffers
from manabot.infra.config import (
    MatchConfig,
    ModelConfig,
    ObservationConfig,
    RewardConfig,
)
from manabot.infra.identity import canonical_sha256
from manabot.policy.spans import BatchRow
from manabot.sim import match as simulation
from manabot.sim.evaluation_records import stored_game
from manabot.sim.registration import PlayerRegistration
from manabot.sim.replay import read_game_journal, write_trace
from manabot.training.learning import BatchClosure, Learning
from manabot.training.rollout.collection import (
    Collector,
    close_collector,
    collect,
    live_observations,
    open_collector,
)
from manabot.training.state import game_errors
from manabot.training.state.game_errors import (
    GameAttempt,
    GameErrorLedger,
    GameErrorLimit,
    GameErrorPolicy,
    GameErrorState,
    append_attempt,
    open_ledger,
    replay_attempt,
    settle,
)
from manabot.training.updates.ppo import update_iteration
import managym
from managym.recording import RecordedVectorEnv, read_record, runtime_identities
from tests.eval.arena_fixture import arena_fixture
from tests.fixtures.rollout_arrays import trajectory_field
from tests.fixtures.scripted_decisions import marked_rows
from tests.training.game_error_fixtures import (
    _bounded_fixture_replay,
    _payment_match,
    replay_receipt,
)


class ScriptedFailures:
    """Two complete five-move games; stream 1 fails after both seats acted.

    Stream 0 advances before that failure. A replacement uses disjoint visible
    markers so any leaked rows, duplicate steps or cross-game returns are visible.
    """

    skip_trivial = True

    def __init__(
        self,
        collector: Collector,
        *,
        always: bool = False,
        failure_generation: int = 0,
        resource_limit: bool = False,
    ) -> None:
        self.buffers = collector._buffers
        self.space = collector.observation_space
        self.positions = [0, 0]
        self.generation = [0, 0]
        self.steps = [0, 0]
        self.always = always
        self.failure_generation = failure_generation
        self.resource_limit = resource_limit
        self.infos: list[dict[str, Any]] = [{}, {}]

    def observation_rows(self) -> list[BatchRow]:
        return marked_rows(
            self.space,
            [
                10 * i + p + 100 * g
                for i, (p, g) in enumerate(
                    zip(self.positions, self.generation, strict=True)
                )
            ],
        )

    def _acting_player_clocks(self, slots: list[int]) -> list[list[int]]:
        return [[1, 0, 1] for _ in slots]

    def current_agent_indices(self) -> list[int]:
        return [-1 if position == 5 else position % 2 for position in self.positions]

    def current_game_seeds(self) -> list[int]:
        return [row + self.generation[row] * 2 for row in (0, 1)]

    def step_isolated_into_buffers(
        self, actions: list[int], active: list[bool], recover_capacity: bool = False
    ) -> None:
        self.buffers["terminated"].fill(0)
        self.buffers["truncated"].fill(0)
        self.infos = [{}, {}]
        for row, enabled in enumerate(active):
            if not enabled:
                continue
            self.steps[row] += 1
            if self.positions[row] == 3 and (
                self.always
                or (row == 1 and self.generation[row] == self.failure_generation)
            ):
                self.infos[row] = {
                    "game_error": "not enough producible mana",
                    "game_error_class": "AgentError",
                }
                if self.resource_limit:
                    assert recover_capacity
                    self.infos[row].update(
                        game_error="observation capacity exceeded: agent_permanents 41 > 40",
                        game_error_class="ObservationCapacity",
                        game_error_kind="resource_limit",
                    )
                continue
            self.positions[row] += 1
            if self.positions[row] == 5:
                self.buffers["terminated"][row] = 1
                self.infos[row] = {"winner_index": 1}

    def load_slots_into_buffers(self, requests: list[managym.SlotLoad]) -> None:
        for request in requests:
            row = request.slot
            self.generation[row] += 1
            self.positions[row] = 0

    def get_last_info(self) -> list[dict[str, Any]]:
        return self.infos


def agent() -> ActorCritic:
    torch.set_num_threads(1)
    return ActorCritic(
        ObservationSpace(), ModelConfig(attention_on=False, hidden_dim=8)
    )


def attempt(failed: bool, seed: int = 0) -> GameAttempt:
    return GameAttempt(
        stream=0,
        seed=seed,
        seat=0,
        matchup=MatchConfig(),
        outcome="engine_error" if failed else "completed",
        discarded_samples=3 if failed else 0,
        valid_samples=4 if not failed else 0,
    )


def test_unreadable_allowance_uses_settled_games_and_expires() -> None:
    policy = GameErrorPolicy(
        window=4, warmup=4, threshold=0.8, unreadable_threshold=0.25
    )
    failed = GameAttempt(
        stream=0,
        seed=609,
        seat=0,
        matchup=MatchConfig(),
        outcome="unreadable",
        scene_settings=DecisionSettings(),
        unreadable_site="projection.rs:10",
    )
    state = settle(GameErrorState(), failed, policy)
    interrupted = attempt(False).model_copy(update={"outcome": "abandoned"})
    for _ in range(3):
        state = settle(state, attempt(False), policy)
        state = settle(state, interrupted, policy)

    state = settle(
        state, failed.model_copy(update={"unreadable_site": "(1, 7)"}), policy
    )
    assert state.stop_reason is None
    assert state.unreadable_counts == {"projection.rs:10": 1, "(1, 7)": 1}
    assert state.unreadable_recent == [5]


def test_historical_capacity_replay_diverges_at_opening_hand() -> None:
    evidence = read_record(
        Path(__file__).parents[1] / "fixtures/tla-pilot-permanent-capacity.jsonl"
    )
    (game,) = evidence.games
    hero, villain = game.players
    actions: list[int] = []
    for action in game.actions:
        assert isinstance(action, int)
        actions.append(action)
    row = GameAttempt(
        stream=game.stream,
        seed=game.seed,
        seat=1,
        matchup=MatchConfig(
            hero=hero.name,
            villain=villain.name,
            hero_deck=hero.decklist,
            villain_deck=villain.decklist,
            hero_sideboard=hero.sideboard,
            villain_sideboard=villain.sideboard,
            world=hero.world,
        ),
        outcome="resource_limit",
        actions=actions,
        error_class="ObservationCapacity",
        error="observation capacity exceeded: agent_permanents 41 > 40",
        frame_json=game.frame,
        observation=ObservationConfig(
            max_cards_per_player=128,
            max_permanents_per_player=40,
            max_actions=64,
            action_overflow="first-legal",
        ),
    )
    result = replay_attempt(row)
    # The receipt starts at turn one. Its first index is illegal at Keep/Mulligan.
    assert result["status"] == "failed"
    assert result["action_index"] == 0
    assert result["error_class"] == managym.AgentError.__name__
    assert result["matches_binding"] is None
    assert result["at_retained_failure"] is False
    assert result["matches_error"] is False


@pytest.mark.parametrize("error_class", ["ObservationCapacity", "AgentError", None])
def test_resource_limit_replay_checks_binding_and_error_class(
    error_class: str | None,
) -> None:
    match = Match(MatchConfig(hero_deck={"Forest": 12}, villain_deck={"Forest": 12}))
    space = ObservationSpace(ObservationConfig(max_permanents_per_player=1))
    with closing(RecordedVectorEnv(num_envs=1, seed=7)) as vector:
        vector.set_observation_layout(step_buffers(1), layout=space.layout)
        vector.reset_all_into_buffers(match.to_rust())
        for _ in range(16):
            vector.step_isolated_into_buffers([0], recover_capacity=True)
            [info] = vector.get_last_info()
            if "game_error" in info:
                break
        else:
            pytest.fail("game did not exceed its permanent buffer")
        game = vector.game_inputs(0)
    assert info["game_error_class"] == "ObservationCapacity"
    row = GameAttempt(
        stream=game.stream,
        seed=game.seed,
        seat=0,
        matchup=match.config,
        outcome="resource_limit",
        actions=game.actions,
        observation=space.config,
        error=info["game_error"],
        error_class=error_class,
        frame_json=info["game_error_frame"],
    )
    stale = json.loads(info["game_error_frame"])
    stale["schema_version"] -= 1
    rejected = replay_attempt(
        row.model_copy(update={"frame_json": json.dumps(stale, separators=(",", ":"))})
    )
    assert rejected["status"] == "binding_mismatch"
    assert rejected["matches_binding"] is False
    assert rejected["at_retained_failure"] is False
    assert rejected["matches_error"] is None
    assert rejected["action_index"] == len(row.actions) - 1

    result = replay_attempt(row)
    assert result["status"] == "failed"
    assert result["matches_binding"] and result["at_retained_failure"]
    assert result["matches_error"] is (
        None if error_class is None else error_class == "ObservationCapacity"
    )
    assert result["action_index"] == len(row.actions) - 1
    assert "recover_capacity" not in GameErrorPolicy().model_dump()
    assert "observation" not in attempt(False).model_dump()


def _tolerant_collector(
    model: ActorCritic,
    ledger: GameErrorLedger,
    *,
    seats: Literal["one", "both"] = "both",
    closure: BatchClosure = "complete-games",
) -> Collector:
    collector = open_collector(
        model.observation_space,
        Match(),
        Reward(RewardConfig()),
        num_envs=2,
        opponent_mode="self",
        learning_seats=seats,
        batch_closure=closure,
        game_errors=ledger.policy,
        record_attempt=lambda state, row: append_attempt(ledger, state, row, {}),
        numerics=TorchCollectionSession(device="cpu", seed=0, precision="float32"),
    )
    return collector


def test_ledger_keeps_the_identities_bound_at_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    identities = {"engine_extension_sha256": "loaded native bytes"}
    monkeypatch.setattr(game_errors, "runtime_identities", lambda: identities)
    ledger, state = open_ledger(tmp_path / "attempts.jsonl", GameErrorPolicy())
    identities["engine_extension_sha256"] = "rebuilt native bytes"

    append_attempt(ledger, state, attempt(True), {})

    assert json.loads(ledger.path.read_bytes())["identities"] == {
        "engine_extension_sha256": "loaded native bytes"
    }


@pytest.mark.parametrize(
    ("identity_fields", "reason", "matches"),
    [
        ({}, "recorded runtime identities are missing", None),
        ({"engine_extension_sha256": "other"}, "native bytes differ", False),
        ({"engine_recording_source_sha256": "other"}, "engine source differs", False),
    ],
)
def test_ledger_cli_requires_opt_in_for_unverified_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    identity_fields: dict[str, str],
    reason: str,
    matches: bool | None,
) -> None:
    row = attempt(True)
    row.actions = [-1]
    entry: dict[str, object] = {"attempt": row.model_dump(mode="json")}
    if identity_fields:
        entry["identities"] = {**runtime_identities(), **identity_fields}
    path = tmp_path / "recorded.jsonl"
    original = json.dumps(entry) + "\n"
    path.write_text(original)
    argv = ["game_errors", str(path), "--attempt", "1", "--worker"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as refused:
        game_errors.main()
    assert refused.value.code == 2
    error = capsys.readouterr().err
    assert reason in error and "--allow-changed-runtime" in error

    argv.append("--allow-changed-runtime")
    game_errors.main()
    replay = json.loads(capsys.readouterr().out)
    assert replay["matches_runtime"] is matches
    assert replay["status"] == "failed"
    assert path.read_bytes() == original.encode()


@pytest.mark.parametrize(
    ("failed", "reason"),
    [(False, "select a failed attempt"), (True, "must be an object")],
)
def test_ledger_cli_refuses_unreplayable_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failed: bool,
    reason: str,
) -> None:
    path = tmp_path / "attempts.jsonl"
    entry: dict[str, object] = {"attempt": attempt(failed).model_dump(mode="json")}
    if failed:
        entry["identities"] = []
    path.write_text(json.dumps(entry))
    argv = ["game_errors", str(path), "--attempt", "1", "--worker"]
    monkeypatch.setattr(sys, "argv", [*argv, "--allow-changed-runtime"])
    with pytest.raises(SystemExit) as refused:
        game_errors.main()
    assert refused.value.code == 2
    assert reason in capsys.readouterr().err


@pytest.mark.parametrize("threshold", [0.1, 0.25])
def test_strict_threshold_window_and_restart(tmp_path: Path, threshold: float) -> None:
    policy = GameErrorPolicy(threshold=threshold)
    failures = round(threshold * 100)
    ledger, state = open_ledger(tmp_path / "first.jsonl", policy)
    for index in range(99):
        state = append_attempt(ledger, state, attempt(index < failures, index), {})
    assert state.stop_reason is None
    assert state.error_rate > threshold  # warmup has not settled
    assert state.replacement_samples == state.discarded_samples == failures * 3
    assert state.replacement_debt == 0
    # A resumed run can inherit its oldest attempts from before build capture.
    legacy = tmp_path / "legacy.jsonl"
    with ledger.path.open() as source, legacy.open("w") as dest:
        for line in source:
            entry = json.loads(line)
            entry.pop("identities", None)
            dest.write(json.dumps(entry) + "\n")
    restored, restored_state = open_ledger(
        tmp_path / "second.jsonl", policy, parents=[str(legacy)]
    )
    restored_state = append_attempt(restored, restored_state, attempt(False), {})
    assert restored_state.error_rate == threshold
    assert restored_state.stop_reason is None
    restored_state = append_attempt(
        restored, restored_state, attempt(True), {}
    )  # oldest failure falls out
    assert restored_state.error_rate == threshold
    for _ in range(failures - 1):
        restored_state = append_attempt(restored, restored_state, attempt(True), {})
    assert restored_state.stop_reason is None
    restored_state = append_attempt(restored, restored_state, attempt(True), {})
    assert restored_state.error_rate == (failures + 1) / 100
    assert restored_state.stop_reason == "game_error_rate_exceeded"
    _, final_state = open_ledger(
        tmp_path / "third.jsonl", policy, parents=[str(legacy), str(restored.path)]
    )
    assert final_state == restored_state
    assert final_state.replacement_debt == (failures + 1) * 3
    assert (
        GameErrorState.model_validate_json(final_state.model_dump_json()) == final_state
    )
    with pytest.raises(ValueError, match="warmup"):
        GameErrorPolicy(window=10)


@pytest.mark.parametrize("resource_limit", [False, True])
@pytest.mark.parametrize("seats", ["one", "both"])
def test_quarantine_refills_without_leaking_seats_or_returns(
    tmp_path: Path, seats: Literal["one", "both"], resource_limit: bool
) -> None:
    model = agent()
    policy = GameErrorPolicy(threshold=0.25, recover_capacity=resource_limit)
    ledger, _ = open_ledger(tmp_path / "attempts.jsonl", policy)
    collector = _tolerant_collector(model, ledger, seats=seats)
    scripted = ScriptedFailures(collector, resource_limit=resource_limit)
    collector._env = scripted
    batch = collect(collector, model, 1)
    markers = trajectory_field(batch, "agent_player")[:, 0, 0, 0]
    assert not any(10 <= marker < 100 for marker in markers)
    assert scripted.steps == [5, 9]
    assert (
        collector.game_error_state.completed == 2
        and collector.game_error_state.crashed == 1
    )
    attempts = [
        GameAttempt.model_validate(json.loads(line)["attempt"])
        for line in ledger.path.read_text().splitlines()
    ]
    (failure,) = [row for row in attempts if row.outcome != "completed"]
    assert failure.outcome == ("resource_limit" if resource_limit else "engine_error")
    if resource_limit:
        assert failure.observation == model.observation_space.config
    assert collector.game_error_state.discarded_samples == (4 if seats == "both" else 2)
    assert collector.stats.learner_transitions == batch.actions.size
    assert int(batch.dones.sum()) == (4 if seats == "both" else 2)
    _, returns = transition_gae(
        torch.from_numpy(batch.rewards),
        torch.zeros_like(torch.from_numpy(batch.values)),
        torch.from_numpy(batch.dones),
        torch.tensor([999.0]),
        1.0,
        1.0,
    )
    assert set(returns.flatten().tolist()) <= {-1, 1}
    assert not any(collector._pending) and not any(collector._streams)
    learner = Learner(model, "cpu", minibatch_rows=collector.num_envs)
    result = update_iteration(
        torch_backend,
        learner,
        batch,
        Learning(epochs=1, minibatches=1),
        0,
        np.random.default_rng(1),
        iteration=1,
    )
    assert result["rows"] == batch.actions.size
    assert learner.optimizer.state


def test_exact_quota_keeps_learned_rows_and_refills_after_a_capacity_failure(
    tmp_path: Path,
) -> None:
    model = agent()
    policy = GameErrorPolicy(threshold=0.25, recover_capacity=True)
    ledger, _ = open_ledger(tmp_path / "attempts.jsonl", policy)
    collector = _tolerant_collector(model, ledger, seats="one", closure="exact-quota")
    scripted = ScriptedFailures(collector, resource_limit=True)
    collector._env = scripted

    # Stream 1 learns from seat 1: its game pauses at its second decision.
    first = collect(collector, model, 1)
    assert trajectory_field(first, "agent_player")[0, 1, 0, 0] == 11
    assert not first.next_done[1] and collector.game_error_state.crashed == 0

    # That decision overflows. The learned row stays learned, the pending one goes
    # and the replacement game fills the quota.
    second = collect(collector, model, 1)
    assert second.actions.shape == (1, 2)
    assert trajectory_field(second, "agent_player")[0, 1, 0, 0] == 111
    assert not second.dones[0, 1]
    failure = GameAttempt.model_validate(
        json.loads(ledger.path.read_text().splitlines()[-1])["attempt"]
    )
    assert failure.outcome == "resource_limit"
    assert (failure.learned_samples, failure.discarded_samples) == (1, 1)
    assert (
        collector.game_error_state.learned_samples,
        collector.game_error_state.discarded_samples,
    ) == (1, 1)
    assert collector.stats.learner_transitions == 4
    assert not any(collector._pending) and not any(collector._streams)
    assert len(collector._game_actions[1]) == 3

    # The replacement game finishes across the boundary with all of its rows valid.
    collect(collector, model, 1)
    attempts = [
        GameAttempt.model_validate(json.loads(line)["attempt"])
        for line in ledger.path.read_text().splitlines()
    ]
    (replacement,) = [
        row for row in attempts if row.stream == 1 and row.outcome == "completed"
    ]
    assert replacement.valid_samples == 2


def test_all_failures_stop_boundedly_and_count_once_per_game(tmp_path: Path) -> None:
    model = agent()
    policy = GameErrorPolicy(window=4, warmup=4)
    ledger, _ = open_ledger(tmp_path / "attempts.jsonl", policy)
    collector = _tolerant_collector(model, ledger)
    scripted = ScriptedFailures(collector, always=True)
    collector._env = scripted
    with pytest.raises(GameErrorLimit):
        collect(collector, model, 1)
    assert (
        collector.game_error_state.attempted == collector.game_error_state.crashed == 4
    )
    assert collector.game_error_state.completed == collector.stats.games == 0
    assert scripted.steps == [8, 8]
    assert not any(collector._pending) and not any(collector._streams)
    assert collector.stats.learner_transitions == 0


@pytest.mark.parametrize("workers", [1, 2])
def test_native_partial_vector_and_replay(workers: int) -> None:
    model = agent()
    collector = open_collector(
        model.observation_space,
        Match(),
        Reward(RewardConfig()),
        num_envs=3,
        opponent_mode="self",
        workers=workers,
        numerics=TorchCollectionSession(device="cpu", seed=0, precision="float32"),
    )
    try:
        _assert_native_failure_replay(collector)
    finally:
        close_collector(collector)


def _assert_native_failure_replay(collector: Collector) -> None:
    collector._env.step_isolated_into_buffers([0, -1, 0], [True] * 3)
    infos = collector._env.get_last_info()
    assert "game_error" not in infos[0] and "game_error" not in infos[2]
    assert infos[1]["game_error_class"] == "AgentError"
    row = GameAttempt(
        stream=1,
        seed=1,
        seat=0,
        matchup=MatchConfig(),
        outcome="engine_error",
        actions=[-1],
        error_class=infos[1]["game_error_class"],
        error=infos[1]["game_error"],
        frame_json=infos[1]["game_error_frame"],
    )
    replay = replay_attempt(row)
    assert replay["status"] == "failed" and replay["at_retained_failure"]
    assert replay["matches_binding"] and replay["matches_error"]
    # Vector execution retains additional post-error native diagnostics. Scalar
    # replay must reproduce the rejection and frame without discarding that evidence.
    assert row.error is not None
    message, separator, diagnostic = row.error.partition("; native_failure=")
    assert replay["error"] == message
    assert separator
    native = json.loads(diagnostic)
    assert native["seed"] == row.seed
    assert native["failed_action_index"] == row.actions[-1]
    assert native["post_error_state"] is not None
    assert replay["frame"] == row.frame_json
    advanced = live_observations(collector)
    collector._env.load_slots_into_buffers([managym.SlotLoad.fresh(1)])
    assert collector._env.current_game_seeds() == [0, 4, 2]
    current = live_observations(collector)
    np.testing.assert_equal(
        current.select(np.array([0, 2])).batch.tables(),
        advanced.select(np.array([0, 2])).batch.tables(),
    )


@pytest.mark.parametrize(
    "variant",
    [
        "matching",
        "wrong_frame",
        "different_error",
        "different_class",
        "suffix",
        "missing",
        "prefix",
    ],
)
def test_original_failure_is_immutable_and_cli_replays(
    tmp_path: Path, variant: str
) -> None:
    policy = GameErrorPolicy()
    ledger, state = open_ledger(tmp_path / "attempts.jsonl", policy)
    row = attempt(True)
    row.actions = [-1]
    env = managym.Env(seed=row.seed, skip_trivial=True)
    env.reset(Match(row.matchup).to_rust())
    row.frame_json = env.semantic_decision_frame_json()
    with pytest.raises(managym.AgentError) as failure:
        env.step(-1)
    row.error_class = type(failure.value).__name__
    row.error = str(failure.value)
    if variant == "wrong_frame":
        row.frame_json = "{}"
    elif variant == "different_error":
        row.error = "another rejection"
    elif variant == "different_class":
        row.error_class = "PanicException"
    elif variant == "suffix":
        row.error += '; native_failure={"post_error_state":"retained"}'
    elif variant == "missing":
        row.frame_json = row.error_class = row.error = None
    elif variant == "prefix":
        row.actions.append(0)
    state = append_attempt(ledger, state, row, {})
    allowance = state.model_dump()
    replay = replay_receipt(ledger.path)
    assert replay["original_outcome"] == row.outcome
    assert replay["status"] == (
        "binding_mismatch" if variant == "wrong_frame" else "failed"
    )
    assert replay["at_retained_failure"] == (variant not in {"wrong_frame", "prefix"})
    assert replay["matches_binding"] is (
        None if variant in {"missing", "prefix"} else variant != "wrong_frame"
    )
    assert replay["matches_error"] is (
        None
        if variant in {"missing", "wrong_frame"}
        else variant not in {"different_error", "different_class"}
    )
    assert state.model_dump() == allowance
    _, inherited_state = open_ledger(
        tmp_path / "child.jsonl", policy, parents=[str(ledger.path)]
    )
    assert inherited_state.model_dump() == allowance


@pytest.mark.parametrize("resource_limit", [False, True])
def test_later_crash_preserves_previous_complete_games(
    tmp_path: Path, resource_limit: bool
) -> None:
    model = agent()
    ledger, _ = open_ledger(
        tmp_path / "attempts.jsonl", GameErrorPolicy(recover_capacity=resource_limit)
    )
    collector = _tolerant_collector(model, ledger)
    collector._env = ScriptedFailures(
        collector, failure_generation=1, resource_limit=resource_limit
    )
    batch = collect(collector, model, 7)
    markers = set(trajectory_field(batch, "agent_player")[:, 0, 0, 0])
    assert markers == set(range(5)) | set(range(10, 15)) | set(range(100, 105)) | set(
        range(210, 215)
    )
    assert collector.game_error_state.completed == 4
    assert collector.game_error_state.crashed == 1
    assert batch.actions.size == collector.stats.learner_transitions == 20
    assert int(batch.dones.sum()) == 8


def test_deadline_retains_incomplete_games_without_regather(tmp_path: Path) -> None:
    """MTG-181 seed 18102: the deadline cut off every stream mid-game."""
    model = agent()
    policy = GameErrorPolicy(window=2, warmup=2)
    ledger, _ = open_ledger(tmp_path / "attempts.jsonl", policy)
    collector = _tolerant_collector(model, ledger)
    scripted = ScriptedFailures(collector)
    collector._env = scripted
    checks = 0

    def deadline() -> None:
        nonlocal checks
        checks += 1
        if checks == 3:
            raise TimeoutError("original allocation deadline")

    with pytest.raises(TimeoutError, match="original allocation"):
        collect(collector, model, 1, check=deadline)
    assert (
        collector.game_error_state.completed == collector.game_error_state.crashed == 0
    )
    assert (
        collector.game_error_state.attempted
        == collector.game_error_state.abandoned
        == 2
    )
    assert (
        collector.game_error_state.abandoned_samples == 4
        and collector.game_error_state.discarded_samples == 0
    )
    assert (
        collector.game_error_state.window == []
        and collector.game_error_state.stop_reason is None
    )
    assert scripted.steps == [2, 2] and scripted.generation == [0, 0]
    receipts = [json.loads(line) for line in ledger.path.read_text().splitlines()]
    assert all(row["attempt"]["outcome"] == "deadline" for row in receipts)
    assert not any(collector._pending) and not any(collector._streams)
    _, restored_state = open_ledger(
        tmp_path / "resumed.jsonl", policy, parents=[str(ledger.path)]
    )
    assert restored_state == collector.game_error_state


def test_deadline_after_real_crashes_counts_only_the_crashes(tmp_path: Path) -> None:
    model = agent()
    policy = GameErrorPolicy(window=4, warmup=4)
    ledger, _ = open_ledger(tmp_path / "attempts.jsonl", policy)
    collector = _tolerant_collector(model, ledger)
    scripted = ScriptedFailures(collector, always=True)
    collector._env = scripted
    checks = 0

    def deadline() -> None:
        nonlocal checks
        checks += 1
        if checks == 7:
            raise TimeoutError("collector exceeded training deadline")

    # Each stream crashes at its fourth step; the deadline lands two steps
    # into both replacement games, before the window reaches its warmup.
    with pytest.raises(TimeoutError):
        collect(collector, model, 1, check=deadline)
    assert scripted.steps == [6, 6]
    assert (
        collector.game_error_state.crashed == 2
        and collector.game_error_state.abandoned == 2
    )
    assert collector.game_error_state.window == [True, True]
    assert collector.game_error_state.stop_reason is None
    outcomes = [
        json.loads(line)["attempt"]["outcome"]
        for line in ledger.path.read_text().splitlines()
    ]
    assert outcomes == ["engine_error", "engine_error", "deadline", "deadline"]
    # Two further real crashes complete warmup and exceed the threshold.
    state = collector.game_error_state
    state = append_attempt(ledger, state, attempt(True), {})
    state = append_attempt(ledger, state, attempt(True), {})
    assert state.stop_reason == "game_error_rate_exceeded"


def test_cancellation_settles_games_as_abandoned(tmp_path: Path) -> None:
    model = agent()
    ledger, _ = open_ledger(
        tmp_path / "attempts.jsonl", GameErrorPolicy(window=2, warmup=2)
    )
    collector = _tolerant_collector(model, ledger)
    collector._env = ScriptedFailures(collector)
    checks = 0

    def cancel() -> None:
        nonlocal checks
        checks += 1
        if checks == 3:
            raise RuntimeError("training cancelled by launcher")

    with pytest.raises(RuntimeError, match="cancelled"):
        collect(collector, model, 1, check=cancel)
    assert (
        collector.game_error_state.abandoned == 2
        and collector.game_error_state.crashed == 0
    )
    assert collector.game_error_state.stop_reason is None
    assert all(
        json.loads(line)["attempt"]["outcome"] == "abandoned"
        for line in ledger.path.read_text().splitlines()
    )


def test_action_limit_is_a_failed_attempt_and_bounded(tmp_path: Path) -> None:
    model = agent()
    policy = GameErrorPolicy(window=2, warmup=2, max_game_actions=2)
    ledger, _ = open_ledger(tmp_path / "attempts.jsonl", policy)
    collector = _tolerant_collector(model, ledger)
    collector._env = ScriptedFailures(collector)
    with pytest.raises(GameErrorLimit):
        collect(collector, model, 1)
    assert (
        collector.game_error_state.completed == 0
        and collector.game_error_state.crashed == 2
    )
    assert all(
        json.loads(line)["attempt"]["outcome"] == "action_limit"
        for line in ledger.path.read_text().splitlines()
    )


def test_truncation_is_not_a_completed_game_or_a_second_reset(tmp_path: Path) -> None:
    class TruncatedGames(ScriptedFailures):
        def step_isolated_into_buffers(
            self, actions: list[int], active: list[bool], recover_capacity: bool = False
        ) -> None:
            super().step_isolated_into_buffers(actions, active)
            if "game_error" in self.infos[1]:
                self.infos[1] = {}
                self.buffers["truncated"][1] = 1

    model = agent()
    ledger, _ = open_ledger(tmp_path / "attempts.jsonl", GameErrorPolicy())
    collector = _tolerant_collector(model, ledger)
    scripted = TruncatedGames(collector)
    collector._env = scripted
    batch = collect(collector, model, 1)
    assert collector.game_error_state.completed == collector.stats.games == 2
    assert collector.game_error_state.crashed == collector.stats.truncations == 1
    assert scripted.generation == [0, 1]
    assert batch.actions.size == 10 and int(batch.dones.sum()) == 4


def _arena_fixture() -> tuple[dict[str, Any], list[PlayerRegistration]]:
    contract = arena_fixture()
    players = list(contract.anchors[:2])
    return {
        "match_id": "payment-failure-fixture",
        "deal_seed": 0,
        "seat_players": [p.player_id for p in players],
        "player_seeds": {p.player_id: 1 for p in players},
        "match_hypers": _payment_match().model_dump(),
        "decisions": [],
        "failure": None,
        "integrity": {
            name: 0
            for name in (
                "private_exposures",
                "root_mutations",
                "illegal_actions",
                "truncations",
            )
        },
    }, players


def test_arena_payment_failure_is_durable_and_replays_boundedly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    game, players = _arena_fixture()
    journal = tmp_path / "attempt.jsonl"
    monkeypatch.setattr(
        simulation,
        "GAME_WORKER",
        "tests.training.game_error_fixtures:_payment_game_worker",
    )
    failed = simulation.play_game(game, players, {}, 1000, 20, journal)
    assert "fixture payment mismatch" in failed["failure"]
    assert failed["winner"] is None and failed["failed_player_id"] is None
    pending = failed["pending_decision"]
    assert pending["revision"] == len(failed["decisions"])
    assert "post_state_digest" not in pending
    assert pending["chosen_offer"]["id"] == pending["command"]["offer_id"]
    assert failed["runtime_identities"]["engine_extension_sha256"]
    assert failed["failure_trace"] and failed["error_class"]
    reconstructed = read_game_journal(journal)
    assert reconstructed == {k: v for k, v in failed.items() if k != "capture_path"}
    assert reconstructed["game_trace_sha256"] == read_record(journal).sha256
    trace = tmp_path / "failure.jsonl.gz"
    write_trace(trace, [stored_game(failed)])
    original = trace.read_bytes(), journal.read_bytes()
    # Install the same deterministic payment fixture in a fresh interpreter;
    # --worker runs the CLI's worker body under this outer hard process bound.
    reproduced = _bounded_fixture_replay("manabot.sim.replay", trace, "--game", 1)
    assert reproduced["matches_binding"] and reproduced["matches_error"]
    assert reproduced["at_retained_failure"]
    assert reproduced["original_outcome"] == "failed"
    assert (trace.read_bytes(), journal.read_bytes()) == original
    # Retained Command traces remain readable too. Construct historical bytes
    # from the audit view; production writes only the canonical record above.
    failed = {
        k: v
        for k, v in failed.items()
        if k not in {"record", "capture_path", "game_trace_sha256"}
    }
    failed["game_trace_sha256"] = canonical_sha256(failed)
    trace = tmp_path / "retained-failure.jsonl.gz"
    write_trace(trace, [failed])
    original = trace.read_bytes(), journal.read_bytes()
    for variant in ("different_error", "missing", "interrupted", "prefix"):
        diagnostic = tmp_path / f"{variant}.jsonl.gz"
        modified = deepcopy(failed)
        if variant == "different_error":
            modified["failure"] = "AgentError: another rejection"
        elif variant == "missing":
            del modified["pending_decision"]["frame_sha256"]
            modified["failure"] = "worker exited without a result"
            modified.pop("error_class", None)
        elif variant == "prefix":
            # The same native rejection now occurs before the retained boundary.
            modified["decisions"].append(deepcopy(modified["pending_decision"]))
        else:
            diagnostic = tmp_path / "interrupted.jsonl"
            modified.pop("game_trace_sha256")
            modified.pop("error_class", None)
            diagnostic.write_text(
                json.dumps(["game", {**modified, "failure": None}]) + "\n"
            )
        if variant != "interrupted":
            modified.pop("game_trace_sha256")
            modified["game_trace_sha256"] = canonical_sha256(modified)
            write_trace(diagnostic, [modified])
        before = diagnostic.read_bytes()
        replay = _bounded_fixture_replay("manabot.sim.replay", diagnostic, "--game", 1)
        assert replay["status"] == (
            "prefix_failed" if variant == "prefix" else "failed"
        )
        assert replay["at_retained_failure"] == (variant != "prefix")
        assert replay["matches_binding"] is (
            None if variant in {"missing", "prefix"} else True
        )
        assert replay["matches_error"] is (
            False
            if variant == "different_error"
            else True
            if variant == "prefix"
            else None
        )
        if variant == "interrupted":
            assert replay["original_outcome"] == "execution_outcome_unknown"
        assert diagnostic.read_bytes() == before
    timeout = subprocess.run(
        [
            sys.executable,
            "-m",
            "manabot.sim.replay",
            str(trace),
            "--game",
            "1",
            "--seconds",
            "0.001",
        ],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert timeout.returncode == 2, timeout.stderr
    assert json.loads(timeout.stdout)["status"] == "replay_timeout"
    # Keep the same fixture execution path and repair its payment arithmetic.
    repaired = _bounded_fixture_replay(
        "manabot.sim.replay", trace, "--game", 1, repaired=True
    )
    assert repaired["status"] == "advanced"
    assert repaired["matches_binding"] and repaired["at_retained_failure"]
    assert repaired["matches_error"] is None
    assert repaired["original_outcome"] == failed["failure"]
    assert (trace.read_bytes(), journal.read_bytes()) == original
    assert trace.stat().st_mode & 0o077 == 0
    assert journal.stat().st_mode & 0o077 == 0
    tampered = deepcopy(failed)
    tampered["pending_decision"]["chosen_offer"]["label"] = "different offer"
    tampered["game_trace_sha256"] = canonical_sha256(
        {k: v for k, v in tampered.items() if k != "game_trace_sha256"}
    )
    write_trace(tmp_path / "tampered.jsonl.gz", [tampered])
    mismatch = _bounded_fixture_replay(
        "manabot.sim.replay", tmp_path / "tampered.jsonl.gz", "--game", 1
    )
    assert mismatch["status"] == "pending_mismatch"
    assert mismatch["matches_binding"] is False
    assert mismatch["at_retained_failure"] is False
    assert mismatch["matches_error"] is None


@pytest.mark.parametrize("hang", [False, True])
def test_arena_lost_worker_retains_acknowledged_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hang: bool
) -> None:
    game, players = _arena_fixture()
    game["test_hang"] = hang
    monkeypatch.setattr(
        simulation,
        "GAME_WORKER",
        "tests.training.game_error_fixtures:_lost_payment_worker",
    )
    journal = tmp_path / "attempt.jsonl"
    # The deadline covers worker startup (spawn, debug-extension import, source
    # hashing). A hung worker sleeps 60 s, so its allowance stays below that.
    game_seconds = 30 if hang else 60
    result = simulation.play_game(game, players, {}, 1000, game_seconds, journal)
    assert result["termination_reason"] == ("timeout" if hang else "crash")
    assert result["pending_decision"]["revision"] == 0
    retained = read_game_journal(journal)
    assert retained["pending_decision"] == result["pending_decision"]
    assert not retained["terminated"] and retained["winner"] is None
    # A journal also remains useful when the parent disappears before settlement.
    unobserved = journal.with_suffix(".pending.jsonl")
    unknown = read_game_journal(unobserved)
    assert unknown["failure"] == "execution_outcome_unknown"
    original = unobserved.read_bytes()
    replay = _bounded_fixture_replay("manabot.sim.replay", unobserved, "--game", 1)
    assert replay["status"] == "advanced"
    assert replay["matches_binding"] and replay["at_retained_failure"]
    assert replay["original_outcome"] == "execution_outcome_unknown"
    assert replay["matches_error"] is None
    assert unobserved.read_bytes() == original


@pytest.mark.parametrize("keep", [False, True])
def test_arena_completed_game_journal_is_kept_only_on_request(
    tmp_path: Path, keep: bool
) -> None:
    game, players = _arena_fixture()
    journal = tmp_path / "attempt.jsonl"
    result = simulation.play_game(
        game, players, {}, 1000, 20, journal, keep_completed=keep
    )
    assert result["failure"] is None and result["terminated"]
    assert journal.exists() == keep


def test_replay_resource_limit_on_a_restored_memory_boundary() -> None:
    config = ObservationConfig(
        max_decision_records=1,
        max_decision_references=128,
        max_decision_reference_details=2048,
        max_decision_members=256,
    )
    space = ObservationSpace(config)
    match = Match(
        MatchConfig(hero_deck={"Mountain": 12}, villain_deck={"Mountain": 12})
    )
    source = managym.Env(seed=42)
    source.reset(match.to_rust())
    for _ in range(4):
        source.step(0)
    vector = RecordedVectorEnv(num_envs=1, decision_memory=True)
    vector.set_observation_layout(step_buffers(1), layout=space.layout)
    vector.reset_all_into_buffers(match.to_rust())
    vector.load_slots_into_buffers(
        [
            managym.SlotLoad.snapshot(
                0,
                source.snapshot(),
                managym.RestoreOptions.shuffle_libraries(
                    17, enable_decision_memory=True
                ),
            )
        ]
    )
    for _ in range(8):
        vector.step_isolated_into_buffers([0], recover_capacity=True)
        [info] = vector.get_last_info()
        if "game_error" in info:
            break
    else:
        pytest.fail("fixture did not overflow its viewer memory")
    assert info["game_error_kind"] == "resource_limit"
    game = vector.game_inputs(0)
    assert (
        not game.decision_memory and game.interventions[-1].op == "set_decision_memory"
    )
    receipt = GameAttempt(
        stream=0,
        seed=game.seed,
        seat=0,
        matchup=match.config,
        outcome="resource_limit",
        actions=game.actions,
        interventions=game.interventions,
        observation=config,
        decision_memory=game.decision_memory,
        frame_json=info["game_error_frame"],
        error_class=info["game_error_class"],
        error=info["game_error"],
    )
    vector.close()
    result = replay_attempt(GameAttempt.model_validate_json(receipt.model_dump_json()))
    assert (
        result["matches_binding"]
        and result["at_retained_failure"]
        and result["matches_error"]
    )
    assert result["action_index"] == len(receipt.actions) - 1
