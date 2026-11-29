"""Local policy residency, precision routing and replay-checked batch play."""

from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import Mock
from weakref import ReferenceType, ref

from etude.checkpoints import CheckpointRef
from etude.eval.agents import ForwardError, ModelForward
from etude.eval.records import Code, Match, checkpoint_player
from etude.eval.result import Result
import numpy as np
import pytest

from manabot.env.observation import ObservationSpace
from manabot.eval import agents
from manabot.eval.agent_loader import load, load_with_precision
from manabot.eval.batch_play import PolicyCache, play_batch
from manabot.eval.pairing import PairingSpec, play_pairing
from manabot.eval.vector import LocalMatches
from manabot.infra.config import ObservationConfig
from manabot.policy.prepare import Prepared
from manabot.sim.heuristic import HEURISTIC_VERSION, heuristic_source_paths
from manabot.sim.registration import EvalPrecision
from manabot.sim.replay import read_trace
from tests.eval.test_vector_eval import (
    _allies_lessons_matchup,
    _fixture_checkpoint,
    cpu_eval as cpu_eval,
    play_local,
)

pytestmark = pytest.mark.usefixtures("cpu_eval")


def heuristic() -> Code:
    return Code(
        name="heuristic",
        source=heuristic_source_paths(),
        config={"max_actions": 64, "version": HEURISTIC_VERSION},
    )


def spec() -> PairingSpec:
    return PairingSpec(_allies_lessons_matchup(), 123, "cross", 60, "fixture-batch")


def uniform(inputs: list[object]) -> list[object]:
    [batch] = inputs
    assert isinstance(batch, Prepared)
    return [np.zeros(batch.legal.shape, dtype=np.float32)]


def assert_replay(out: Path, match: Match, outcome: Result | Exception) -> Result:
    assert isinstance(outcome, Result), outcome
    assert len(outcome.blobs) == 4
    replay = json.loads((out / "arena" / match.key / "replay.json").read_bytes())
    assert replay["passed"] and replay["games"] == 4
    return outcome


def assert_same_games(expected_dir: Path, actual_dir: Path, match: Match) -> None:
    trace = Path("arena") / match.key / "games/candidate__opponent.jsonl"
    expected_games = read_trace(expected_dir / trace)
    assert len(expected_games) == 4
    actual_games = read_trace(actual_dir / trace)
    for expected, actual in zip(expected_games, actual_games, strict=True):
        expected_record = expected["record"]["games"][0]
        actual_record = actual["record"]["games"][0]
        for field in ("actions", "digests", "end"):
            assert actual_record[field] == expected_record[field]


def test_batch_matches_vector_against_heuristic(tmp_path: Path) -> None:
    checkpoint = _fixture_checkpoint(
        tmp_path, 19, ObservationSpace(ObservationConfig())
    )
    opponent = heuristic()
    match = Match(players=(checkpoint_player(checkpoint), opponent), games=4)
    pairing = spec()
    [(baseline_match, baseline)] = play_local(
        LocalMatches(
            [
                (
                    match,
                    (
                        agents.local_forward(load(checkpoint)),
                        agents.build(opponent, {}),
                    ),
                )
            ]
        ),
        lambda _: pairing,
        slots=4,
        output_dir=tmp_path / "vector",
    )
    assert isinstance(baseline, Result), baseline
    assert baseline_match == match
    outcomes: dict[str, Result | Exception] = {}
    out = tmp_path / "batch"
    report = play_batch(
        [(match, pairing)],
        lambda match, result: outcomes.update({match.key: result}),
        policies=PolicyCache(
            lambda ref, precision: load_with_precision(ref, precision, device="cpu")
        ),
        output_dir=out,
    )
    result = assert_replay(out, match, outcomes[match.key])
    assert result.tables["plays"] == baseline.tables["plays"]
    assert result.tables["cards"] == baseline.tables["cards"]
    assert report.matches == 1
    assert max(report.forward_rows) == 4
    assert 0 < report.forward_seconds <= report.play_seconds < report.seconds
    assert report.process_peak_rss_bytes > 0


def test_two_checkpoints_match_scalar_and_stay_verified_across_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    space = ObservationSpace(ObservationConfig())
    first = _fixture_checkpoint(tmp_path, 29, space)
    second = _fixture_checkpoint(tmp_path, 30, space)
    match = Match(
        players=(checkpoint_player(first), checkpoint_player(second)), games=4
    )
    pairing = spec()
    serial = tmp_path / "scalar"
    monkeypatch.setenv("ETUDE_OUTPUT_DIR", str(serial))
    scalar = play_pairing(
        match,
        [load(first), load(second)],
        matchup=pairing.matchup,
        deal=pairing.deal,
        matchup_mode=pairing.matchup_mode,
        game_seconds=pairing.game_seconds,
        arena=pairing.arena,
    )

    hashes: Counter[Path] = Counter()
    file_sha256 = agents.file_sha256

    def hash_checkpoint(path: str | Path) -> str:
        hashes[Path(path)] += 1
        return file_sha256(path)

    monkeypatch.setattr(agents, "file_sha256", hash_checkpoint)
    cache = PolicyCache(
        lambda ref, precision: load_with_precision(ref, precision, device="cpu")
    )
    for run in ("cold", "warm"):
        outcomes: dict[str, Result | Exception] = {}
        out = tmp_path / run
        report = play_batch(
            [(match, pairing)],
            lambda match, result: outcomes.update({match.key: result}),
            policies=cache,
            output_dir=out,
        )
        result = assert_replay(out, match, outcomes[match.key])
        assert result.tables["plays"] == scalar.tables["plays"]
        assert_same_games(serial, out, match)
        assert (report.load_seconds > 0) == (run == "cold")
    assert cache.loads == 2
    assert hashes == {first.path: 1, second.path: 1}


@pytest.mark.parametrize("fail_bf16", [False, True])
def test_mixed_precision_routes_and_isolates_forward_errors(
    tmp_path: Path, fail_bf16: bool
) -> None:
    checkpoint = _fixture_checkpoint(
        tmp_path, 19, ObservationSpace(ObservationConfig())
    )
    players = (checkpoint_player(checkpoint), heuristic())
    full = Match(players=players, games=4, config={"precision": "float32"})
    reduced = Match(players=players, games=4, config={"precision": "bf16"})
    calls: list[tuple[EvalPrecision, int]] = []

    def load_stub(_ref: CheckpointRef, precision: EvalPrecision) -> ModelForward:
        def forward(inputs: list[object]) -> list[object]:
            [batch] = inputs
            assert isinstance(batch, Prepared)
            calls.append((precision, batch.batch))
            if fail_bf16 and precision == "bf16":
                raise RuntimeError("bf16 inference failed")
            return uniform(inputs)

        return forward

    outcomes: dict[str, Result | Exception] = {}
    pairing = spec()
    cache = PolicyCache(load_stub)
    report = play_batch(
        [(full, pairing), (reduced, replace(pairing, precision="bf16"))],
        lambda match, result: outcomes.update({match.key: result}),
        policies=cache,
        output_dir=tmp_path,
    )
    assert cache.loads == 2
    assert calls[:2] == [("float32", 4), ("bf16", 4)]
    assert len(report.forward_rows) == len(calls) - int(fail_bf16)
    assert_replay(tmp_path, full, outcomes[full.key])
    if fail_bf16:
        assert isinstance(outcomes[reduced.key], ForwardError)
        assert str(outcomes[reduced.key]) == "bf16 inference failed"
    else:
        assert_replay(tmp_path, reduced, outcomes[reduced.key])


def test_fifth_policy_releases_the_least_recently_used_idle_forward(
    tmp_path: Path,
) -> None:
    space = ObservationSpace(ObservationConfig())
    checkpoints = [_fixture_checkpoint(tmp_path, i, space) for i in range(5)]
    loaded: dict[str, ReferenceType[ModelForward]] = {}
    evicted: list[str] = []

    def load_stub(checkpoint: CheckpointRef, _precision: EvalPrecision) -> ModelForward:
        def forward(inputs: list[object]) -> list[object]:
            return uniform(inputs)

        loaded[checkpoint.key] = ref(forward)
        return forward

    def on_evict() -> None:
        evicted.extend(key for key, reference in loaded.items() if reference() is None)

    cache = PolicyCache(load_stub, on_evict=on_evict)
    inputs = cache.read(checkpoints[1])
    for checkpoint in checkpoints[:4]:
        cache.forward(checkpoint, "float32")
    with pytest.raises(ValueError, match="all resident policies are active"):
        cache.forward(checkpoints[4], "float32", active=cache.resident_keys())
    cache.forward(checkpoints[0], "float32")
    active: set[tuple[str, EvalPrecision]] = {(inputs.sha256, "float32")}
    cache.forward(checkpoints[4], "float32", active=active)
    assert cache.loads == 5
    assert evicted == [checkpoints[2].key]
    cache.reserve_inputs(slots=1)
    assert cache.read(checkpoints[1]) is inputs


def test_five_policies_fit_through_four_resident_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    space = ObservationSpace(ObservationConfig())
    checkpoints = [_fixture_checkpoint(tmp_path, i, space) for i in range(5)]
    loads: Counter[str] = Counter()
    loaded: list[ReferenceType[ModelForward]] = []
    peak = 0

    def load_stub(checkpoint: CheckpointRef, _precision: EvalPrecision) -> ModelForward:
        nonlocal peak

        def forward(inputs: list[object]) -> list[object]:
            return uniform(inputs)

        loads[checkpoint.key] += 1
        loaded.append(ref(forward))
        peak = max(peak, sum(reference() is not None for reference in loaded))
        return forward

    pairing = spec()
    opponent = heuristic()
    matches = [
        Match(players=(checkpoint_player(checkpoint), opponent), games=4)
        for checkpoint in checkpoints
    ]
    cache = PolicyCache(load_stub, capacity=4)
    # The last deal in input order already has resident weights.
    cache.forward(checkpoints[-1], "float32")
    bind = Mock(wraps=cache.forward)
    monkeypatch.setattr(cache, "forward", bind)
    outcomes: dict[str, Result | Exception] = {}
    play_batch(
        [(match, pairing) for match in matches],
        lambda match, outcome: outcomes.update({match.key: outcome}),
        policies=cache,
        slots=20,
        output_dir=tmp_path,
    )
    assert cache.loads == 5
    assert bind.call_count == len(matches)
    assert loads == {checkpoint.key: 1 for checkpoint in checkpoints}
    assert peak == 4
    assert sum(reference() is not None for reference in loaded) == 4
    for match in matches:
        assert_replay(tmp_path, match, outcomes[match.key])


def test_load_failure_releases_capacity_for_the_waiting_deal(tmp_path: Path) -> None:
    space = ObservationSpace(ObservationConfig())
    first, second = [_fixture_checkpoint(tmp_path, seed, space) for seed in range(2)]
    opponent = heuristic()
    failed = Match(players=(checkpoint_player(first), opponent), games=4)
    waiting = Match(players=(checkpoint_player(second), opponent), games=4)
    failure = RuntimeError("device load failed")

    def load_stub(checkpoint: CheckpointRef, _precision: EvalPrecision) -> ModelForward:
        if checkpoint.key == first.key:
            raise failure
        return uniform

    pairing = spec()
    outcomes: dict[str, Result | Exception] = {}
    play_batch(
        [(failed, pairing), (waiting, pairing)],
        lambda match, outcome: outcomes.update({match.key: outcome}),
        policies=PolicyCache(load_stub, capacity=1),
        slots=8,
        output_dir=tmp_path,
    )
    assert outcomes[failed.key] is failure
    assert_replay(tmp_path, waiting, outcomes[waiting.key])


def test_host_admission_and_residency_errors_do_not_load_weights(
    tmp_path: Path,
) -> None:
    first = _fixture_checkpoint(
        tmp_path, 1, ObservationSpace(ObservationConfig(max_actions=32))
    )
    second = _fixture_checkpoint(
        tmp_path, 2, ObservationSpace(ObservationConfig(max_actions=64))
    )
    match = Match(
        players=(checkpoint_player(first), checkpoint_player(second)), games=4
    )

    def no_load(_ref: CheckpointRef, _precision: EvalPrecision) -> ModelForward:
        pytest.fail("loader was called before host admission")

    for capacity, message in (
        (1, "match needs 2 policies but cache capacity is 1"),
        (2, "players have different vector observation layouts"),
    ):
        outcomes: list[Result | Exception] = []
        report = play_batch(
            [(match, spec())],
            lambda _, outcome: outcomes.append(outcome),
            policies=PolicyCache(no_load, capacity=capacity),
            output_dir=tmp_path,
        )
        [error] = outcomes
        assert isinstance(error, ValueError)
        assert message in str(error)
        assert (report.load_seconds > 0) == (capacity == 2)


def test_duplicate_matches_are_refused_before_emitting(tmp_path: Path) -> None:
    checkpoint = _fixture_checkpoint(
        tmp_path, 19, ObservationSpace(ObservationConfig())
    )
    match = Match(players=(checkpoint_player(checkpoint), heuristic()), games=4)
    pairing = spec()

    def emit(_match: Match, _outcome: Result | Exception) -> None:
        pytest.fail("the duplicate batch must be refused as a whole")

    with pytest.raises(ValueError, match=f"duplicate match key: {match.key}"):
        play_batch(
            [(match, pairing)] * 2,
            emit,
            policies=PolicyCache(lambda _ref, _precision: uniform),
            output_dir=tmp_path,
        )


@pytest.mark.parametrize(
    "invalid",
    [{"sha256": "a" * 64}, {"sha256": None}, {"size_bytes": None}, None],
    ids=["wrong-digest", "missing-digest", "missing-size", "replaced-file"],
)
def test_unverified_checkpoint_never_loads(
    tmp_path: Path, invalid: dict[str, str | None] | None
) -> None:
    checkpoint = _fixture_checkpoint(
        tmp_path, 19, ObservationSpace(ObservationConfig())
    )
    candidate = checkpoint_player(checkpoint)
    opponent = heuristic()
    match = Match(players=(candidate, opponent), games=4)

    def no_load(_ref: CheckpointRef, _precision: EvalPrecision) -> ModelForward:
        pytest.fail("loader was called for an unverified checkpoint")

    cache = PolicyCache(no_load)
    if invalid is None:
        cache.read(checkpoint)
        replacement = checkpoint.path.with_suffix(".replacement")
        replacement.write_bytes(b"x" * checkpoint.path.stat().st_size)
        replacement.replace(checkpoint.path)
    else:
        # Bypass Etude validation to exercise the cache's own receipt checks.
        artifact = checkpoint.artifact.model_copy(update=invalid)
        checkpoint = checkpoint.model_copy(update={"artifact": artifact})
        candidate = candidate.model_copy(update={"checkpoint": checkpoint})
        match = match.model_copy(update={"players": (candidate, opponent)})
    outcomes: list[Result | Exception] = []
    play_batch(
        [(match, spec())],
        lambda _, result: outcomes.append(result),
        policies=cache,
        output_dir=tmp_path,
    )
    [error] = outcomes
    assert isinstance(error, ValueError)
    assert "recorded " in str(error)
    assert cache.loads == 0
