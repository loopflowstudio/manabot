"""Local policy residency, precision routing and replay-checked batch play."""

from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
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
    serial_games = read_trace(
        serial / "arena" / match.key / "games" / "candidate__opponent.jsonl"
    )
    assert len(serial_games) == 4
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
        games = read_trace(
            out / "arena" / match.key / "games" / "candidate__opponent.jsonl"
        )
        for expected, actual in zip(serial_games, games, strict=True):
            expected_record = expected["record"]["games"][0]
            actual_record = actual["record"]["games"][0]
            for field in ("actions", "digests", "end"):
                assert actual_record[field] == expected_record[field]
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
    play_batch(
        [(full, pairing), (reduced, replace(pairing, precision="bf16"))],
        lambda match, result: outcomes.update({match.key: result}),
        policies=cache,
        output_dir=tmp_path,
    )
    assert cache.loads == 2
    assert calls[:2] == [("float32", 4), ("bf16", 4)]
    assert_replay(tmp_path, full, outcomes[full.key])
    if fail_bf16:
        assert isinstance(outcomes[reduced.key], ForwardError)
        assert str(outcomes[reduced.key]) == "bf16 inference failed"
    else:
        assert_replay(tmp_path, reduced, outcomes[reduced.key])


def test_fifth_policy_releases_the_least_recently_used_forward(tmp_path: Path) -> None:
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
    for checkpoint in checkpoints[:4]:
        cache.forward(checkpoint, "float32")
    cache.forward(checkpoints[0], "float32")
    cache.forward(checkpoints[4], "float32")
    assert cache.loads == 5
    assert evicted == [checkpoints[1].key]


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
        checkpoint.path.write_bytes(b"x" * checkpoint.path.stat().st_size)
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
