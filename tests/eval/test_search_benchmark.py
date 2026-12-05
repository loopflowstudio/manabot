"""Exercise the internal search protocol through Etude's real match path."""

from collections.abc import Iterator
from pathlib import Path
import sys
from time import perf_counter

from etude.controller.declarations import asked, read_experiment
from etude.eval.result import Result
from etude.jobs import ExperimentState
import numpy as np
import pytest
import torch

from experiments import search_ladder
from manabot.env.match import Match as EngineMatch
from manabot.eval import search_benchmark as search
from manabot.eval.agents import resident_policies
from manabot.policy.game_input import require_search_space
import managym
from managym.decision import DecisionFrame
from managym.recording import read_record
from managym.replay import walk
from managym.search import PhysicalSearchWorld, physical_search_worlds
from tests.eval import search_benchmark_experiment


@pytest.fixture
def checkpoint(tmp_path: Path) -> Iterator[Path]:
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        path = tmp_path / "smoke.safetensors"
        search_ladder.smoke_checkpoint(path)
        yield path
    finally:
        torch.set_num_threads(original)


def test_discovery_runs_registered_chooser_in_etude_worker(
    tmp_path: Path,
    checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("duckdb")
    from etude.eval.query import read_blobs, statsdb
    from etude.eval.tournament import evaluating

    monkeypatch.setenv("MANABOT_TEST_SEARCH_CHECKPOINT", str(checkpoint))
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cpu")
    monkeypatch.setenv("ETUDE_HOME", str(tmp_path / "home"))
    source_file = Path(search_benchmark_experiment.__file__)
    state = ExperimentState(experiment="search-fixture")
    discovered = read_experiment(source_file).eval
    assert discovered is not None
    (job,) = asked(discovered, state)
    assert job.play is search_benchmark_experiment.play
    seen = Path.read_bytes

    def edit_chooser(path: Path) -> bytes:
        original = seen(path)
        return (
            original + b"\n# change chooser source\n"
            if path == source_file
            else original
        )

    with monkeypatch.context() as edit:
        edit.setattr(Path, "read_bytes", edit_chooser)
        (changed,) = asked(discovered, state)
    assert (
        changed.tournament.environment.identity != job.tournament.environment.identity
    )

    store = tmp_path / "track"
    with evaluating(
        job.tournament, experiment=state.experiment, directory=store
    ) as run:
        failed_leg = next(
            match for match in run.matches if match.config["seed"] == 41093
        )
        run.store(
            failed_leg,
            Result(
                tables={
                    "plays": [
                        {"seat": 0, "game": leg, "score": 1.0, "valid": leg != 3}
                        for leg in range(4)
                    ]
                }
            ),
        )
        outcome = run.play(job.play, workers=1)
    assert outcome.played == 1

    with statsdb(state.experiment, store) as db:
        complete, incomplete = search.search_results(db, job)
        assert complete.seed == 41092 and complete.missing is None
        assert incomplete.seed == 41093 and incomplete.score is None
        assert incomplete.missing == "incomplete replay or timing rows"
        assert db.execute(
            "select distinct reason from search_decisions where seat = 0"
        ).fetchall() == [("custom",)]
        digests = db.execute(
            "select distinct replay_sha256 from plays where valid and replay_sha256 is not null"
        ).fetchall()
        assert len(digests) == 4
        for digest, blob in read_blobs(db, store, [digest for (digest,) in digests]):
            path = tmp_path / f"{digest}.jsonl"
            path.write_bytes(blob)
            record = read_record(path)
            assert record.skip_trivial
            (game,) = record.games
            assert all(player.disclosure == "open" for player in game.players)
            assert game.actions and all(
                isinstance(action, str) for action in game.actions
            )
            replay = walk(record)
            for decision in replay:
                assert len(decision.observation.action_space.actions) > 1
            assert replay.stop is not None and replay.stop.status == "complete"

    stage = search_ladder.Stage(
        comparisons=(
            search_ladder.Comparison(
                name="custom",
                candidate=search.SearchArm(algorithm="custom", budget=2),
                target_seconds=5,
            ),
        )
    )
    report = search_ladder.render_results(stage, [(complete, incomplete)])
    assert "1/2" in report and "missed" in report and "95% CI" in report
    assert "41093: incomplete replay or timing rows" in report
    proposal = search.calibrate_budget(
        [search.BudgetTiming(2, search.Timing.measure(complete.times[0]))],
        raw_seconds=np.mean(complete.times[1]),
        target=5,
    )
    assert proposal.next_budget == 8


def test_hidden_state_cannot_reach_chooser_and_skips_draw_no_worlds(
    checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from experiments.eval_throughput import checkpoint_ref

    resident = resident_policies("cpu").forward(
        checkpoint_ref(checkpoint, "search-fixture"), "float32"
    )
    layout = require_search_space(resident.inputs.space).layout
    env = managym.Env(seed=11)
    obs, _ = env.reset(EngineMatch().to_rust())
    frame = DecisionFrame.from_json(env.semantic_decision_frame_json())
    altered = env.clone_env()
    altered.determinize(seed=455, perspective=frame.actor)
    assert altered.state_digest() != env.state_digest()
    assert altered.semantic_viewer_state_hash(
        frame.actor
    ) == env.semantic_viewer_state_hash(frame.actor)
    seed = 37
    prior, value = search.predict_root(resident.active, layout, obs)
    projected, altered_value = search.predict_root(
        resident.active, layout, altered.observation_for_player(frame.actor)
    )
    np.testing.assert_array_equal(prior, projected)
    assert altered_value == value

    world = next(
        physical_search_worlds(
            env,
            frame,
            env.semantic_viewer_state_hash(frame.actor),
            seed=seed,
            check=lambda: None,
        )
    )
    calls = []

    def same_world(*args: object, **kwargs: object) -> Iterator[PhysicalSearchWorld]:
        calls.append(1)
        yield world
        yield world

    monkeypatch.setattr(search, "physical_search_worlds", same_world)
    deadline = perf_counter() + 10
    skip = np.zeros_like(prior)
    skip[0] = 1.0
    skipped = search.decision_context(
        env, frame, resident.active, layout, skip, seed, deadline
    )
    assert search.flat_mirror_choice(skipped, search_ladder.FLAT).reason == "floor-skip"
    assert not calls
    original = search.decision_context(
        env, frame, resident.active, layout, prior, seed, deadline
    )
    other = search.decision_context(
        altered,
        DecisionFrame.from_json(altered.semantic_decision_frame_json()),
        resident.active,
        layout,
        projected,
        seed,
        deadline,
    )
    assert original.offers == other.offers and original.actor == other.actor
    assert not any(isinstance(value, managym.Env) for value in vars(original).values())
    assert original.draw_worlds(1) == other.draw_worlds(1) == (world,)
    assert original.draw_worlds(2)[:1] == (world,)
    assert len(calls) == 2
    shallow = search.SearchArm(algorithm="flat_mirror", budget=1, params={"depth": 1})
    assert search.flat_mirror_choice(original, shallow) == search.flat_mirror_choice(
        other, shallow
    )


def test_calibration_freezes_by_band_floor_and_repeated_budget() -> None:
    def row(budget: int, mean: float) -> search.BudgetTiming:
        return search.BudgetTiming(budget, search.Timing(mean, mean, mean))

    def result(*samples: search.BudgetTiming) -> search.Calibration:
        return search.calibrate_budget(samples, raw_seconds=0.02, target=0.5)

    assert result(row(12, 0.13)).next_budget == 48
    assert result(row(52, 0.49)).reason == "in-band"
    assert result(row(1, 0.59)).reason == "floor-too-slow"
    cycle = result(row(2, 0.38), row(3, 0.62))
    assert cycle.reason == "repeated-integer" and cycle.next_budget is None
    assert cycle.closest.budget == 2
    assert not search.Timing(0.52, 0.51, 0.64).meets(0.5)


@pytest.mark.parametrize(
    ("deployment", "precision"), [("w64", "float32"), ("w384l8", "bf16")]
)
def test_colab_screen_declares_cuda_with_pinned_precision(
    deployment: str, precision: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = search_ladder.INITIAL.model_copy(update={"deployment": deployment})
    stage_path = tmp_path / "screen.json"
    stage_path.write_text(stage.model_dump_json())
    monkeypatch.setenv(search_ladder.STAGE_FILE, str(stage_path))
    discovered = read_experiment(Path(search_ladder.__file__)).eval
    assert discovered is not None
    jobs = asked(discovered, ExperimentState(experiment=search_ladder.EXPERIMENT))
    assert len(jobs) == len(stage.comparisons)
    for job in jobs:
        assert job.workers == 1
        assert "mlx" not in job.extras
        assert {item.name: item.value for item in job.environment} == {
            "MANABOT_EVAL_DEVICE": "cuda"
        }
        assert job.tournament is not None
        assert len(job.tournament.seatings) == len(search.SCREEN)
        (match,) = job.tournament.seatings[0].matches()
        assert search.SearchDeal.model_validate(match.config).precision == precision


@pytest.mark.parametrize(
    "arguments",
    [("summarize",), ("calibrate", "--comparison", "flat", "--target", "0.5")],
)
def test_ladder_cli_preserves_etude_bucket_uri(
    arguments: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    from etude.eval import query

    source = "r2://manabot/jobs/search_ladder"

    def open_statsdb(experiment: str, store: str) -> None:
        assert experiment == search_ladder.EXPERIMENT
        assert store == source
        raise FileNotFoundError("no delivery yet")

    monkeypatch.setattr(query, "statsdb", open_statsdb)
    monkeypatch.setattr(sys, "argv", ["search_ladder", *arguments, "--input", source])
    with pytest.raises(FileNotFoundError, match="no delivery yet"):
        search_ladder.main()


def test_score_pairs_only_on_shared_complete_deals_and_reports_duel_ratio() -> None:
    first = [search.DealResult(7, score=0.75), search.DealResult(8, score=0.25)]
    second = [search.DealResult(8, score=0.50), search.DealResult(9, score=0.75)]
    delta = search.score_interval(first, second)
    assert delta is not None and delta.mean == delta.lower == delta.upper == -0.25
    duel = search_ladder.Stage(
        panel="confirm",
        comparisons=(
            search_ladder.Comparison(
                name="duel",
                candidate=search_ladder.TREE,
                opponent=search_ladder.FLAT,
                target_seconds=0.50,
            ),
        ),
    )
    report = search_ladder.render_results(
        duel, [[search.DealResult(7, score=0.75, times=((0.57,), (0.50,)))]]
    )
    assert "1.14×" in report and "missed" in report
