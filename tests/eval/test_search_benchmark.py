"""Exercise the internal search protocol through Etude's real match path."""

from collections.abc import Iterator
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter

from etude.errors import EtudeError
from etude.eval.records import (
    CheckpointPlayer,
    Code,
    Environment,
    TournamentRun,
    Version,
)
from etude.eval.result import Result
from etude.jobs import ExperimentState
from etude.reconciler.declarations import asked, read_experiment
from etude.records import RunRecord
import numpy as np
import pytest
import torch

from experiments import search_ladder, search_u1868_meta
from experiments.eval_throughput import checkpoint_ref
from manabot.env.decision_settings import DecisionSettings
from manabot.env.match import Match as EngineMatch
from manabot.eval import search_benchmark as search
from manabot.eval.agents import resident_policies
from manabot.eval.pairing import PARTICIPANTS, pairing_legs
from manabot.policy.game_input import require_search_space
from manabot.sim.matchup import DeckMatchup
from manabot.verify.text_observation import priority_root
import managym
from managym.decision import DecisionFrame
from managym.recording import read_record
from managym.replay import walk
from managym.search import PhysicalSearchWorld, physical_search_worlds
from tests.eval import search_benchmark_experiment
from tests.fixtures.scene_checkpoint import save_scene_checkpoint

FLAT = search.SearchArm(algorithm="flat_mirror", budget=32)
TREE = search.SearchArm(algorithm="mirror_tree", budget=128)
INFERENCE = {
    "backend": "torch",
    "device": "cpu",
    "precision": "float32",
    "layout": {"attention": "padded", "facts": "used_columns"},
    "compiled": False,
}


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


def _root_state(checkpoint: Path, label: str):
    resident = resident_policies("cpu").forward(
        checkpoint_ref(checkpoint, label), "float32"
    )
    space = require_search_space(resident.inputs.space)
    env = managym.Env(seed=11)
    obs, _ = env.reset(EngineMatch().to_rust())
    frame = DecisionFrame.from_json(env.semantic_decision_frame_json())
    prior, value = search.predict_root(resident.active, space.layout, obs)
    return resident, space, env, frame, prior, value


def test_discovered_chooser_delivers_replay_verified_deal(
    tmp_path: Path,
    checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("duckdb")
    from etude.eval.query import read_blobs, statsdb
    from etude.eval.tournament import evaluating

    monkeypatch.setenv("MANABOT_TEST_SEARCH_CHECKPOINT", str(checkpoint))
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cpu")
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
        job.tournament, experiment=state.experiment, directory=store, run="held-chooser"
    ) as run:
        played_deal, incomplete_deal = sorted(
            run.matches, key=lambda match: match.config["seed"]
        )
        run.store(
            incomplete_deal,
            Result(
                tables={
                    "plays": [
                        {"seat": 0, "game": leg, "score": 1.0, "valid": leg != 3}
                        for leg in range(4)
                    ]
                }
            ),
        )
        run.store(played_deal, job.play(played_deal))

    with statsdb(state.experiment, store) as db:
        (held,) = store.rglob("tournament.json")
        result = search.search_results(
            TournamentRun.model_validate_json(held.read_bytes()),
            [search.SearchDeliverySource("held-chooser", db)],
        )
        complete, incomplete = result.deals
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

    with monkeypatch.context() as edit:
        edit.setattr(Path, "read_bytes", edit_chooser)
        report = search_ladder.summarize(state.experiment, ("held-chooser",), store)
        assert "held-chooser" in report
    labeled = search_ladder.MeasuredComparison("custom", result)
    report = search_ladder.render_results("fixture", [labeled])
    assert "torch cpu float32" in report and "/used_columns" in report
    assert "Peak RSS / CUDA reserved" in report
    assert complete.work is not None and complete.work.commands > 0
    assert "1/2" in report and "95% CI" in report
    assert "41093: incomplete replay or timing rows" in report

    # Retry selection reads stored evidence, so both deliveries can share a
    # complete result and differ only in the scorer recorded by Etude.
    retry_result = stored_result(
        0.01, reason="custom", execution={"placement": "local", "threads": 1}
    )
    with evaluating(
        changed.tournament,
        experiment=state.experiment,
        directory=store,
        run="wrong-scorer",
        matches=[incomplete_deal],
    ) as wrong:
        wrong.store(incomplete_deal, retry_result)
    wrong_report = search_ladder.summarize(
        state.experiment, ("held-chooser",), store, retries=("wrong-scorer",)
    )
    assert (
        "1/2 preliminary" in wrong_report and "41093: incomplete replay" in wrong_report
    )

    with evaluating(
        job.tournament,
        experiment=state.experiment,
        directory=store,
        run="replayed-deal",
        matches=[incomplete_deal],
    ) as retry:
        retry.store(incomplete_deal, retry_result)
    replayed = search_ladder.summarize(
        state.experiment,
        ("held-chooser",),
        store,
        retries=("wrong-scorer", "replayed-deal"),
    )
    assert "2/2 preliminary" in replayed and "### Missing deals" not in replayed
    assert "Deliveries: `held-chooser`, `replayed-deal`" in replayed
    assert (
        "41093: incomplete replay or timing rows (replayed in `replayed-deal`)"
        in replayed
    )
    assert "1/2 preliminary" in search_ladder.summarize(
        state.experiment, ("held-chooser",), store
    )


def test_hidden_state_cannot_reach_chooser_and_skips_draw_no_worlds(
    checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resident, space, env, frame, prior, value = _root_state(
        checkpoint, "search-fixture"
    )
    layout = space.layout
    altered = env.clone_env()
    altered.determinize(seed=455, perspective=frame.actor)
    assert altered.state_digest() != env.state_digest()
    assert altered.semantic_viewer_state_hash(
        frame.actor
    ) == env.semantic_viewer_state_hash(frame.actor)
    seed = 37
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
    bucket = search.classify_decision(env.observation_for_player(frame.actor))
    skip = np.zeros_like(prior)
    skip[0] = 1.0
    skipped = search.decision_context(
        env, frame, resident.active, layout, skip, seed, deadline, bucket=bucket
    )
    assert search.flat_mirror_choice(skipped, FLAT).reason == "floor-skip"
    assert not calls
    original = search.decision_context(
        env, frame, resident.active, layout, prior, seed, deadline, bucket=bucket
    )
    other = search.decision_context(
        altered,
        DecisionFrame.from_json(altered.semantic_decision_frame_json()),
        resident.active,
        layout,
        projected,
        seed,
        deadline,
        bucket=search.classify_decision(altered.observation_for_player(frame.actor)),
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


def test_filtering_and_ladder_keep_the_same_seeded_flat_choice(
    checkpoint: Path,
) -> None:
    from experiments import search_filtering

    resident, space, env, frame, prior, _ = _root_state(checkpoint, "test")
    assert len(prior) == len(frame.offers)
    filtering = search_filtering.CONTROL.model_copy(update={"budget": 4, "depth": 2})
    ladder = search.SearchArm(
        algorithm="flat_mirror",
        budget=4,
        params={"depth": 2, "beta": 1.0, "gate": "all", "rollout_mana_payment": None},
    )

    def compare(weights: np.ndarray, seed: int) -> search.SearchChoice:
        ctx = search.decision_context(
            env,
            frame,
            resident.active,
            space.layout,
            weights,
            seed,
            perf_counter() + 10,
            threads=1,
        )
        current = search.flat_mirror_choice(ctx, ladder)
        historical = search_filtering.flat_choice(
            filtering,
            env,
            weights,
            resident.active,
            seed,
            ctx.check_deadline,
        )
        assert current == historical
        return current

    for seed in (37, 738):
        selected = compare(np.full_like(prior, 1 / len(prior)), seed)
        assert not selected.skipped and selected.commands >= selected.root_branches >= 2
    floor = np.zeros_like(prior)
    floor[0] = 1
    assert compare(floor, 37) == search.SearchChoice(0, "floor-skip", skipped=True)


def test_builtin_choosers_default_to_beta_002_and_frozen_carries_params(
    checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arm = search.SearchArm(algorithm="flat_mirror", params={"beta": 1})
    assert arm.positive_float("beta", 0.02) == 1.0
    assert (
        search.SearchArm(algorithm="flat_mirror").positive_float("beta", 0.02) == 0.02
    )
    for invalid in (True, False, 0, -0.5, float("nan"), float("inf"), "0.02"):
        bad = search.SearchArm(algorithm="flat_mirror", params={"beta": invalid})
        with pytest.raises(ValueError, match="positive finite number"):
            bad.positive_float("beta", 0.02)

    assert search_ladder.FROZEN
    for frozen in search_ladder.FROZEN.values():
        assert not frozen.screen.startswith("estimate-")
        assert frozen.observed_seconds > 0
    assert search_ladder.frozen_arm("w384l8", 0.5, "flat_mirror") == search.SearchArm(
        algorithm="flat_mirror", budget=96, params={"beta": 1.0}
    )
    assert search_ladder.frozen_arm("w384l8", 0.5, "mirror_tree") == search.SearchArm(
        algorithm="mirror_tree", budget=256, params={"beta": 1.0}
    )

    resident, space, env, frame, prior, _ = _root_state(checkpoint, "beta-test")
    uniform = np.full_like(prior, 1 / len(prior))
    ctx = search.decision_context(
        env,
        frame,
        resident.active,
        space.layout,
        uniform,
        37,
        perf_counter() + 10,
        bucket=search.classify_decision(env.observation_for_player(frame.actor)),
    )

    seen_flat: list[float] = []
    real_flat = search.flat_mirror

    def spy_flat(*args: object, **kwargs: object) -> search.SearchChoice:
        seen_flat.append(float(kwargs["beta"]))
        return real_flat(*args, **kwargs)

    seen_tree: list[float] = []
    real_tree = search.mirror_tree

    def spy_tree(*args: object, **kwargs: object):
        seen_tree.append(float(kwargs["beta"]))
        return real_tree(*args, **kwargs)

    monkeypatch.setattr(search, "flat_mirror", spy_flat)
    monkeypatch.setattr(search, "mirror_tree", spy_tree)

    search.flat_mirror_choice(
        ctx, search.SearchArm(algorithm="flat_mirror", budget=2, params={"depth": 1})
    )
    search.flat_mirror_choice(
        ctx,
        search.SearchArm(
            algorithm="flat_mirror", budget=2, params={"depth": 1, "beta": 0.25}
        ),
    )
    search.mirror_tree_choice(
        ctx,
        search.SearchArm(
            algorithm="mirror_tree", budget=2, params={"depth": 1, "worlds": 1}
        ),
    )
    search.mirror_tree_choice(
        ctx,
        search.SearchArm(
            algorithm="mirror_tree",
            budget=2,
            params={"depth": 1, "worlds": 1, "beta": 1.0},
        ),
    )
    assert seen_flat == [0.02, 0.25]
    assert seen_tree == [0.02, 1.0]


def test_ladder_environment_excludes_search_ladder_but_external_chooser_hashes_itself(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ladder_path = Path(search_ladder.__file__).resolve()
    external_path = Path(search_benchmark_experiment.__file__).resolve()
    base = search.search_environment()
    jobs = search_ladder.jobs_for(search_ladder.INITIAL)
    assert all(job.tournament.environment.files == base.files for job in jobs)

    dummy = tmp_path / "dummy.pt"
    dummy.write_bytes(b"fixture")
    monkeypatch.setenv("MANABOT_TEST_SEARCH_CHECKPOINT", str(dummy))
    external_before = search_benchmark_experiment.eval_jobs(
        ExperimentState(experiment="search-fixture")
    )[0].tournament.environment.identity

    real_read_bytes = Path.read_bytes

    def mutate(target: Path):
        def fake_read_bytes(path: Path) -> bytes:
            data = real_read_bytes(path)
            return data + b"\n# edit\n" if path.resolve() == target else data

        return fake_read_bytes

    with monkeypatch.context() as edit:
        edit.setattr(Path, "read_bytes", mutate(ladder_path))
        after_ladder = search_ladder.jobs_for(search_ladder.INITIAL)
    assert [j.tournament.environment.identity for j in after_ladder] == [
        j.tournament.environment.identity for j in jobs
    ]

    with monkeypatch.context() as edit:
        edit.setattr(Path, "read_bytes", mutate(external_path))
        external_after = search_benchmark_experiment.eval_jobs(
            ExperimentState(experiment="search-fixture")
        )[0].tournament.environment.identity
    assert external_after != external_before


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
def test_l40s_screen_declares_five_eager_cuda_shards(
    deployment: str, precision: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = search_ladder.INITIAL.model_copy(update={"deployment": deployment})
    stage_path = tmp_path / "screen.json"
    stage_path.write_text(stage.model_dump_json())
    monkeypatch.setenv(search_ladder.STAGE_FILE, str(stage_path))
    discovered = read_experiment(Path(search_ladder.__file__)).eval
    assert discovered is not None
    jobs = asked(discovered, ExperimentState(experiment=search_ladder.EXPERIMENT))
    assert len(jobs) == 5
    assert len({job.environment for job in jobs}) == 5
    assert not any(job.tournament.name.endswith("-raw-vs-raw") for job in jobs)
    for job in jobs:
        assert job.workers == 1
        assert job.max_hours == 2
        assert str(job.max_usd) == "2.50"
        assert "mlx" not in job.extras
        assert {item.name: item.value for item in job.environment} == {
            "MANABOT_EVAL_DEVICE": "cuda",
            "MANABOT_TORCH_COMPILE": "0",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "MANABOT_SEARCH_SHARD": job.tournament.name,
        }
        assert job.tournament is not None
        assert len(job.tournament.seatings) == len(search.SCREEN)
        (match,) = job.tournament.seatings[0].matches()
        deal = search.SearchDeal.model_validate(match.config)
        assert deal.precision == precision
        assert deal.search_execution == search_ladder.L40S
        assert job.tournament.environment.config["execution"] == {
            "device": "cuda",
            "precision": precision,
            "workers": 1,
            "placement": "rp-l40s-s6",
            "threads": 1,
            "compiled": False,
        }
    raw_vs_heuristic = jobs[0]
    assert raw_vs_heuristic.tournament.name.endswith("-raw-vs-heuristic")
    for seating in raw_vs_heuristic.tournament.seatings:
        assert isinstance(seating.players[0], CheckpointPlayer)
        assert search.SearchArm.model_validate(seating.players[0].config) == search.RAW
        assert isinstance(seating.players[1], Code)
        assert seating.players[1].config["version"] == "native-v4"
    for raw, heuristic in zip(jobs[1::2], jobs[2::2], strict=True):
        raw_seatings = raw.tournament.seatings
        heuristic_seatings = heuristic.tournament.seatings
        assert [s.config for s in raw_seatings] == [
            s.config for s in heuristic_seatings
        ]
        for control, anchor in zip(raw_seatings, heuristic_seatings, strict=True):
            assert control.players[0] == anchor.players[0]
            assert isinstance(control.players[1], CheckpointPlayer)
            assert (
                search.SearchArm.model_validate(control.players[1].config) == search.RAW
            )
            assert isinstance(anchor.players[1], Code)
            assert anchor.players[1].config["version"] == "native-v4"


def test_external_chooser_matchups_get_distinct_slots() -> None:
    custom = search.SearchArm(algorithm="top2_flat", budget=32)
    jobs = search.search_eval_jobs(
        deployment=search_ladder.W64_DEPLOYMENT,
        environment=Environment(name="test", files="0" * 64),
        play=search_benchmark_experiment.play,
        arms=(search.RAW, custom),
        panel="screen",
    )
    assert len(jobs) == 3
    assert len({job.environment for job in jobs}) == 3
    assert not any(job.tournament.name.endswith("-raw-vs-raw") for job in jobs)
    for job in jobs:
        shard = {item.name: item.value for item in job.environment}
        assert shard["MANABOT_SEARCH_SHARD"] == job.tournament.name

    three_arm = search.search_eval_jobs(
        deployment=search_ladder.W64_DEPLOYMENT,
        environment=Environment(name="test", files="0" * 64),
        play=search_benchmark_experiment.play,
        arms=(search.RAW, FLAT, TREE),
        panel="screen",
    )
    assert len(three_arm) == 5
    assert not any(job.tournament.name.endswith("-raw-vs-raw") for job in three_arm)

    explicit_raw = search.search_eval_jobs(
        deployment=search_ladder.W64_DEPLOYMENT,
        environment=Environment(name="test", files="0" * 64),
        play=search_benchmark_experiment.play,
        arms=(search.RAW,),
        panel="screen",
        opponents=(search.RAW,),
    )
    assert len(explicit_raw) == 1
    assert explicit_raw[0].tournament.name.endswith("-raw-vs-raw")


def test_stage_cap_counts_both_anchors() -> None:
    stage = search_ladder.Stage.model_validate(
        {
            "max_usd_per_job": "10.01",
            "comparisons": [
                {
                    "name": "flat",
                    "candidate": {"algorithm": "flat_mirror", "budget": 32},
                }
            ],
        }
    )
    with pytest.raises(ValueError, match="USD 20 study cap"):
        search_ladder.jobs_for(stage)


def test_summarize_pairs_anchors_from_separate_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    from etude.eval.tournament import evaluating

    stage = search_ladder.Stage(
        deals=1,
        search_execution=search.SearchExecution(placement="local", threads=1),
        comparisons=(search_ladder.Comparison(name="flat", candidate=FLAT),),
    )
    path = tmp_path / "stage.json"
    path.write_text(stage.model_dump_json())
    runs = ("raw-shard", "heuristic-shard")
    for name, job, wins in zip(
        runs, search_ladder.jobs_for(stage), (3, 2), strict=True
    ):
        with evaluating(
            job.tournament, experiment="test", directory=tmp_path, run=name
        ) as held:
            held.store(
                held.matches[0],
                stored_result(
                    0.49,
                    wins=wins,
                    inference={**INFERENCE, "device": "cuda"},
                    execution={"placement": "local", "threads": 1},
                ),
            )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "search_ladder",
            "summarize",
            "--experiment",
            "test",
            "--input",
            str(tmp_path),
            "--stage",
            str(path),
            "--run",
            runs[0],
            "--run",
            runs[1],
        ],
    )
    search_ladder.main()
    report = capsys.readouterr().out
    assert (
        "| flat | native-v4 | 1/1 | 75.0% [75.0%, 75.0%] | 50.0% [50.0%, 50.0%] |"
        in report
    )
    assert "Not yet held" not in report


def test_search_deal_replays_both_anchor_seatings(checkpoint: Path) -> None:
    deployment = search.SearchDeployment(
        "fixture", checkpoint_ref(checkpoint, "fixture"), "float32", "cpu"
    )
    jobs = search.search_eval_jobs(
        deployment=deployment,
        environment=Environment(name="fixture", files="0" * 64),
        play=search_benchmark_experiment.play,
        arms=(search.SearchArm(algorithm="custom", budget=2, params={"depth": 1}),),
        panel="screen",
        positions=(192,),
    )
    for job, reason in zip(jobs, ("raw", "heuristic"), strict=True):
        (match,) = job.tournament.seatings[0].matches()
        result = job.play(match)
        assert len(result.blobs) == 4
        assert {
            (row["game"], row["deal"]) for row in result.tables["plays"] if row["valid"]
        } == {(leg, 41092) for leg in range(4)}
        assert {
            row["reason"]
            for row in result.tables["search_decisions"]
            if row["seat"] == 1
        } == {reason}


@pytest.mark.parametrize(
    "arm",
    [
        search.SearchArm(
            algorithm="flat_mirror", budget=2, params={"depth": 2, "gate": "all"}
        ),
        search.SearchArm(
            algorithm="mirror_tree", budget=2, params={"depth": 2, "worlds": 1}
        ),
    ],
    ids=lambda arm: arm.algorithm,
)
def test_scene_checkpoint_search_deal_replays(
    tmp_path: Path, arm: search.SearchArm
) -> None:
    path = tmp_path / "scene.safetensors"
    save_scene_checkpoint(path, DecisionSettings())
    deployment = search.SearchDeployment(
        "fixture", checkpoint_ref(path, "fixture"), "float32", "cpu"
    )
    (job,) = search.search_eval_jobs(
        deployment=deployment,
        environment=Environment(name="fixture", files="0" * 64),
        play=search_benchmark_experiment.play,
        arms=(arm,),
        opponents=(None,),
        panel="screen",
        positions=(192,),
    )
    (match,) = job.tournament.seatings[0].matches()
    result = job.play(match)
    assert len(result.blobs) == 4
    assert all(row["valid"] for row in result.tables["plays"])
    assert sum(row["commands"] for row in result.tables["search_decisions"]) > 0


@pytest.mark.parametrize(
    "arguments",
    [("summarize",), ("calibrate", "--comparison", "flat", "--target", "0.5")],
)
def test_ladder_cli_preserves_etude_bucket_uri(
    arguments: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    source = "r2://manabot/jobs/search_ladder"

    def open_store(uri: str) -> None:
        assert uri == source
        raise FileNotFoundError("no delivery yet")

    monkeypatch.setattr(search_ladder, "storage_from_uri", open_store)
    monkeypatch.setattr(
        sys, "argv", ["search_ladder", *arguments, "--run", "held", "--input", source]
    )
    with pytest.raises(FileNotFoundError, match="no delivery yet"):
        search_ladder.main()


def measured(
    label: str,
    deals: tuple[search.DealResult, ...],
    *,
    candidate: search.SearchArm = FLAT,
    opponent: search.SearchArm = search.RAW,
    target: float | None = None,
) -> search_ladder.MeasuredComparison:
    return search_ladder.MeasuredComparison(
        label,
        search.SearchRun(
            name=label,
            pass_id=label,
            candidate=candidate,
            opponent=opponent,
            checkpoint=search_ladder.W64_DEPLOYMENT.checkpoint,
            environment=Environment(name="search-fixture", files="0" * 64),
            deals=tuple(
                replace(deal, execution={"inference": INFERENCE}) for deal in deals
            ),
        ),
        target,
    )


def test_report_pairs_only_shared_complete_deals() -> None:
    low = measured(
        "low",
        (
            search.DealResult(1, score=0, times=((0.50,), (0.01,))),
            search.DealResult(2, score=0.5, times=((0.50,), (0.01,))),
            search.DealResult(3, missing="timeout"),
        ),
    )
    high = measured(
        "high",
        (
            search.DealResult(1, missing="timeout"),
            search.DealResult(2, score=0.5, times=((0.57,), (0.01,))),
            search.DealResult(3, score=1, times=((0.57,), (0.01,))),
        ),
    )
    text = search_ladder.render_results("fixture", [low, high])
    assert "| high − low | +0.0 pp [+0.0, +0.0] (1/3) preliminary |" in text
    assert "| +50.0 pp [+0.0, +100.0] (2/3) |" in text
    assert "2/3 preliminary" in text


def test_report_includes_missed_target_and_duel_ratio() -> None:
    unmatched = measured(
        "duel",
        (search.DealResult(7, score=0.75, times=((0.57,), (0.50,))),),
        candidate=TREE,
        opponent=FLAT,
        target=0.50,
    )
    matched = measured(
        "duel-matched",
        (search.DealResult(7, score=0.75, times=((0.37,), (0.35,))),),
        candidate=search_ladder.frozen_arm("w384l8", 0.5, "mirror_tree"),
        opponent=search_ladder.frozen_arm("w384l8", 0.5, "flat_mirror"),
        target=0.50,
    )
    report = search_ladder.render_results("fixture", [unmatched, matched])
    assert "1.14× (unmatched)" in report and "missed" in report
    assert "1.06× (matched)" in report


def test_throughput_excludes_time_between_retry_attempts() -> None:
    deals = [
        search.DealResult(
            seed,
            run=run,
            score=0.5,
            execution={"search": {"started_ms": start}},
            delivered_ms=start + 60_000,
        )
        for seed, run, start in [(7, "original", 0), (8, "retry", 86_400_000)]
    ]
    assert search_ladder.diagnostics(deals, deals)[6] == "240"


@pytest.mark.parametrize("positions", [(192,), tuple(range(272, 288))])
def test_calibration_rejects_partial_or_wrong_screen(
    positions: tuple[int, ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    deals = tuple(
        search.DealResult(40900 + i, score=0.5, pools=(2 * i, 2 * i + 1))
        for i in positions
    )

    def held(*args: object) -> tuple[list[search_ladder.MeasuredComparison], list[str]]:
        return [measured("flat", deals)], []

    monkeypatch.setattr(search_ladder, "held_comparisons", held)
    with pytest.raises(ValueError, match="exact screen membership"):
        search_ladder.calibrate("test", [("held", None)], tmp_path, "flat", 0.5)


def stored_result(
    seconds: float,
    *,
    inference=INFERENCE,
    execution=None,
    reason: str = "delegated",
    skipped: bool | None = None,
    wins: int | None = None,
    opponent_seconds: float | None = None,
) -> Result:
    from hashlib import sha256

    blobs = [f"replay fixture {leg}".encode() for leg in range(4)]
    return Result(
        blobs=blobs,
        tables={
            "plays": [
                {
                    "seat": 0,
                    "game": leg,
                    "score": 0.5 if wins is None else float(leg < wins),
                    "valid": True,
                    "replay_sha256": sha256(blob).hexdigest(),
                }
                for leg, blob in enumerate(blobs)
            ],
            "search_decisions": [
                {
                    "seat": seat,
                    "game": leg,
                    "seconds": seconds
                    if seat == 0 or opponent_seconds is None
                    else opponent_seconds,
                    "depth": 0,
                    "mean_leaf_ply": 0.0,
                    "root_branches": 0,
                    "commands": 0,
                    "reason": reason,
                    **({"skipped": skipped} if skipped is not None else {}),
                }
                for leg in range(4)
                for seat in (0, 1)
            ],
        },
        execution={"inference": inference, "search": execution or {}},
    )


def test_u1868_readers_pool_greedy_deals_without_split_world_evidence(tmp_path: Path):
    from etude.eval.tournament import evaluating

    for population, wins in (("tla", 3), ("fdn", 1)):
        job = search_u1868_meta.jobs_for(
            population,
            "beta",
            search.SearchDeployment(
                population, search_u1868_meta.U1868_CHECKPOINT, "float32", "cpu"
            ),
            positions=search_u1868_meta.SCREEN[population][:1],
        )[-1]
        result = stored_result(
            0.03, execution={"placement": "local", "threads": 1}, wins=wins
        )
        for row in result.tables["search_decisions"]:
            row.update(
                offer_id="fixture",
                revision=row["seat"],
                turn_phase="early",
                decision_kind="main_sequencing",
                turn_number=1,
                retained_offers=2,
                skipped=False,
                action=0,
                raw_action=1,
                greedy_action=0,
                seed="1",
            )
        with evaluating(
            job.tournament,
            experiment=search_u1868_meta.EXPERIMENT,
            directory=tmp_path,
            run=population,
        ) as held:
            held.store(held.matches[0], result)

    records = search_u1868_meta.read_runs(tmp_path, ("tla", "fdn"), evidence=True)
    for record in records:
        wins = 3 if record.population == "tla" else 1
        assert len(record.legs) == 4
        for (_, game), leg in record.legs.items():
            assert leg.score == float(game < wins)
            assert [row["seat"] for row in leg.decisions] == [0, 1]
            assert all(row["evidence"] is None for row in leg.decisions)
    summary = search_u1868_meta.summarize(records)
    assert "| TLA + FDN | beta-greedy | raw | 50.0%" in summary
    assert "2/2 deals preliminary" in summary


def test_u1868_allocation_summary_pairs_turn_cutoffs_with_fixed_depth(monkeypatch):
    monkeypatch.setenv("MANABOT_SEARCH_BETA", "0.05")
    arms = {
        comparison.label: comparison.arm
        for comparison in search_u1868_meta.comparisons("allocation")
    }
    assert arms["end-of-turn"].params == {
        "beta": 0.05,
        "worlds": 32,
        "depth": 48,
        "turns": 1,
    }
    assert arms["full-turn-cycle"].params == {
        "beta": 0.05,
        "worlds": 32,
        "depth": 64,
        "turns": 2,
    }
    environment = Environment(name="allocation", files="0" * 64)

    def record(label, score, seconds):
        return search_u1868_meta.SearchEvidence(
            "fdn",
            search.SearchRun(
                name=label,
                pass_id=f"allocation-{label}",
                candidate=arms[label],
                opponent=search.RAW,
                checkpoint=search_u1868_meta.U1868_CHECKPOINT,
                environment=environment,
                deals=(search.DealResult(seed=1, score=score, times=(seconds, ())),),
            ),
        )

    summary = search_u1868_meta.summarize(
        [
            record("end-of-turn", 0.75, (0.1, 0.3)),
            record("worlds32", 0.5, (0.2, 0.6)),
            record("depth24", 1, (0.3,)),
        ]
    )
    row = next(
        line for line in summary.splitlines() if "| allocation-end-of-turn |" in line
    )
    assert " | 75.0%" in row
    assert " | +25.0%" in row
    assert " | -25.0%" in row
    assert row.endswith(" | 0.2000 / 0.2900 | 0.50× / 0.50× |")


def test_u1868_gate_summary_uses_matching_strength_and_verified_timing(monkeypatch):
    monkeypatch.delenv("MANABOT_SEARCH_WINNER", raising=False)
    environment = Environment(name="blackwell", files="0" * 64)
    reference_arm = next(
        arm.arm
        for arm in search_u1868_meta.comparisons("confirm")
        if arm.label == "winner"
    )
    gate_arm = next(
        arm.arm
        for arm in search_u1868_meta.comparisons("gates")
        if arm.label == "no-mana-payment"
    )
    assert reference_arm is search.END_OF_TURN_SEARCH
    assert reference_arm.params["gate"] == "all"
    assert reference_arm.params["rollout_mana_payment"] == "manual"
    assert gate_arm.params == {**reference_arm.params, "gate": "no_mana_payment"}

    def deal(seed, score, seconds, timing_issue=None):
        return search.DealResult(
            seed=seed, score=score, times=((seconds,), ()), timing_issue=timing_issue
        )

    def record(label, arm, *deals):
        return search_u1868_meta.SearchEvidence(
            "fdn",
            search.SearchRun(
                name=label,
                pass_id=label,
                candidate=arm,
                opponent=search.RAW,
                checkpoint=search_u1868_meta.U1868_CHECKPOINT,
                environment=environment,
                deals=deals,
            ),
        )

    gate = record(
        "gates-no-mana-payment", gate_arm, deal(1, 0.75, 0.1), deal(2, 0.25, 0.2)
    )
    reference = record(
        "confirm-winner",
        reference_arm,
        deal(1, 0.5, 0.2),
        deal(2, 0.5, 0.8, "unverified timing"),
        deal(3, 1.0, 1.0),
    )
    l40s = replace(
        reference,
        run=replace(
            reference.run, environment=Environment(name="l40s", files="0" * 64)
        ),
    )
    fixed_depth = replace(
        reference,
        run=replace(reference.run, candidate=search_u1868_meta.flat(0.05)),
    )
    summary = search_u1868_meta.summarize((gate, reference, l40s, fixed_depth))
    row = next(
        line for line in summary.splitlines() if "| gates-no-mana-payment |" in line
    )
    assert " | +0.0% [-25.0%, +25.0%], 2/2 deals preliminary | " in row
    assert row.endswith(" | 0.50× / 0.50× |")
    assert "matched all-search arm" in summary


def test_u1868_pairs_heuristic_anchors_by_code_digest_across_declaration_commits():
    raw = search_u1868_meta.SearchEvidence(
        "tla",
        search.SearchRun(
            name="sampled",
            pass_id="confirm-raw",
            candidate=search.RAW,
            opponent=Code(
                name="heuristic", version=Version(commit="a" * 40, source="b" * 64)
            ),
            checkpoint=search_u1868_meta.U1868_CHECKPOINT,
            environment=Environment(name="confirm", files="c" * 64),
            deals=(),
        ),
    )
    opponent = raw.run.opponent
    assert isinstance(opponent, Code)
    version = opponent.version.model_copy(update={"commit": "d" * 40})
    greedy = replace(
        raw,
        run=replace(
            raw.run,
            candidate=search_u1868_meta.RAW_GREEDY,
            opponent=opponent.model_copy(update={"version": version}),
        ),
    )
    assert search_u1868_meta.paired_control(greedy, [raw, greedy]) is raw
    changed_opponent = opponent.model_copy(
        update={"version": version.model_copy(update={"source": "e" * 64})}
    )
    different = replace(greedy, run=replace(greedy.run, opponent=changed_opponent))
    assert search_u1868_meta.paired_control(different, [raw, different]) is None


def test_u1868_retry_fills_missing_deals_from_its_own_delivery():
    complete = search.DealResult(seed=1, run="first", score=0.75)
    missing = search.DealResult(seed=2, run="first", missing="no delivery")
    first = search_u1868_meta.SearchEvidence(
        "tla",
        search.SearchRun(
            name="confirm",
            pass_id="confirm",
            candidate=FLAT,
            opponent=search.RAW,
            checkpoint=search_u1868_meta.U1868_CHECKPOINT,
            environment=Environment(name="confirm", files="a" * 64),
            deals=(complete, missing),
        ),
        {(1, 0): search_u1868_meta.LegEvidence(1.0, [{"action": 1}])},
    )
    delivered = search.DealResult(seed=2, run="retry", score=0.5)
    retry = replace(
        first,
        run=replace(first.run, deals=(delivered,)),
        legs={(2, 0): search_u1868_meta.LegEvidence(0.0, [{"action": 2}])},
    )

    (merged,) = search_u1868_meta.merge_retries((first, retry))
    assert merged.run.deals == (
        complete,
        replace(delivered, original_failure="no delivery"),
    )
    assert merged.legs == first.legs | retry.legs


def test_u1868_horizons_play_both_fixed_depths_and_report_the_duel(
    tmp_path, monkeypatch
):
    from etude.eval.tournament import evaluating

    monkeypatch.setenv("MANABOT_SEARCH_BETA", "0.05")
    run_ids = []
    for population in search_u1868_meta.POPULATIONS:
        jobs = search_u1868_meta.jobs_for(
            population,
            "horizons",
            search.SearchDeployment(
                population, search_u1868_meta.U1868_CHECKPOINT, "float32", "cpu"
            ),
            positions=search_u1868_meta.SCREEN[population][:1],
        )
        duels = set()
        for job in jobs:
            run = job.tournament.name
            run_ids.append(run)
            with evaluating(
                job.tournament,
                experiment=search_u1868_meta.EXPERIMENT,
                directory=tmp_path,
                run=run,
            ) as held:
                (match,) = held.matches
                horizon, fixed = (
                    search.SearchArm.model_validate(player.config)
                    for player in match.players
                )
                assert fixed.algorithm == horizon.algorithm == "flat_mirror"
                assert fixed.params == {
                    "beta": 0.05,
                    "worlds": 32,
                    "depth": fixed.params["depth"],
                }
                assert horizon.params["worlds"] == 32
                assert horizon.params["beta"] == 0.05
                assert (
                    horizon.params["depth"] == {1: 48, 2: 64}[horizon.params["turns"]]
                )
                duels.add((horizon.params["turns"], fixed.params["depth"]))
                held.store(
                    match,
                    stored_result(
                        0.2, execution={"placement": "local", "threads": 1}, wins=3
                    ),
                )
        assert len(jobs) == 4
        assert duels == {(1, 12), (1, 24), (2, 12), (2, 24)}

    assert len(set(run_ids)) == 8
    summary = search_u1868_meta.summarize(
        search_u1868_meta.read_runs(tmp_path, run_ids, evidence=False)
    )
    assert (
        "| TLA + FDN | horizons-end-of-turn-vs-depth12 | flat mirror depth 12 | 75.0%"
        in summary
    )
    assert (
        "| TLA + FDN | horizons-full-turn-cycle-vs-depth24 | flat mirror depth 24 | 75.0%"
        in summary
    )


def test_calibrate_cli_reads_raw_and_custom_members_with_one_pass_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    from etude.eval.tournament import evaluating

    custom = search.SearchArm(algorithm="top2_flat", budget=32)
    root = tmp_path / "test" / "group"
    deployment = replace(
        search_ladder.W64_DEPLOYMENT,
        device="cpu",
        search_execution=search.SearchExecution(placement="local", threads=1),
    )
    jobs = search.search_eval_jobs(
        deployment=deployment,
        environment=Environment(name="test", files="0" * 64),
        play=search_benchmark_experiment.play,
        arms=(search.RAW, custom),
        panel="screen",
        pass_id="initial-top2",
    )
    assert len(jobs) == 3
    for job, seconds in zip(jobs, (0.03, 0.49, 0.55), strict=True):
        with evaluating(
            job.tournament, experiment="test", directory=root, run=job.tournament.name
        ) as run:
            heuristic = isinstance(run.matches[0].players[1], Code)
            for match in run.matches:
                first = match.config["seed"] == 41092
                if seconds == 0.55 and first:
                    continue
                run.store(
                    match,
                    stored_result(
                        seconds,
                        execution={"placement": "local", "threads": 1},
                        wins=1 if heuristic else 4 if first else 3,
                        opponent_seconds=None if heuristic else 0.021,
                    ),
                )
    members = sorted(path.name for path in (root / "test").iterdir() if path.is_dir())
    assert not any(member.endswith("-raw-vs-raw") for member in members)
    (root / "run.json").write_text(
        RunRecord(
            id="test/group",
            experiment="test",
            kind="evaluation",
            members=tuple(f"test/{member}" for member in members),
        ).model_dump_json()
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "search_ladder",
            "calibrate",
            "--experiment",
            "test",
            "--input",
            str(tmp_path),
            "--run",
            "group",
            "--comparison",
            "top2_flat",
            "--target",
            "0.5",
        ],
    )
    search_ladder.main()
    result = json.loads(capsys.readouterr().out)
    # The raw opponent's seat in the candidate match calibrates without raw vs raw.
    assert result["raw_seconds"] == pytest.approx(0.021)
    assert result["closest_budget"] == 32
    assert result["closest_mean_seconds"] == pytest.approx(0.49)
    assert result["next_budget"] is None

    stage = search_ladder.Stage(
        comparisons=(
            search_ladder.Comparison(name="top2", candidate=custom, target_seconds=0.5),
        )
    )
    stage_file = tmp_path / "stage.json"
    stage_file.write_text(stage.model_dump_json())
    with monkeypatch.context() as cli:
        cli.setattr(
            sys,
            "argv",
            [
                "search_ladder",
                "summarize",
                "--experiment",
                "test",
                "--input",
                str(tmp_path),
                "--run",
                "group",
                "--stage",
                str(stage_file),
            ],
        )
        search_ladder.main()
        report = capsys.readouterr().out
    assert "top2_flat vs raw (top2)" in report and "raw vs native-v4" in report
    assert "raw vs raw" not in report
    assert "top2_flat vs native-v4 (top2 / heuristic)" in report
    assert (
        "| w64-screen-initial-top2-raw-vs-heuristic | native-v4 | 16/16 | 50.0% (identity) | 25.0% [25.0%, 25.0%] |"
        in report
    )
    assert (
        "| top2 | native-v4 | 15/16 | 75.0% [75.0%, 75.0%] | 25.0% [25.0%, 25.0%] |"
        in report
    )
    assert "Not yet held" not in report

    # Adding a historical raw-vs-raw shard preserves paired rendering instead of duplicating identity.
    (historical_raw_job,) = search.search_eval_jobs(
        deployment=deployment,
        environment=Environment(name="test", files="0" * 64),
        play=search_benchmark_experiment.play,
        arms=(search.RAW,),
        panel="screen",
        opponents=(search.RAW,),
        pass_id="initial-top2",
    )
    with evaluating(
        historical_raw_job.tournament,
        experiment="test",
        directory=root,
        run=historical_raw_job.tournament.name,
    ) as run:
        for match in run.matches:
            run.store(
                match,
                stored_result(
                    0.02,
                    execution={"placement": "local", "threads": 1},
                    wins=2,
                ),
            )
    members_with_raw = sorted(
        path.name for path in (root / "test").iterdir() if path.is_dir()
    )
    (root / "run.json").write_text(
        RunRecord(
            id="test/group",
            experiment="test",
            kind="evaluation",
            members=tuple(f"test/{member}" for member in members_with_raw),
        ).model_dump_json()
    )
    historical_report = search_ladder.summarize("test", ("group",), tmp_path)
    assert (
        "| w64-screen-initial-top2-raw-vs-raw | native-v4 | 16/16 | 50.0% [50.0%, 50.0%] | 25.0% [25.0%, 25.0%] |"
        in historical_report
    )
    assert "50.0% (identity)" not in historical_report
    # And a stage-labeled raw comparison renders `raw` (without ` / heuristic`) as identity.
    shutil.rmtree(root / "test" / historical_raw_job.tournament.name)
    raw_only = search_ladder.Stage(
        deals=1,
        search_execution=search.SearchExecution(placement="local", threads=1),
        comparisons=(search_ladder.Comparison(name="raw", candidate=search.RAW),),
    )
    (raw_job,) = search_ladder.jobs_for(raw_only)
    with evaluating(
        raw_job.tournament, experiment="test", directory=tmp_path, run="raw-heur-only"
    ) as held:
        held.store(
            held.matches[0],
            stored_result(
                0.03,
                wins=3,
                inference={**INFERENCE, "device": "cuda"},
                execution={"placement": "local", "threads": 1},
            ),
        )
    labeled_raw_report = search_ladder.summarize(
        "test", ("raw-heur-only",), tmp_path, stage=raw_only
    )
    assert (
        "| raw | native-v4 | 1/1 | 50.0% (identity) | 75.0% [75.0%, 75.0%] |"
        in labeled_raw_report
    )
    assert "Not yet held" not in labeled_raw_report


@pytest.mark.parametrize("changed", ["placement", "threads"])
def test_calibration_rejects_a_different_execution_series(
    changed: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deals = tuple(
        search.DealResult(
            d.seed, score=0.5, pools=(d.first, d.second), times=((0.1,), (0.02,))
        )
        for d in map(search_ladder.held_out_deal, search.SCREEN)
    )
    raw = measured("raw", deals, candidate=search.RAW)
    flat = measured("flat", deals)

    def configured(row, **execution):
        return replace(
            row,
            run=replace(
                row.run,
                environment=Environment(
                    name="test",
                    files="0" * 64,
                    config={"execution": execution},
                ),
            ),
        )

    conditions = {"placement": "colab-g4-s8", "threads": 1}
    other = {**conditions, changed: "colab-l4-4x-s2" if changed == "placement" else 8}
    monkeypatch.setattr(
        search_ladder,
        "held_comparisons",
        lambda *_: (
            [configured(raw, **other), configured(flat, **conditions)],
            [],
        ),
    )
    with pytest.raises(ValueError, match="same screen execution settings"):
        search_ladder.calibrate("test", [("held", None)], tmp_path, "flat", 0.5)


def test_named_retry_checks_worker_threads_and_etude_allocation(tmp_path: Path) -> None:
    from etude.eval.query import statsdb
    from etude.eval.tournament import evaluating

    (job,) = search.search_eval_jobs(
        deployment=search_ladder.W64_DEPLOYMENT,
        environment=Environment(name="test", files="0" * 64),
        play=search_benchmark_experiment.play,
        arms=(FLAT,),
        panel="screen",
        opponents=(search.RAW,),
        positions=(192, 193),
    )
    with evaluating(
        job.tournament, experiment="test", directory=tmp_path, run="held"
    ) as held:
        first, second = held.matches
        with pytest.raises(EtudeError, match="leg deadline"):
            held.fail(first, TimeoutError("leg deadline at revision 17"))
        common = {"placement": "rp-l40s-s6", "threads": 1, "attempt": "lease-a"}
        inference = {**INFERENCE, "device": "cuda"}
        held.store(second, stored_result(0.49, inference=inference, execution=common))

    for name, attempt, threads, found_inference in (
        ("wrong-lease", "lease-l4", 1, inference),
        ("wrong-threads", "lease-b", 8, inference),
        ("missing-inference", "lease-b", 1, None),
        ("compiled", "lease-b", 1, {**inference, "compiled": True}),
        ("good-retry", "lease-b", 1, inference),
    ):
        with evaluating(
            job.tournament,
            experiment="test",
            directory=tmp_path,
            matches=[first],
            run=name,
        ) as retry:
            retry.store(
                first,
                stored_result(
                    0.49,
                    inference=found_inference,
                    reason="renamed by delegate",
                    skipped=True,
                    execution={**common, "threads": threads, "attempt": attempt},
                ),
            )
    leases = {
        ("test/original", "lease-a"): "rp-l40s-s6",
        ("test/l4", "lease-l4"): "colab-l4-4x-s2",
        ("test/g4", "lease-b"): "rp-l40s-s6",
    }
    launches = {
        "held": "test/original",
        "wrong-lease": "test/l4",
        **dict.fromkeys(
            ("wrong-threads", "missing-inference", "compiled", "good-retry"), "test/g4"
        ),
    }
    manifest = TournamentRun.model_validate_json(
        (tmp_path / "test" / "held" / "tournament.json").read_bytes()
    )
    invalid = ("wrong-lease", "wrong-threads", "missing-inference", "compiled")
    with statsdb("test", tmp_path) as db:
        rejected = search.search_results(
            manifest,
            [
                search.SearchDeliverySource(name, db, launch=launches[name])
                for name in ("held", *invalid)
            ],
            allocations=leases,
        )
        failure = next(deal for deal in rejected.deals if deal.score is None)
        assert all(
            reason in failure.missing
            for reason in (
                "leg deadline at revision 17",
                "Etude allocation colab-l4-4x-s2",
                "worker placement or native threads",
                "missing or incompatible worker inference",
                "worker compilation mode does not match",
            )
        )
        verified = search.search_results(
            manifest,
            [
                search.SearchDeliverySource(name, db, launch=launches[name])
                for name in ("held", *invalid, "good-retry")
            ],
            allocations=leases,
        )
    assert verified.timing_fingerprint
    recovered = next(deal for deal in verified.deals if deal.run == "good-retry")
    assert "leg deadline at revision 17" in recovered.original_failure
    assert recovered.work.skips == 4


def test_historical_deal_retains_unverified_placement_and_suffix_skips(
    tmp_path: Path,
) -> None:
    from etude.eval.query import statsdb
    from etude.eval.tournament import evaluating

    (job,) = search.search_eval_jobs(
        deployment=search_ladder.W64_DEPLOYMENT,
        environment=Environment(name="test", files="0" * 64),
        play=search_benchmark_experiment.play,
        arms=(FLAT,),
        panel="screen",
        opponents=(search.RAW,),
        positions=(192,),
    )
    tournament = job.tournament.model_copy(
        update={
            "environment": Environment(
                name="test",
                files="0" * 64,
                config={
                    "execution": {
                        "device": "cuda",
                        "precision": "float32",
                        "workers": 1,
                    },
                },
            ),
        }
    )
    with evaluating(
        tournament, experiment="test", directory=tmp_path, run="legacy"
    ) as run:
        run.store(run.matches[0], stored_result(0.1048, reason="floor-skip"))
    manifest = TournamentRun.model_validate_json(
        (tmp_path / "test" / "legacy" / "tournament.json").read_bytes()
    )
    with statsdb("test", tmp_path) as db:
        result = search.search_results(
            manifest, [search.SearchDeliverySource("legacy", db)]
        )
    (deal,) = result.deals
    assert deal.score == 0.5 and deal.work.skips == 4
    assert result.timing_fingerprint is None
    report = search_ladder.summarize("test", ("legacy",), tmp_path)
    assert "placement unverified (historical evidence)" in report
    assert "0.1048 / 0.1048 / 0.1048" in report


def test_retry_can_have_the_same_etude_member_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from etude.eval.tournament import evaluating

    (job,) = search.search_eval_jobs(
        deployment=search_ladder.W64_DEPLOYMENT,
        environment=Environment(name="test", files="0" * 64),
        play=search_benchmark_experiment.play,
        arms=(FLAT,),
        panel="screen",
        opponents=(search.RAW,),
        positions=(192,),
    )
    for launch, attempt in (("original", "lease-a"), ("retry", "lease-b")):
        root = tmp_path / launch
        with evaluating(
            job.tournament, experiment="test", directory=root, run="identical-member"
        ) as run:
            if launch == "original":
                with pytest.raises(EtudeError, match="choice deadline"):
                    run.fail(
                        run.matches[0], TimeoutError("choice deadline at revision 17")
                    )
            else:
                run.store(
                    run.matches[0],
                    stored_result(
                        0.49,
                        inference={**INFERENCE, "device": "cuda"},
                        execution={
                            "placement": "rp-l40s-s6",
                            "threads": 1,
                            "attempt": attempt,
                        },
                    ),
                )
        (root / "run.json").write_text(
            RunRecord(
                id=f"test/{launch}",
                experiment="test",
                kind="evaluation",
                members=("test/identical-member",),
            ).model_dump_json()
        )
    monkeypatch.setattr(
        search_ladder,
        "retained_allocations",
        lambda *_: {
            ("test/original", "lease-a"): "rp-l40s-s6",
            ("test/retry", "lease-b"): "rp-l40s-s6",
        },
    )
    original = search_ladder.summarize("test", ("original",), tmp_path)
    assert (
        "0/1 preliminary" in original and "choice deadline at revision 17" in original
    )
    replayed = search_ladder.summarize(
        "test", ("original",), tmp_path, retries=("retry",)
    )
    assert "1/1 preliminary" in replayed and "0.4900 / 0.4900 / 0.4900" in replayed
    assert (
        "choice deadline at revision 17 (replayed in `retry/test/identical-member`)"
        in replayed
    )
    assert "### Missing deals" not in replayed


def test_probe_and_reserve_have_explicit_deal_indices() -> None:
    assert search.RESERVE == range(380, 436)
    stage = search_ladder.INITIAL.model_copy(update={"pass_id": "probe", "deals": 1})
    reserve = stage.model_copy(
        update={
            "panel": "confirm",
            "pass_id": "reserve",
            "deals": None,
            "positions": (380, 435),
        }
    )
    gap = reserve.model_copy(update={"pass_id": "gap", "positions": (272, 279)})
    for selected, positions in (
        (stage, (192,)),
        (reserve, (380, 435)),
        (gap, (272, 279)),
    ):
        for job in search_ladder.jobs_for(selected):
            assert job.tournament is not None
            deals = [
                search.SearchDeal.model_validate(match.config)
                for seating in job.tournament.seatings
                for match in seating.matches()
            ]
            assert [deal.first // 2 for deal in deals] == list(positions)
            assert all(
                deal.pass_id.startswith(selected.pass_id + "-") for deal in deals
            )


def test_flat_mirror_auto_mana_changes_the_first_rollout_frontier(
    checkpoint: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = resident_policies("cpu").forward(
        checkpoint_ref(checkpoint, "fixture"), "float32"
    )
    # The extra land gives the manual payer a real choice of sources.
    env = priority_root(
        ("Gray Ogre", "Mountain"), ("Mountain", "Plains", "Island", "Forest")
    )
    root = env.snapshot()
    frame = DecisionFrame.from_json(env.semantic_decision_frame_json())
    obs = env.observation_for_player(frame.actor)
    cast = next(
        index
        for index, action in enumerate(obs.action_space.actions)
        if action.action_type == managym.ActionEnum.PRIORITY_CAST_SPELL
    )
    alternative = next(
        index
        for index, action in enumerate(obs.action_space.actions)
        if action.action_type == managym.ActionEnum.PRIORITY_PASS_PRIORITY
    )
    prior = np.zeros(len(frame.offers))
    prior[[cast, alternative]] = 0.5
    ctx = search.decision_context(
        env,
        frame,
        policy.active,
        managym.ObservationLayout(),
        prior,
        37,
        perf_counter() + 10,
        "error",
        bucket=search.classify_decision(obs),
    )
    world = PhysicalSearchWorld(root, 1, list(range(len(prior))))
    ctx = replace(ctx, draw_worlds=lambda count: [world] * count)
    rows: list[list[int]] = []

    def forward(
        self: search.DecisionContext, batch: managym.ObservationBatch
    ) -> tuple[np.ndarray, np.ndarray]:
        rows.append(batch.action_counts)
        return np.zeros((batch.batch_size, max(batch.action_counts))), np.zeros(
            batch.batch_size
        )

    monkeypatch.setattr(search.DecisionContext, "forward", forward)
    for payment in (
        {"rollout_mana_payment": "manual"},
        {"rollout_mana_payment": "auto"},
        {},
    ):
        choice = search.flat_mirror_choice(
            ctx,
            search.SearchArm(
                algorithm="flat_mirror",
                params={"worlds": 1, "depth": 1, **payment},
            ),
        )
        assert choice.commands == 2 and choice.truncated_decisions == 0
    manual, auto, default = rows
    assert manual[0] > auto[0] == 1
    assert manual[1:] == auto[1:]
    assert default == auto
    assert env.state_digest() == root.state_digest


def test_search_retains_same_native_prefix_in_root_and_simulation(
    checkpoint: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resident = resident_policies("cpu").forward(
        checkpoint_ref(checkpoint, "fixture"), "float32"
    )
    cap = 2
    layout = managym.ObservationLayout(limits=managym.ObservationLimits(actions=cap))
    lands = managym.Deck(
        {name: 8 for name in ("Island", "Mountain", "Plains", "Swamp", "Forest")}
    )
    matchup = DeckMatchup(
        population_sha256="0" * 64,
        entries=("a", "b"),
        lists=(lands, lands),
        decklists="open",
    )
    env = managym.Env(seed=11)
    env.reset(EngineMatch(matchup.match()).to_rust())
    env.step(0)
    obs, *_ = env.step(0)
    frame = DecisionFrame.from_json(env.semantic_decision_frame_json())
    assert len(frame.offers) > cap
    prior, _ = search.predict_root(resident.active, layout, obs, "first-legal")
    ctx = search.decision_context(
        env,
        frame,
        resident.active,
        layout,
        prior,
        37,
        perf_counter() + 10,
        "first-legal",
        bucket=search.classify_decision(obs),
    )
    assert ctx.offers == frame.offers[:cap]
    assert prior.shape == (cap,)
    (world,) = ctx.draw_worlds(1)
    for action in range(cap):
        branch = world.snapshot.restore(managym.RestoreOptions._rollout())
        branch.step(action)
        assert branch.action_count() > cap

    # Compare native packed actions on both algorithms' first interior ply.
    forwards = []
    vectors = []
    forward = search.DecisionContext.forward
    native_vector = managym.VectorEnv

    def vector(count: int, **options: object) -> managym.VectorEnv:
        vectors.append((count, options["threads"]))
        return native_vector(count, **options)

    def trace(
        self: search.DecisionContext, batch: managym.ObservationBatch
    ) -> tuple[np.ndarray, np.ndarray]:
        assert all(count <= cap for count in batch.action_counts)
        forwards.append((batch.action_counts, batch.tables()["actions"]))
        return forward(self, batch)

    monkeypatch.setattr(search.DecisionContext, "forward", trace)
    monkeypatch.setattr(managym, "VectorEnv", vector)
    flat = search.flat_mirror_choice(
        ctx, search.SearchArm(algorithm="flat_mirror", budget=2, params={"depth": 2})
    )
    assert vectors and all(count > 1 and threads == 1 for count, threads in vectors)
    vectors.clear()
    flat_first = forwards[0]
    forwards.clear()
    tree = search.mirror_tree_choice(
        ctx,
        search.SearchArm(
            algorithm="mirror_tree", budget=6, params={"depth": 2, "worlds": 1}
        ),
    )
    assert vectors and all(count > 1 and threads == 1 for count, threads in vectors)
    assert flat_first == forwards[0]
    assert flat_first[0] == [cap, cap]
    assert flat.truncated_decisions >= 2 and tree.truncated_decisions >= 2
    assert 0 <= flat.action < cap and 0 <= tree.action < cap

    vectors.clear()
    from managym.search import Root

    (delegated,) = ctx.rollout_values(
        [Root.from_physical_worlds(ctx.actor, [world], [0, 1])],
        depth=1,
    )
    assert delegated.commands.tolist() == [[1, 1]]
    assert vectors == [(2, 1)]


@pytest.mark.parametrize(("leg_elapsed", "limit"), [(1.0, "choice"), (3550.0, "leg")])
def test_search_deadline_names_binding_clock(
    checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    leg_elapsed: float,
    limit: str,
) -> None:
    from manabot.policy.game_input import game_input

    pin = checkpoint_ref(checkpoint, "test")
    resident = resident_policies("cpu").forward(pin, "float32")
    space = require_search_space(resident.inputs.space)
    deployment = search.SearchDeployment("test", pin, "float32", "cpu")
    (job,) = search.search_eval_jobs(
        deployment=deployment,
        environment=Environment(name="test", files="0" * 64),
        play=search_benchmark_experiment.play,
        arms=(search.RAW,),
        panel="screen",
        opponents=(search.RAW,),
        positions=(192,),
    )
    (match,) = job.tournament.seatings[0].matches()
    spec = replace(
        search_ladder.smoke_pairing(search.SearchDeal.model_validate(match.config)),
        game_seconds=3600,
    )
    settings = game_input(space, seat_mana=True).settings
    leg = next(iter(pairing_legs(match, spec, dict.fromkeys(PARTICIPANTS, settings))))
    readings = iter((0.0, leg_elapsed, leg_elapsed, leg_elapsed + 121.0))
    monkeypatch.setattr(search, "perf_counter", lambda: next(readings))

    def late(ctx: search.DecisionContext, arm: search.SearchArm) -> search.SearchChoice:
        ctx.check_deadline()
        raise AssertionError("expected the deadline to bind")

    seconds = 120 if limit == "choice" else 3600
    with pytest.raises(
        TimeoutError,
        match=(
            rf"{limit} deadline \({seconds} s\) exceeded at revision \d+, "
            rf"arm \w+ \(raw\), choice elapsed 121\.000 s, leg elapsed {leg_elapsed + 121:.3f} s"
        ),
    ):
        search.play_search_leg(
            spec,
            leg,
            dict.fromkeys(PARTICIPANTS, (late, search.RAW)),
            None,
            resident.active,
            space,
            tmp_path / "deadline.jsonl",
            threads=1,
        )
