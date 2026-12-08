"""Seat the ExIt comparison from Etude records and play two fixture deals."""

from collections import Counter
from dataclasses import replace
from decimal import Decimal
from functools import partial
from hashlib import sha256
from pathlib import Path

from etude.checkpoints import CheckpointRecord, PolicyKey
from etude.eval.query import read_blobs, statsdb
from etude.eval.records import (
    CheckpointPlayer,
    Code,
    Match,
    Scheduled,
    Seating,
    assemble,
    restore,
)
from etude.eval.result import Result
from etude.eval.tournament import evaluating
from etude.jobs import Checkpoints, EvalJob, ExperimentState, TrainingRunSummary
from etude.reconciler.declarations import asked, read_experiment
from etude.records import ArtifactRef
from etude.train.read import read
from etude.train.records import RowTable
import numpy as np
import pytest
import torch

from experiments import search_exit, search_ladder
from manabot.eval import tla_trophy_deals
from manabot.eval.batch_play import play_deals
from manabot.eval.pairing import PairingSpec
from manabot.eval.search_benchmark import SearchDeal
from manabot.eval.value_lens import LensCapture, RootPack
from manabot.sim.search.decision_bucket import DecisionBucket
from manabot.training.updates.search_target import SearchScores, held_out_q_gain
import managym


def saved_line(
    arm: str,
    seed: int,
    times: tuple[int, ...],
    *,
    artifact: ArtifactRef | None = None,
) -> TrainingRunSummary:
    name = f"{arm}@{seed}"
    return TrainingRunSummary(
        name=name,
        line=name,
        experiment="search_exit",
        launch=arm,
        job=arm,
        seed=seed,
        state="finished",
        checkpoints=Checkpoints(
            CheckpointRecord(
                run=name,
                line=name,
                experiment="search_exit",
                policy=PolicyKey(job=arm, seed=seed),
                ordinal=update + 1,
                file=f"out/policies/{update:08d}-raw.safetensors",
                artifact=artifact
                or ArtifactRef(
                    uri=f"r2://manabot/jobs/search_exit/{name}/{update}.safetensors",
                    sha256="1" * 64,
                    size_bytes=123,
                ),
                at={"updates": update * (seed % 10 + 1), "training_seconds": seconds},
            )
            for update, seconds in enumerate(times)
        ),
    )


def full_state(artifact: ArtifactRef | None = None) -> ExperimentState:
    # The nearest saves have distinct update counts and straddle both targets.
    clocks = ((0, 4400, 4580, 8910, 9100), (0, 4460, 8890, 9000), (0, 4510, 9090))
    return ExperimentState(
        experiment="search_exit",
        runs=tuple(
            saved_line(arm, seed, times, artifact=artifact)
            for arm, times in zip(search_exit.ARMS, clocks, strict=True)
            for seed in search_exit.SEEDS
        ),
    )


def test_active_time_selection_uses_continuations_and_requires_coverage() -> None:
    run = saved_line("exit-pure", 79101, (4500, 4490, 4510, 8950))
    continuation = replace(
        run,
        name="exit-retry",
        checkpoints=Checkpoints(
            (
                run.checkpoints[-1].model_copy(
                    update={
                        "run": "exit-retry",
                        "file": "out/policies/00000008-raw.safetensors",
                        "at": {"updates": 8, "training_seconds": 9080},
                    }
                ),
            )
        ),
    )
    state = ExperimentState(
        experiment="search_exit", runs=(run, replace(continuation, state="running"))
    )
    (running,) = state.lines
    assert search_exit.checkpoint_at(running, 4500) is None

    (short,) = replace(state, runs=(run,)).lines
    assert search_exit.checkpoint_at(short, 9000) is None
    midpoint = search_exit.checkpoint_at(short, 4500)
    assert midpoint is not None and midpoint.at["training_seconds"] == 4490

    (finished,) = replace(state, runs=(run, continuation)).lines
    endpoint = search_exit.checkpoint_at(finished, 9000)
    assert endpoint is not None and endpoint.at["training_seconds"] == 8950


def scheduled(job: EvalJob) -> list[Scheduled]:
    return assemble([job.recorded()]).schedule()


def test_hosted_experiment_jobs_request_packed_resources_within_study_cap() -> None:
    (probe,) = search_exit.training_jobs(probe=True)
    assert probe.name == "throughput-finalists"
    assert probe.seeds == search_exit.SEEDS[:1]
    assert probe.max_usd == Decimal("2.35")
    assert probe.max_hours == 2
    assert probe.max_attempts == 1
    assert search_exit.PROBE_QUALITY in probe.inputs
    training = search_exit.training_jobs()
    assert len(training) == 3
    assert all(job.max_hours == 4.5 for job in training)
    assert all(job.max_attempts == 2 for job in training)
    assert all(
        job.resources == search_exit.tla_trophy.DEFAULT_TRAINING_RESOURCES
        for job in [probe, *training]
    )
    evals = search_exit.eval_jobs(full_state())
    assert all(job.resources == search_exit.DEFAULT_EVAL_RESOURCES for job in evals)
    assert all(job.max_hours >= 2 for job in evals)
    assert (
        Decimal("1.14")
        + probe.max_usd
        + sum(job.max_usd * len(job.seeds) for job in training)
        + sum(job.max_usd for job in evals)
    ) <= Decimal("25.00")


def test_probe_records_disjoint_quality_and_fixed_stream_timings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (job,) = search_exit.training_jobs(fixture=True, probe=True)
    name = "throughput-finalists@79101"
    directory = tmp_path / "track"
    monkeypatch.setenv("ETUDE_EXPERIMENT", "search_exit")
    monkeypatch.setenv("ETUDE_RUN", name)
    monkeypatch.setenv("ETUDE_SEED", "79101")
    monkeypatch.setenv("ETUDE_OUT", str(tmp_path / "out"))
    monkeypatch.setenv("ETUDE_TRACK_DIR", str(directory))
    # Time the challenger regardless of whether two fixture games establish a gain.
    monkeypatch.setattr(
        search_exit,
        "timing_finalists",
        lambda quality, incumbent: [
            teacher for teacher in quality if teacher != incumbent
        ],
    )
    job.train(job.config)

    run = read(directory, "search_exit", name)
    (quality,) = run.read_table("probe/quality", "updates")
    assert run.incomplete == quality.x == 0
    assert len(quality.rows) == 2
    assert {row["roots"] for row in quality.rows} == {4}
    assert all("end_of_turn_paired_q_gain_se" in row for row in quality.rows)
    assert run.points("probe/fit_worlds", "updates").y.tolist() == [4]
    assert run.points("probe/judge_worlds", "updates").y.tolist() == [2]
    assert run.points("probe/games_started", "updates").y.tolist() == [2, 2, 2]
    assert run.points("probe/warmup", "updates").y.tolist() == [1, 0, 0]
    assert all(run.points("probe/peak_process_tree_rss_bytes", "updates").y > 0)
    assert len(run.points("probe/reproducible_overrides_per_wall_second").y) == 3
    np.testing.assert_allclose(
        run.points("probe/retained_labels_per_wall_second", "updates").y,
        run.points("exit/roots", "updates").y
        / run.points("probe/cell_wall_seconds", "updates").y[1:],
    )
    assert len(run.points("probe/phase_seconds/learning", "updates").y) == 4
    breakdown = [
        run.points(f"probe/phase_seconds/{phase}", "updates").y
        for phase in ("prepare", "model_and_check", "readback")
    ]
    assert all(len(seconds) == 4 and np.all(seconds > 0) for seconds in breakdown)
    assert np.all(
        sum(breakdown) <= run.points("probe/phase_seconds/forward", "updates").y
    )


def test_probe_times_the_cheapest_near_best_qualifier_at_the_incumbent_beta(
    tmp_path: Path,
) -> None:
    incumbent = search_exit.PROBE_INCUMBENT
    leader = search_exit.SearchTeacher(rollouts=32, depth=48, turn_horizon=1)
    gated = leader.model_copy(update={"gate": "no_mana_payment"})
    table = RowTable(
        rows=tuple(
            {"teacher": teacher.model_dump(mode="json"), **metrics}
            for teacher, metrics in (
                (incumbent, {"end_of_turn_paired_q_gain": 0.0}),
                (
                    leader,
                    {
                        "end_of_turn_paired_q_gain": 0.004,
                        "end_of_turn_paired_q_gain_se": 0.001,
                    },
                ),
                (
                    gated,
                    {
                        "end_of_turn_paired_q_gain": 0.003,
                        "end_of_turn_paired_q_gain_se": 0.001,
                        "depth_paired_q_gain": -0.007,
                    },
                ),
                (
                    gated.model_copy(update={"rollouts": 64}),
                    {
                        "end_of_turn_paired_q_gain": 0.0045,
                        "end_of_turn_paired_q_gain_se": 0.001,
                    },
                ),
                (
                    leader.model_copy(update={"rollouts": 16}),
                    {
                        "end_of_turn_paired_q_gain": 0.0018,
                        "end_of_turn_paired_q_gain_se": 0.0005,
                    },
                ),
                (
                    leader.model_copy(update={"rollouts": 16, "beta": 0.05}),
                    {
                        "end_of_turn_paired_q_gain": 0.012,
                        "end_of_turn_paired_q_gain_se": 0.001,
                    },
                ),
                (
                    leader.model_copy(update={"beta": 0.10}),
                    {"end_of_turn_paired_q_gain": 0.011},
                ),
            )
        )
    )
    artifact = tmp_path / search_exit.PROBE_QUALITY.name
    artifact.write_text(table.model_dump_json())
    quality = search_exit.held_probe_quality(artifact)

    assert search_exit.timing_finalists(quality, incumbent) == [leader, gated]
    assert quality[gated]["depth_paired_q_gain"] == -0.007


def test_probe_pairs_by_game_and_counts_gate_skips_as_zero_gain() -> None:
    incumbent = search_exit.SearchTeacher(rollouts=4)
    finalist = search_exit.SearchTeacher(
        worlds=2, turn_horizon=1, gate="no_mana_payment"
    )
    prior = np.array([0.5, 0.5])
    depth = SearchScores(
        prior,
        [0, 1],
        np.array([[0.0, 0.0]] * 4 + [[0.7, -0.7]] * 2),
        raw_value=0.0,
    )
    turn = replace(
        depth,
        values=np.array([[-0.5, 0.5]] * 2 + [[1.0, -1.0]] * 2 + [[0.0, 0.8]] * 2),
    )
    bucket = DecisionBucket(
        2, 1, "early", "main_sequencing", "main", "main", "priority", 0, 2, 0.5
    )
    eligible = search_exit.ProbeRoot(1, bucket, (depth, turn), False, (0, 0))
    gated = replace(
        eligible, game_seed=2, bucket=replace(bucket, decision_kind="mana_payment")
    )
    target_beta = 0.1
    alternate_actor = finalist.model_copy(update={"beta": 0.5})
    quality = search_exit.probe_quality(
        (incumbent, finalist, alternate_actor),
        incumbent,
        [eligible, eligible, gated],
        4,
        target_beta,
    )
    row = quality[finalist]
    assert quality[alternate_actor] == row
    gain = held_out_q_gain(
        prior,
        depth.actions,
        turn.values[:2],
        turn.values[-2:],
        alpha=finalist.alpha,
        beta=target_beta,
    )
    assert row["searched_roots"] == 2
    assert row["gate_skipped"] == 1
    assert row["end_of_turn_paired_q_gain"] == pytest.approx(gain / 2)
    assert row["end_of_turn_paired_q_gain_se"] == pytest.approx(gain / 2)
    assert row["depth_paired_q_gain"] < 0


def test_etude_declares_paired_deals_on_the_matched_saves() -> None:
    state = full_state()
    discover = read_experiment(Path(search_exit.__file__)).eval
    assert discover is not None
    assert asked(discover, replace(state, runs=state.runs[:-1])) == []
    jobs = asked(discover, state)
    raw = [job for job in jobs if job.play_batch is not None]
    (lens,) = (job for job in jobs if job.name == search_exit.LENS)
    screen = [job for job in jobs if job.play is not None and job != lens]

    assert len(raw) == 4 and len(screen) == 8
    assert sum(job.max_usd for job in jobs) == 6
    assert all(job.max_attempts == job.workers == 1 for job in jobs)
    assert len({job.name for job in jobs}) == len(jobs)
    all_matches = [call.match.key for job in jobs for call in scheduled(job)]
    assert len(all_matches) == len(set(all_matches)) == 37 * 64 + 8 * 16 + 1
    expected_seconds = {
        "raw-4500s": {"pure-rl": 4580, "exit-pure": 4460, "exit-hybrid": 4510},
        "raw-9000s": {"pure-rl": 8910, "exit-pure": 9000, "exit-hybrid": 9090},
    }
    pairs = Counter()
    for job in raw:
        time, seed = job.name.rsplit("-s", 1)
        for call in scheduled(job):
            first, second = call.match.players
            pairs[first.name, second.name] += 1
            for player in call.match.players:
                if isinstance(player, CheckpointPlayer) and player.name != "warm":
                    ref = player.checkpoint
                    assert ref.policy.seed == int(seed)
                    assert (
                        ref.at["training_seconds"]
                        == expected_seconds[time][player.name]
                    )
                elif isinstance(player, Code):
                    assert player.config["version"] == "native-v4"
                else:
                    assert player.checkpoint == search_exit.WARM_CHECKPOINT
        assert {call.match.config["seed"] for call in scheduled(job)} == set(
            range(40900, 40964)
        )
    assert pairs == {
        ("exit-pure", "pure-rl"): 256,
        ("exit-hybrid", "pure-rl"): 256,
        ("exit-hybrid", "exit-pure"): 256,
        **{
            (arm, opponent): 256
            for arm in search_exit.ARMS
            for opponent in ("warm", "heuristic")
        },
        ("warm", "heuristic"): 64,
    }
    for job in screen:
        assert job.tournament.environment.config["decklists"] == "open"
        assert {call.match.config["seed"] for call in scheduled(job)} == set(
            range(41092, 41108)
        )
        first, second = scheduled(job)[0].match.players
        assert isinstance(first, CheckpointPlayer)
        assert first.config == {
            "algorithm": "flat_mirror",
            "budget": 64,
            "params": {
                "beta": 0.02,
                "depth": 12,
                "gate": "all",
                "rollout_mana_payment": "manual",
            },
        }
        if first.checkpoint != search_exit.WARM_CHECKPOINT:
            ref = first.checkpoint
            assert ref.policy.seed == search_exit.SEEDS[0]
            assert (
                ref.at["training_seconds"]
                == expected_seconds["raw-9000s"][ref.policy.job]
            )
        if isinstance(second, CheckpointPlayer):
            assert second.name == "raw" and second.checkpoint == first.checkpoint
        else:
            assert second.config["version"] == "native-v4"
    for job in (raw[0], screen[0]):
        lowered = job.lower(state)
        digests = {item.sha256 for item in lowered.inputs}
        assert {"1" * 64, search_exit.tla_trophy.corpus_input().sha256} <= digests

    (call,) = scheduled(lens)
    warm, endpoints = map(restore, call.match.players)
    assert warm.checkpoint == search_exit.WARM_CHECKPOINT
    assert isinstance(endpoints, search_exit.LensEndpoints)
    assert LensCapture.model_validate(call.match.config) == LensCapture(
        games=160, roots=128, streams=32
    )
    assert {
        (player.name, player.checkpoint.policy.seed): player.checkpoint.at[
            "training_seconds"
        ]
        for player in endpoints.checkpoints
    } == {
        (arm, seed): seconds
        for arm, seconds in expected_seconds["raw-9000s"].items()
        for seed in search_exit.SEEDS
    }
    assert (
        len(lens.lower(state).inputs) == 8
    )  # corpus and seven distinct checkpoint seats


def test_value_lens_publishes_one_pack_and_scores_both_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cpu")
    monkeypatch.setenv("ETUDE_TRACK_DIR", str(tmp_path / "track"))
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        ref = search_ladder.smoke_checkpoint(
            tmp_path / "fixture.safetensors"
        ).model_copy(update={"at": {"updates": 1600}})
        monkeypatch.setattr(search_exit, "WARM_CHECKPOINT", ref)
        deck = managym.Deck({"Mountain": 8, "Gray Ogre": 8})
        monkeypatch.setattr(
            search_exit.tla_trophy, "playable", lambda split: (deck, deck)
        )
        monkeypatch.setattr(search_exit.tla_trophy, "deck", lambda deck: deck)
        state = full_state(ref.artifact)
        lens = next(
            job for job in search_exit.eval_jobs(state) if job.name == search_exit.LENS
        )
        (seating,) = lens.tournament.seatings
        warm, candidates = map(restore, seating.players)
        cfg = LensCapture(games=2, roots=2, streams=2, pilot=2, half=1)
        tiny = Seating(
            name=seating.name,
            players=(
                warm,
                search_exit.LensEndpoints(checkpoints=candidates.checkpoints[:1]),
            ),
            config=cfg,
            games=1,
        )
        tournament = lens.tournament.model_copy(update={"seatings": (tiny,)})
        store = tmp_path / "scores"
        with evaluating(
            tournament, experiment=state.experiment, directory=store, run="lens-fixture"
        ) as run:
            (match,) = run.matches
            result = lens.play(match)
            (body,) = result.blobs
            run.store(match, result)
        pack = RootPack.model_validate_json(body)
        assert pack.parent_sha256 == ref.artifact.sha256
        assert len(pack.roots) == 2
        assert all(row.root.match.decklists == "closed" for row in pack.roots)
        digest = sha256(body).hexdigest()
        rows = [row for row in result.tables["value_lens"] if row["slice"] == "overall"]
        assert {(row["arm"], row["continuations"]) for row in rows} == {
            (arm, mode) for arm in ("warm", "pure-rl") for mode in ("parent", "self")
        }
        assert {row["pack_sha256"] for row in rows} == {digest}
        assert {row["n"] for row in rows} == {2}
        # Both loaded policies have the same bytes and therefore use the same
        # halves and pilot slices, including through the self-rollout path.
        assert len({row["gap_mse"] for row in rows}) == 1
        with statsdb("search_exit", store) as db:
            assert list(read_blobs(db, store, [digest])) == [(digest, body)]
        (manifest,) = store.rglob("tournament.json")
        table = search_exit.held_readout(
            source=str(store), folders=[str(manifest.parent.relative_to(store))]
        )
        assert "| pure-rl | 79101 | 8910.0 | self |" in table
        assert f"RootPack SHA-256 `{digest}`" in table
    finally:
        torch.set_num_threads(previous)


def test_readout_counts_only_complete_crossed_deals_and_pools_by_deal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(search_exit, "RAW_DEALS", range(2))
    monkeypatch.setenv("ETUDE_TRACK_DIR", str(tmp_path / "track"))
    store = tmp_path / "scores"
    for job in search_exit.eval_jobs(full_state()):
        if job.name not in ("raw-9000s-s79101", "raw-9000s-s79102"):
            continue
        other_seed = job.name.endswith("79102")
        # Separate launches may reuse the same physical member name.
        with evaluating(
            job.tournament,
            experiment="search_exit",
            directory=store / job.name,
            run="raw",
        ) as run:
            for match in run.matches:
                if match.players[1].name != "pure-rl":
                    continue
                for_rejection = match.players[0].name == "exit-hybrid"
                second_deal = match.config["seed"] == 40901
                run.store(
                    match,
                    Result(
                        tables={
                            "plays": [
                                {
                                    "seat": 0,
                                    "game": leg,
                                    "score": float(second_deal != other_seed),
                                    "valid": not (
                                        for_rejection and second_deal and leg == 3
                                    ),
                                }
                                for leg in range(4)
                            ]
                        }
                    ),
                )
    folders = [
        str(path.parent.relative_to(store)) for path in store.rglob("tournament.json")
    ]
    table = search_exit.held_readout(source=str(store), folders=folders)
    assert (
        "| 9000s | exit-pure | pure-rl | 50.0% [0.0%, 100.0%] | 50.0% [0.0%, 100.0%] | 50.0% [50.0%, 50.0%] |"
        in table
    )
    assert (
        "| 9000s | exit-hybrid | pure-rl | Pending (1/2) | Pending (1/2) | Pending (1/2) |"
        in table
    )


def test_selected_raw_and_search_seats_replay_four_cpu_legs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cpu")
    monkeypatch.setenv("ETUDE_OUTPUT_DIR", str(tmp_path))
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        ref = search_ladder.smoke_checkpoint(tmp_path / "fixture.safetensors")
        jobs = search_exit.eval_jobs(full_state(ref.artifact))
        raw = next(job for job in jobs if job.play_batch is not None)
        screen = next(job for job in jobs if job.name.endswith("-vs-raw"))
        raw_match = scheduled(raw)[0].match
        raw_match = raw_match.model_copy(
            update={"config": {**raw_match.config, "precision": "float32"}}
        )

        lands = (managym.Deck({"Mountain": 9}), managym.Deck({"Forest": 9}))

        def tiny_pairing(deal: SearchDeal) -> PairingSpec:
            pairing = search_ladder.smoke_pairing(deal)
            return replace(
                pairing,
                matchup=pairing.matchup.model_copy(update={"lists": lands}),
                game_seconds=15,
            )

        def closed_pairing(match: Match[tla_trophy_deals.Deal]) -> PairingSpec:
            pairing = tiny_pairing(
                SearchDeal.model_validate({**match.config, "pass_id": "fixture"})
            )
            return replace(
                pairing,
                matchup=pairing.matchup.model_copy(update={"decklists": "closed"}),
            )

        monkeypatch.setattr(tla_trophy_deals, "trophy_pairings", lambda: closed_pairing)
        monkeypatch.setattr(
            tla_trophy_deals,
            "play_deals",
            partial(play_deals, slots=4, replay_workers=1),
        )
        emitted = []
        raw.play_batch([raw_match], lambda match, result: emitted.append(result))
        (raw_result,) = emitted

        search_match = scheduled(screen)[0].match
        player, opponent = search_match.players
        assert isinstance(player, CheckpointPlayer)
        search_match = search_match.model_copy(
            update={
                "config": {**search_match.config, "precision": "float32"},
                "players": (
                    player.model_copy(
                        update={
                            "config": {
                                **player.config,
                                "budget": 2,
                                "params": {"depth": 1},
                            }
                        }
                    ),
                    opponent,
                ),
            }
        )
        search_result = screen.play(search_match, pairing=tiny_pairing)

        for result in (raw_result, search_result):
            if isinstance(result, Exception):
                raise result
            assert isinstance(result, Result)
            assert len(result.blobs) == 4
            assert len(result.tables["plays"]) == 8
            assert all(row["valid"] for row in result.tables["plays"])
    finally:
        torch.set_num_threads(previous)
