"""Seat hourly ExIt comparisons from Etude records and replay a fixture deal."""

from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from functools import partial
from pathlib import Path

from etude.checkpoints import CheckpointRecord, PolicyKey
from etude.eval.records import CheckpointPlayer, Code, Match, Scheduled, assemble
from etude.eval.result import Result
from etude.eval.tournament import evaluating
from etude.jobs import Checkpoints, EvalJob, ExperimentState, TrainingRunSummary
from etude.launch.records import GPU, Capacity, MachineTemplate, Offer, OnDemand
from etude.launch.scheduler.placement import quote_new_rental
from etude.launch.scheduler.resources import effective_capacity
from etude.reconciler.declarations import asked, read_experiment
from etude.records import ArtifactRef
from etude.spec import RunRequest
from etude.train.read import read
import numpy as np
import pytest
import torch

from experiments import search_exit, search_ladder
from manabot.eval import tla_trophy_deals
from manabot.eval.batch_play import play_deals
from manabot.eval.pairing import PairingSpec
from manabot.eval.search_benchmark import SearchDeal
import managym


def saved_line(
    job: str,
    times: tuple[int, ...],
    *,
    artifact: ArtifactRef | None = None,
) -> TrainingRunSummary:
    arm = job.split("-", 1)[1]
    seed = search_exit.arm_seed(arm)
    name = f"{job}@{seed}"
    return TrainingRunSummary(
        name=name,
        line=name,
        experiment="search_exit",
        launch=job,
        job=job,
        seed=seed,
        state="finished",
        checkpoints=Checkpoints(
            CheckpointRecord(
                run=name,
                line=name,
                experiment="search_exit",
                policy=PolicyKey(job=job, seed=seed),
                ordinal=update + 1,
                file=f"out/policies/{update:08d}-raw.safetensors",
                artifact=artifact
                or ArtifactRef(
                    uri=f"r2://manabot/jobs/search_exit/{name}/{update}.safetensors",
                    sha256=f"{update + 1000:064x}",
                    size_bytes=123,
                ),
                at={"updates": update, "training_seconds": seconds},
            )
            for update, seconds in enumerate(times)
        ),
    )


def full_state(artifact: ArtifactRef | None = None) -> ExperimentState:
    return ExperimentState(
        experiment="search_exit",
        runs=tuple(
            saved_line(
                f"{cohort}-{arm}",
                (0, *(hour * 3600 + delay for hour in range(1, 7))),
                artifact=artifact,
            )
            for cohort in search_exit.COHORTS
            for arm, delay in zip(search_exit.ARMS, (2, 80, 140), strict=True)
        ),
    )


def test_active_hour_uses_first_crossing_on_the_continued_line() -> None:
    run = saved_line("u400-exit-pure", (0, 3590, 3610, 4000, 10850))
    continuation = replace(
        run,
        name="exit-retry",
        checkpoints=Checkpoints(
            (
                run.checkpoints[-1].model_copy(
                    update={
                        "run": "exit-retry",
                        "file": "out/policies/00000008-raw.safetensors",
                        "at": {"updates": 8, "training_seconds": 14405},
                    }
                ),
            )
        ),
    )
    state = ExperimentState(
        experiment="search_exit", runs=(run, replace(continuation, state="running"))
    )
    (running,) = state.lines
    assert search_exit.checkpoint_at(running, 1) is None

    (finished,) = replace(state, runs=(run, continuation)).lines
    first = search_exit.checkpoint_at(finished, 1)
    assert first is not None and first.at["training_seconds"] == 3610
    assert search_exit.checkpoint_at(finished, 2) is None
    fourth = search_exit.checkpoint_at(finished, 4)
    assert fourth is not None and fourth.at["training_seconds"] == 14405
    assert search_exit.checkpoint_at(finished, 5) is None


def scheduled(job: EvalJob) -> list[Scheduled]:
    return assemble([job.recorded()]).schedule()


def test_training_cohorts_bind_distinct_anchors_and_fit_one_blackwell() -> None:
    jobs = search_exit.training_jobs(cohort="all")
    assert {job.name for job in jobs} == {
        f"{cohort}-{arm}" for cohort in ("u400", "u1600") for arm in search_exit.ARMS
    }
    assert search_exit.ANCHORS["u400"].artifact.sha256 != (
        search_exit.ANCHORS["u1600"].artifact.sha256
    )
    for job in jobs:
        config = job.config
        anchor = search_exit.ANCHORS[config.cohort]
        pinned = next(item for item in job.inputs if item.uri == anchor.artifact.uri)
        assert pinned.sha256 == anchor.artifact.sha256
        assert pinned.size_bytes == anchor.artifact.size_bytes
        assert (config.checkpoint_every, config.checkpoint_every_seconds) == (
            None,
            3600,
        )
        assert config.max_training_seconds == 21_600
        assert config.device == "cuda"
        assert (config.workers, config.threads) == (2, 2)
        assert config.teacher.worlds == 16 and config.teacher.turn_horizon == 1
        assert config.teacher.depth == 48 and config.teacher.beta == 0.05
        assert config.teacher.gate == "no_mana_payment"
        assert config.teacher.rollout_mana_payment == "manual"
        assert config.search_probability == 0.50
        assert job.seeds == (search_exit.arm_seed(config.arm),)
        assert job.resources is not None
        assert job.resources.vcpus == config.workers
        assert job.max_hours is None and job.max_usd == search_exit.TRAINING_MAX_USD
    exit_jobs = search_exit.training_jobs(cohort="all", arms="exit")
    assert {job.name for job in exit_jobs} == {
        f"{cohort}-{arm}"
        for cohort in ("u400", "u1600")
        for arm in ("exit-pure", "exit-hybrid")
    }
    l40s = GPU(
        id="NVIDIA L40S",
        vram_gb=48,
        min_vcpus=12,
        min_memory_gb=48,
    )
    usable = effective_capacity(None, offer=l40s)
    resources = [job.resources for job in exit_jobs if job.resources]
    assert sum(r.vram_gb for r in resources) <= usable.vram_gb
    assert sum(r.ram_gb for r in resources) <= usable.ram_gb
    assert sum(r.vcpus for r in resources) <= usable.vcpus
    assert sum(job.max_usd for job in exit_jobs) + Decimal("20.10") <= Decimal("25")
    ondemand = OnDemand(
        name="rp-l40s-s6",
        provider="runpod",
        max_machines=1,
        capacity=Capacity(),
        template=MachineTemplate(provider="runpod", hardware=l40s),
    )
    quote = quote_new_rental(
        [
            RunRequest(
                id=f"search_exit/{job.name}@{search_exit.SEED}",
                job=job,
                seed=search_exit.SEED,
            )
            for job in exit_jobs
        ],
        ondemand,
        Offer(available=True, usd_per_hour=Decimal("1.09"), hardware=l40s),
        datetime.now(UTC),
        longest=12 * 3600,
        startup_reserve=900,
        reservation_hours=0,
    )
    assert len(quote.machines) == len(exit_jobs)
    assert all(len(machine.alongside) == len(exit_jobs) - 1 for machine in quote.machines)
    assert all(
        machine.funded_seconds is not None and machine.funded_seconds >= 14_400
        for machine in quote.machines
    )


def test_probe_warms_then_times_matched_updates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (hosted,) = search_exit.training_jobs(probe=True, cohort="u400")
    assert hosted.name == "throughput-opt"
    assert hosted.config.cohort == "u1600"
    assert hosted.max_hours == 2 and hosted.max_usd == Decimal("6.10")
    assert hosted.resources is None
    assert (hosted.config.workers, hosted.config.threads) == (2, 2)
    assert len(hosted.inputs) == 2  # corpus and warm weights, no quality shortlist
    assert search_exit.PROBE_CELLS == (
        search_exit.ProbeCell(64, 512, "manual"),
        search_exit.ProbeCell(64, 512, "auto"),
        search_exit.ProbeCell(64, 1024, "auto"),
        search_exit.ProbeCell(128, 1024, "auto"),
        search_exit.ProbeCell(256, 2048, "auto"),
    )

    (job,) = search_exit.training_jobs(fixture=True, probe=True)
    name = "throughput-opt@79101"
    directory = tmp_path / "track"
    monkeypatch.setenv("ETUDE_EXPERIMENT", "search_exit")
    monkeypatch.setenv("ETUDE_RUN", name)
    monkeypatch.setenv("ETUDE_SEED", "79101")
    monkeypatch.setenv("ETUDE_OUT", str(tmp_path / "out"))
    monkeypatch.setenv("ETUDE_TRACK_DIR", str(directory))
    job.train(job.config)

    run = read(directory, "search_exit", name)
    assert run.points("probe/games_started", "updates").y.tolist() == [2, 2, 2]
    assert run.points("probe/forward_rows", "updates").y.tolist() == [16, 16, 16]
    assert run.points("probe/warmup", "updates").y.tolist() == [1, 0, 0]
    assert run.points("probe/dynamo_frames", "updates").y.tolist() == [0, 0, 0]
    assert run.points("probe/dynamo_recompiles", "updates").y.tolist() == [0, 0, 0]
    assert run.points("probe/nonfinite_steps", "updates").y.tolist() == [0, 0, 0]
    assert all(run.points("probe/peak_process_tree_rss_bytes", "updates").y > 0)
    labels = run.points("probe/labels_per_update", "updates").y
    assert (
        labels[0] == labels[1] > 0
    )  # the repeated manual cell restarts the same games
    wall = run.points("probe/cell_wall_seconds", "updates").y
    np.testing.assert_allclose(
        run.points("probe/retained_labels_per_wall_second", "updates").y,
        labels / wall,
    )
    np.testing.assert_allclose(
        run.points("probe/updates_per_hour", "updates").y, 3600 / wall
    )
    breakdown = [
        run.points(f"probe/phase_seconds/{phase}", "updates").y
        for phase in ("prepare", "model_and_check", "readback")
    ]
    assert all(len(seconds) == 3 and np.all(seconds > 0) for seconds in breakdown)
    assert np.all(
        sum(breakdown) <= run.points("probe/phase_seconds/forward", "updates").y
    )


def test_etude_seats_hourly_checkpoints_for_each_finished_cohort() -> None:
    state = full_state()
    discover = read_experiment(Path(search_exit.__file__)).eval
    assert discover is not None
    jobs = asked(discover, state)
    assert {job.name for job in jobs} == {
        f"raw-{cohort}-{hour}h-s{search_exit.SEED}"
        for cohort in search_exit.COHORTS
        for hour in range(7)
    }
    assert len(asked(discover, replace(state, runs=state.runs[:-1]))) == 7
    assert all(job.max_attempts == job.workers == 1 for job in jobs)
    assert sum(job.max_usd for job in jobs) == 14 * search_exit.RAW_SHARD_USD

    keys = []
    for job in jobs:
        _, cohort, time, _ = job.name.split("-")
        hour = int(time.removesuffix("h"))
        pairs = Counter()
        for call in scheduled(job):
            keys.append(call.match.key)
            first, second = call.match.players
            pairs[first.name, second.name] += 1
            assert call.match.config["precision"] == "bf16"
            for player in (first, second):
                if isinstance(player, Code):
                    assert player.config["version"] == "native-v4"
                elif player.name == "warm":
                    assert player.checkpoint == search_exit.ANCHORS[cohort]
                else:
                    ref = player.checkpoint
                    assert ref.policy.job == f"{cohort}-{player.name}"
                    assert ref.policy.seed == search_exit.arm_seed(player.name)
                    assert ref.at["updates"] == hour
                    assert hour * 3600 <= ref.at["training_seconds"] < (hour + 1) * 3600
        assert {call.match.config["seed"] for call in scheduled(job)} == set(
            range(40900, 40964)
        )
        if hour == 0:
            assert pairs == {("warm", "heuristic"): 64}
        else:
            expected = {
                ("exit-pure", "pure-rl"): 64,
                ("exit-hybrid", "pure-rl"): 64,
                ("exit-hybrid", "exit-pure"): 64,
                **{(arm, "heuristic"): 64 for arm in search_exit.ARMS},
            }
            if hour == 6:
                expected.update({(arm, "warm"): 64 for arm in search_exit.ARMS})
            assert pairs == expected
    assert len(keys) == len(set(keys)) == 80 * 64
    lowered = jobs[0].lower(state)
    assert {item.sha256 for item in lowered.inputs} == {
        search_exit.ANCHORS["u400"].artifact.sha256,
        search_exit.tla_trophy.corpus_input().sha256,
    }


def test_readout_separates_cohorts_and_requires_all_four_legs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(search_exit, "RAW_DEALS", range(2))
    monkeypatch.setenv("ETUDE_TRACK_DIR", str(tmp_path / "track"))
    store = tmp_path / "scores"
    for job in search_exit.eval_jobs(full_state()):
        if "-6h-" not in job.name:
            continue
        u400 = "-u400-" in job.name
        # Separate launches can reuse a physical member name.
        with evaluating(
            job.tournament,
            experiment="search_exit",
            directory=store / job.name,
            run="raw",
        ) as run:
            for match in run.matches:
                if match.players[1].name != "pure-rl":
                    continue
                second_deal = match.config["seed"] == 40901
                incomplete = match.players[0].name == "exit-hybrid" and second_deal
                run.store(
                    match,
                    Result(
                        tables={
                            "plays": [
                                {
                                    "seat": 0,
                                    "game": leg,
                                    "score": float(u400),
                                    "valid": not (incomplete and leg == 3),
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
    first, second = table.split("## u1600 closed-deck raw strength")
    assert "| 6h | exit-pure | pure-rl | 100.0% [100.0%, 100.0%] |" in first
    assert "| 6h | exit-pure | pure-rl | 0.0% [0.0%, 0.0%] |" in second
    assert table.count("| 6h | exit-hybrid | pure-rl | Pending (1/2) |") == 2
    assert "No selected delivery for 0h, 1h, 2h, 3h, 4h, 5h." in first
    assert search_exit.ANCHORS["u400"].artifact.sha256 in table


def test_selected_raw_seat_replays_four_closed_deck_cpu_legs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cpu")
    monkeypatch.setenv("ETUDE_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(search_exit, "RAW_DEALS", range(1))
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        ref = search_ladder.smoke_checkpoint(tmp_path / "fixture.safetensors")
        raw = next(
            job
            for job in search_exit.eval_jobs(full_state(ref.artifact))
            if job.name == f"raw-u400-1h-s{search_exit.SEED}"
        )
        (call, *_) = scheduled(raw)
        assert isinstance(call.match.players[0], CheckpointPlayer)
        match = call.match.model_copy(
            update={"config": {**call.match.config, "precision": "float32"}}
        )
        lands = (managym.Deck({"Mountain": 9}), managym.Deck({"Forest": 9}))

        def closed_pairing(match: Match[tla_trophy_deals.Deal]) -> PairingSpec:
            pairing = search_ladder.smoke_pairing(
                SearchDeal.model_validate({**match.config, "pass_id": "fixture"})
            )
            return replace(
                pairing,
                matchup=pairing.matchup.model_copy(
                    update={"lists": lands, "decklists": "closed"}
                ),
                game_seconds=15,
            )

        monkeypatch.setattr(tla_trophy_deals, "trophy_pairings", lambda: closed_pairing)
        monkeypatch.setattr(
            tla_trophy_deals,
            "play_deals",
            partial(play_deals, slots=4, replay_workers=1),
        )
        emitted = []
        assert raw.play_batch is not None
        raw.play_batch([match], lambda match, result: emitted.append(result))
        (result,) = emitted
        if isinstance(result, Exception):
            raise result
        assert isinstance(result, Result)
        assert len(result.blobs) == 4
        assert len(result.tables["plays"]) == 8
        assert all(row["valid"] for row in result.tables["plays"])
    finally:
        torch.set_num_threads(previous)
