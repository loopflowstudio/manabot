"""Seat the ExIt comparison from Etude records and play two fixture deals."""

from collections import Counter
from dataclasses import replace
from functools import partial
from pathlib import Path

from etude.checkpoints import CheckpointRecord, PolicyKey
from etude.controller.declarations import asked, read_experiment
from etude.eval.records import CheckpointPlayer, Code, Match, Scheduled, assemble
from etude.eval.result import Result
from etude.jobs import Checkpoints, EvalJob, ExperimentState, TrainingRunSummary
from etude.records import ArtifactRef
import pytest
import torch

from experiments import search_exit, search_ladder
from manabot.eval import tla_trophy_deals
from manabot.eval.batch_play import play_deals
from manabot.eval.pairing import PairingSpec
from manabot.eval.search_benchmark import SearchDeal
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


def test_etude_declares_paired_deals_on_the_matched_saves() -> None:
    state = full_state()
    discover = read_experiment(Path(search_exit.__file__)).eval
    assert discover is not None
    assert asked(discover, replace(state, runs=state.runs[:-1])) == []
    jobs = asked(discover, state)
    raw = [job for job in jobs if job.play_batch is not None]
    screen = [job for job in jobs if job.play is not None]

    assert len(raw) == 4 and len(screen) == 8
    assert sum(job.max_usd for job in jobs) == 5
    assert all(job.max_attempts == job.workers == 1 for job in jobs)
    assert len({job.name for job in jobs}) == len(jobs)
    all_matches = [call.match.key for job in jobs for call in scheduled(job)]
    assert len(all_matches) == len(set(all_matches)) == 37 * 64 + 8 * 16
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
            "budget": 32,
            "params": {"beta": 0.02, "depth": 12},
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
