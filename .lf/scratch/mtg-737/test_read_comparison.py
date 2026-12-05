from pathlib import Path
from runpy import run_path
from dataclasses import replace

from etude.errors import EtudeError
from etude.eval.records import Benchmark, Code, Environment, Seating
from etude.eval.tournament import evaluating
from etude.jobs import EvalJob, ExperimentState
import pytest
from score_endpoint import amended_environment, amended_pairing

from experiments import tla_scene_encoder_2x2 as study
from manabot.eval.tla_trophy_deals import trophy_pairings
from tests.eval.test_tla_scene_throughput import deal_result

readout = run_path(str(Path(__file__).with_name("read_comparison.py")))


def test_replayed_deals_and_missing_legs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ETUDE_HOME", str(tmp_path / "home"))
    track = tmp_path / "track"
    stage, first, second = "equal-time", "tf-base", "gru-base"
    seed1, seed2 = study.SEEDS
    complete, invalid, missing, failed = study.TLA_DEALS[:4]
    tags = {
        deal.seed: study.comparison_tag(
            stage, first, second, seed1 if deal == complete else seed2
        )
        for deal in (complete, invalid, missing, failed)
    }
    benchmark = Benchmark(
        name=f"{study.STUDY}-{stage}",
        environment=Environment(name="fixture", files="a" * 64),
        seatings=tuple(
            Seating(
                name=study.seating_name(tags[deal.seed], deal),
                tags=(tags[deal.seed],),
                players=(Code(name=first), Code(name=second)),
                config=deal,
                games=1,
            )
            for deal in (complete, invalid, missing, failed)
        ),
    )
    matches = {
        study.Deal.model_validate(match.config).seed: match
        for seating in benchmark.seatings
        for match in seating.matches()
    }
    with evaluating(
        benchmark,
        experiment=readout["EXPERIMENT"],
        directory=track,
        matches=[matches[deal.seed] for deal in (complete, invalid, failed)],
    ) as active:
        match = matches[complete.seed]
        active.store(match, deal_result(match, (1, 0.5, 0, 1), tmp_path / "blobs"))
        match = matches[invalid.seed]
        result = deal_result(
            match, (1, 0, None, 1), tmp_path / "blobs", missing_replay=2
        )
        result.tables["plays"][2]["failure"] = "game wall-clock budget exhausted"
        active.store(match, result)
        with pytest.raises(EtudeError, match="match_failed"):
            active.fail(matches[failed.seed], ValueError("fixture error"))

    job = EvalJob(tournament=benchmark, play_batch=study.play_tla)
    monkeypatch.setattr(study, "eval_jobs", lambda _: [job])
    scores, issues, provenance = readout["evidence_scores"](
        ExperimentState(readout["EXPERIMENT"]), track
    )
    assert scores == {(stage, first, second, seed1): {complete.seed: 0.625}}
    assert (
        provenance[study.seating_name(tags[complete.seed], complete)]["environment"]
        == benchmark.environment.identity
    )

    def issue(deal: study.Deal) -> dict[str, object]:
        return issues[study.seating_name(tags[deal.seed], deal)]

    assert issue(invalid)["invalid_legs"] == [2]
    assert issue(invalid)["leg_failures"] == {2: "game wall-clock budget exhausted"}
    assert issue(invalid)["missing_replay_legs"] == [2]
    assert issue(missing)["missing_legs"] == [0, 1, 2, 3]
    assert issue(failed)["status"] == "failed"

    files = "b" * 64
    environment = amended_environment(benchmark.environment, files)
    match = matches[invalid.seed]
    with evaluating(
        environment, experiment=readout["EXPERIMENT"], directory=track, matches=[match]
    ) as active:
        active.store(match, deal_result(match, (1, 0, 0, 1), tmp_path / "blobs"))
    _, issues, provenance = readout["evidence_scores"](
        ExperimentState(readout["EXPERIMENT"]), track, files=files
    )
    assert study.seating_name(tags[invalid.seed], invalid) not in issues
    assert (
        provenance[study.seating_name(tags[invalid.seed], invalid)]["environment"]
        == environment.identity
    )


def test_300_seconds_only_changes_the_endpoint_leg_limit_and_retains_probe() -> None:
    deal = next(deal for deal in study.TLA_DEALS if deal.seed == 40939)
    (match,) = Seating(
        name="endpoint-probe",
        players=(Code(name="candidate"), Code(name="native")),
        config=deal,
        games=1,
    ).matches()
    original = trophy_pairings()
    assert original(match).game_seconds == 120
    assert amended_pairing(original)(match) == replace(
        original(match), game_seconds=300, keep_game_logs=True
    )


def test_identical_match_key_uses_its_own_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ETUDE_HOME", str(tmp_path / "home"))
    track = tmp_path / "track"
    first, second, seed, deal = (
        "tf-base",
        "gru-base",
        study.SEEDS[0],
        study.TLA_DEALS[0],
    )
    stages = ("equal-update", "fdn")
    jobs = []
    for stage in stages:
        tag = study.comparison_tag(stage, first, second, seed)
        seating = Seating(
            name=study.seating_name(tag, deal),
            tags=(tag,),
            players=(Code(name=first), Code(name=second)),
            config=deal,
            games=1,
        )
        benchmark = Benchmark(
            name=f"{study.STUDY}-{stage}",
            environment=Environment(name=stage, files="a" * 64),
            seatings=(seating,),
        )
        jobs.append(EvalJob(tournament=benchmark, play_batch=study.play_tla))

    tla, fdn = (job.tournament for job in jobs)
    assert isinstance(tla, Benchmark) and isinstance(fdn, Benchmark)
    (match,) = tla.seatings[0].matches()
    (fdn_match,) = fdn.seatings[0].matches()
    assert match.key == fdn_match.key
    with evaluating(
        tla, experiment=readout["EXPERIMENT"], directory=track, matches=[match]
    ) as active:
        active.store(match, deal_result(match, (1, 1, 1, 1), tmp_path / "blobs"))

    monkeypatch.setattr(study, "eval_jobs", lambda _: jobs)
    state = ExperimentState(readout["EXPERIMENT"])
    files = "b" * 64
    tla_amended = amended_environment(tla.environment, files)
    fdn_amended = amended_environment(fdn.environment, files)
    score = readout["evidence_scores"]
    scores, issues, provenance = score(state, track, files=files)
    assert scores == {("equal-update", first, second, seed): {deal.seed: 1.0}}
    assert issues[fdn.seatings[0].name]["status"] == "missing"
    assert provenance[tla.seatings[0].name]["environment"] == tla.environment.identity

    for environment in (tla_amended, fdn_amended):
        with evaluating(
            environment,
            experiment=readout["EXPERIMENT"],
            directory=track,
            matches=[fdn_match],
        ) as active:
            active.store(
                fdn_match, deal_result(fdn_match, (0, 0, 0, 0), tmp_path / "blobs")
            )
    scores, issues, provenance = score(state, track, files=files)
    assert not issues
    assert scores == {
        ("equal-update", first, second, seed): {deal.seed: 1.0},
        ("fdn", first, second, seed): {deal.seed: 0.0},
    }
    assert provenance[tla.seatings[0].name]["environment"] == tla.environment.identity
    assert provenance[fdn.seatings[0].name]["environment"] == fdn_amended.identity


def test_paired_promotion_requires_both_seeds_and_fdn() -> None:
    incumbent, *challengers = study.ARM_NAMES
    scores = {
        ("fdn", arm, study.NATIVE, seed): dict.fromkeys(range(64), 0.5)
        for arm in study.ARM_NAMES
        for seed in study.SEEDS
    }
    scores.update(
        {
            ("equal-time", arm, incumbent, seed): dict.fromkeys(range(64), 0.75)
            for arm in challengers
            for seed in study.SEEDS
        }
    )
    health = {
        (arm, seed): {"passed": True, "warm_ms_per_row": float(index + 1)}
        for index, arm in enumerate(study.ARM_NAMES)
        for seed in study.SEEDS
    }
    promotion = readout["promotion"]
    assert promotion(scores, health)["chosen"] == "gru-frames"
    scores["equal-time", "gru-frames", incumbent, study.SEEDS[0]] = dict.fromkeys(
        range(64), 0.5
    )
    assert promotion(scores, health)["chosen"] == "tf-base"
    scores["fdn", "tf-base", study.NATIVE, study.SEEDS[0]] = dict.fromkeys(
        range(64), 0.25
    )
    assert promotion(scores, health)["chosen"] == "tf-frames"
    del scores["fdn", "tf-base", study.NATIVE, study.SEEDS[0]]
    assert promotion(scores, health) is None


def test_paired_contrast_matches_deals_by_seed() -> None:
    base, frames, _, _ = study.ARM_NAMES
    scores = {
        ("early", arm, study.NATIVE, seed): games
        for seed in study.SEEDS
        for arm, games in ((base, {31: 0.0, 75: 0.5}), (frames, {75: 0.75, 31: 0.25}))
    }
    summarize = readout["summaries"]
    delta = f"early-{frames}-delta"
    assert summarize(scores)[delta]["pooled"] == {
        "mean": 0.25,
        "lower": 0.25,
        "upper": 0.25,
    }
    interval = readout["pooled"]([{31: 0.0, 75: 1.0}, {75: 0.0, 31: 1.0}])
    assert (interval.mean, interval.lower, interval.upper) == (0.5, 0.5, 0.5)
    scores["early", frames, study.NATIVE, study.SEEDS[0]] = {31: 0.25, 76: 0.75}
    with pytest.raises(ValueError, match="same deal seeds"):
        summarize(scores)
