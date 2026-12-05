from pathlib import Path
from runpy import run_path

from etude.errors import EtudeError
from etude.eval.records import Benchmark, Code, Environment, Seating
from etude.eval.tournament import evaluating
from etude.jobs import EvalJob, ExperimentState
import pytest

from experiments import tla_scene_encoder_2x2 as study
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
        active.store(
            match,
            deal_result(match, (1, 0, None, 1), tmp_path / "blobs", missing_replay=2),
        )
        with pytest.raises(EtudeError, match="match_failed"):
            active.fail(matches[failed.seed], ValueError("fixture error"))

    job = EvalJob(tournament=benchmark, play_batch=study.play_tla)
    monkeypatch.setattr(study, "eval_jobs", lambda _: [job])
    scores, issues = readout["evidence_scores"](
        ExperimentState(readout["EXPERIMENT"]), track
    )
    assert scores == {(stage, first, second, seed1): [0.625]}

    def issue(deal: study.Deal) -> dict[str, object]:
        return issues[study.seating_name(tags[deal.seed], deal)]

    assert issue(invalid)["invalid_legs"] == [2]
    assert issue(invalid)["missing_replay_legs"] == [2]
    assert issue(missing)["missing_legs"] == [0, 1, 2, 3]
    assert issue(failed)["status"] == "failed"


def test_paired_promotion_requires_both_seeds_and_fdn() -> None:
    incumbent, *challengers = study.ARM_NAMES
    scores = {
        ("fdn", arm, study.NATIVE, seed): [0.5] * 64
        for arm in study.ARM_NAMES
        for seed in study.SEEDS
    }
    scores.update(
        {
            ("equal-time", arm, incumbent, seed): [0.75] * 64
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
    scores["equal-time", "gru-frames", incumbent, study.SEEDS[0]] = [0.5] * 64
    assert promotion(scores, health)["chosen"] == "tf-base"
    scores["fdn", "tf-base", study.NATIVE, study.SEEDS[0]] = [0.25] * 64
    assert promotion(scores, health)["chosen"] == "tf-frames"
    del scores["fdn", "tf-base", study.NATIVE, study.SEEDS[0]]
    assert promotion(scores, health) is None
    interval = readout["pooled"]([[0] * 32 + [1] * 32, [1] * 32 + [0] * 32])
    assert (interval.mean, interval.lower, interval.upper) == (0.5, 0.5, 0.5)
