"""Curriculum readouts pair replayed deals and keep launch provenance."""

from pathlib import Path

from etude.checkpoints import CheckpointRef
from etude.eval.records import Benchmark, CheckpointSlot, Code, Environment, Seating
from etude.eval.result import Result
from etude.eval.tournament import evaluating
from etude.records import RunRecord
import pytest

from experiments import curriculum_2x2 as e3, four_set_curriculum as e1
from experiments.deck_schedule_eval import DEAL_SEEDS, Deal
from manabot.eval.deal_scores import done_deal_scores, stratified_mean_interval
from manabot.eval.study_scores import (
    Comparison,
    DealScore,
    Policy,
    Study,
    StudyScores,
    read_scores,
    render_readout,
)


def test_only_done_deliveries_with_four_distinct_valid_candidate_legs_score() -> None:
    duckdb = pytest.importorskip("duckdb")
    keys = ("complete", "invalid", "duplicate", "missing", "extra", "failed")
    with duckdb.connect() as db:
        db.execute("create table matches(run varchar, match varchar, state varchar)")
        db.executemany(
            "insert into matches values ('held', ?, ?)",
            [(key, "failed" if key == "failed" else "done") for key in keys],
        )
        assert done_deal_scores(db) == {
            ("held", key): None for key in keys if key != "failed"
        }
        db.execute("""
            create table plays(
                run varchar, match varchar, seat int, game int, valid boolean, score double
            )
        """)
        rows = []
        for key in keys:
            legs = {
                "duplicate": (0, 1, 2, 2),
                "extra": (0, 1, 2, 3, 4),
                "missing": (0, 1, 2),
            }.get(key, (0, 1, 2, 3))
            for leg in legs:
                score = (1, 0, 0, 0.5, 1)[leg]
                rows += [
                    ("held", key, 0, leg, key != "invalid" or leg != 3, score),
                    ("held", key, 1, leg, True, 1 - score),
                ]
        rows.append(("another-run", "missing", 0, 3, True, 1))
        db.executemany("insert into plays values (?, ?, ?, ?, ?, ?)", rows)
        assert done_deal_scores(db) == {
            ("held", "complete"): 0.375,
            **{
                ("held", key): None
                for key in ("invalid", "duplicate", "missing", "extra")
            },
        }


@pytest.mark.parametrize(
    ("study", "precision"),
    [(e3.STUDY, "bf16"), (e1.STUDY, "float32")],
    ids=["e3", "e1"],
)
def test_readout_scopes_identical_members_to_the_selected_launch(
    tmp_path: Path, study: Study, precision: str
) -> None:
    pytest.importorskip("duckdb")
    experiment = study.experiment
    arm = study.arms[0]
    seed = study.seeds[0]
    checkpoint = CheckpointRef.model_validate(
        {
            "name": "out/policies/raw.safetensors",
            "experiment": experiment,
            "job": arm,
            "seed": seed,
            "role": "policy",
            "at": {"updates": 600},
            "artifact": {"uri": (tmp_path / "unused").as_uri(), "sha256": "a" * 64},
        }
    )
    opponent = Code(name="heuristic", config={"version": "native-v4"})
    benchmark = Benchmark(
        name="held-out",
        environment=Environment(name=f"{study.environment_prefix}fdn", files="b" * 64),
        seatings=tuple(
            Seating(
                name=f"deal {i}",
                players=(CheckpointSlot(), opponent),
                config=Deal(
                    population="FDN",
                    seed=DEAL_SEEDS["FDN"] + i,
                    first=2 * i,
                    second=2 * i + 1,
                    precision=precision,
                ),
                games=1,
            )
            for i in range(2)
        ),
    )
    member = f"{experiment}/same-member"
    original_path = f"{experiment}/evals-original"
    retry_path = f"{experiment}/evals-retry"
    for launch, wins in ((original_path, None), (retry_path, 3), ("conflict", 1)):
        root = tmp_path / launch
        with evaluating(
            benchmark,
            experiment=experiment,
            directory=root,
            run="same-member",
            checkpoints=(checkpoint,),
        ) as run:
            match = next(match for match in run.matches if match.config["first"] == 0)
            run.store(
                match,
                Result(
                    tables={
                        "plays": [
                            {
                                "game": i,
                                "seat": 0,
                                "valid": wins is not None or i < 3,
                                "score": float(i < (wins or 0)),
                            }
                            for i in range(4)
                        ]
                    }
                ),
            )
        (root / "run.json").write_text(
            RunRecord(
                id=f"{experiment}/{Path(launch).name}",
                experiment=experiment,
                kind="evaluation",
                members=(member,),
            ).model_dump_json()
        )

    comparison = Comparison("FDN", Policy(arm, seed, 600), None)
    original = read_scores(study, tmp_path, [original_path])
    assert original[comparison][0].delivered and original[comparison][0].score is None
    assert not original[comparison][1].delivered
    assert "| — | 0 / 1 / 2 / 160 |" in render_readout(study, original)

    retried = read_scores(
        study, tmp_path, [original_path, retry_path, f"{retry_path}/{member}"]
    )
    assert retried[comparison][0].score == 0.75
    assert "| 75.00% [75.00%, 75.00%] | 1 / 1 / 2 / 160 |" in render_readout(
        study, retried
    )
    assert read_scores(study, tmp_path) == retried
    with pytest.raises(ValueError, match="conflicting scored deliveries"):
        read_scores(study, tmp_path, [retry_path, "conflict"])

    missing_path = f"{experiment}/evals-missing"
    missing = tmp_path / missing_path
    missing.mkdir()
    (missing / "run.json").write_text(
        RunRecord(
            id=missing_path,
            experiment=experiment,
            kind="evaluation",
            members=(member,),
        ).model_dump_json()
    )
    assert read_scores(study, tmp_path) == retried
    with pytest.raises(FileNotFoundError, match="same-member/tournament.json"):
        read_scores(study, tmp_path, [missing_path])


def test_contrasts_pair_shared_deals_and_report_the_two_seed_controls() -> None:
    scores: StudyScores = {}
    for pop in e3.POPULATIONS:
        for arm, score in zip(e3.ARMS, (0.25, 0.5, 0.375, 0.5), strict=True):
            for index, seed in enumerate(e3.SEEDS):
                policy = Policy(arm, seed, 600)
                scores[Comparison(pop, policy, None)] = {
                    0: DealScore("shared", True, score + 0.125 * index),
                    1: DealScore("partial", True, None if arm == "flat-all" else 1.0),
                }
            scores[
                Comparison(
                    pop,
                    Policy(arm, e3.SEEDS[0], 600),
                    Policy(arm, e3.SEEDS[1], 600),
                )
            ] = {0: DealScore("seed-mirror", True, 0.625)}
    report = render_readout(e3.STUDY, scores)
    assert "| Set expansion | +18.75 pp [+18.75, +18.75] | 8 / 16 / 1280 |" in report
    assert "| Guild expansion | +6.25 pp [+6.25, +6.25] | 8 / 16 / 1280 |" in report
    assert "| Interaction | -12.50 pp [-12.50, -12.50] | 8 / 16 / 1280 |" in report
    assert (
        "| flat-all seed gap (40902 − 40901) | +12.50 pp [+12.50, +12.50] | 4 / 8 / 640 |"
        in report
    )
    assert (
        "| Four-set | flat-all @40901 | flat-all @40902 | 62.50% [62.50%, 62.50%] | 4 / 4 / 4 / 128 |"
        in report
    )

    del scores[Comparison("FRA", Policy("flat-all", e3.SEEDS[0], 600), None)]
    assert "| Set expansion | — | 7 / 14 / 1280 |" in render_readout(e3.STUDY, scores)


def test_stratified_bootstrap_weights_strata_not_deliveries() -> None:
    rate = stratified_mean_interval([[0.0], [1.0] * 100])
    assert rate is not None
    assert rate.mean == rate.lower == rate.upper == 0.5
    assert stratified_mean_interval([[1.0], []]) is None


def test_e1_consolidation_pairs_base_deals_and_contrasts_ignore_unrelated_arm() -> None:
    scores: StudyScores = {}
    for pop in e1.STUDY.populations:
        for seed in e1.SEEDS:
            for arm, start, end in (
                ("joint-4set", 0.5, 0.5),
                ("uniform-expanding", 0.25, 0.75),
            ):
                scores[Comparison(pop, Policy(arm, seed, 400), None)] = {
                    0: DealScore("base", True, start),
                }
                scores[Comparison(pop, Policy(arm, seed, 600), None)] = {
                    0: DealScore("base", True, end),
                    32: DealScore("extra", True, 0.5),
                }
    report = render_readout(e1.STUDY, scores)
    assert (
        "| u400 | FDN | uniform-expanding @40901 | native-v4 | 25.00% [25.00%, 25.00%] "
        "| 1 / 1 / 1 / 32 | [4.56%, 69.94%] |" in report
    )
    contrast = next(
        line
        for line in report.splitlines()
        if line.startswith("| u600 | uniform-expanding − joint-4set |")
    )
    assert " +12.50 pp [" in contrast and contrast.endswith("| 16 / 16 / 1280 |")
    assert (
        "| u600 | uniform-expanding u600 − u400 | +50.00 pp [+50.00, +50.00] | 8 / 8 / 256 |"
        in report
    )
    assert "| Four-set | uniform-expanding @40901 | native-v4 | 62.50% [" in report
    assert "| Four-set (base 32) | uniform-expanding | native-v4 | 75.00% [" in report
