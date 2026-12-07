"""The E3 readout pairs replayed deals and keeps launch provenance."""

from pathlib import Path

from etude.checkpoints import CheckpointRef
from etude.eval.records import Benchmark, CheckpointSlot, Code, Environment, Seating
from etude.eval.result import Result
from etude.eval.tournament import evaluating
from etude.records import RunRecord
import pytest

from experiments import curriculum_2x2 as e3
from manabot.eval.deal_scores import done_deal_scores, stratified_mean_interval


def test_only_done_deliveries_with_four_distinct_valid_candidate_legs_score() -> None:
    duckdb = pytest.importorskip("duckdb")
    keys = ("complete", "invalid", "duplicate", "missing", "extra", "failed")
    scheduled = [("held", key) for key in (*keys, "pending")]
    with duckdb.connect() as db:
        db.execute("create table matches(run varchar, match varchar, state varchar)")
        db.executemany(
            "insert into matches values ('held', ?, ?)",
            [(key, "failed" if key == "failed" else "done") for key in keys],
        )
        assert done_deal_scores(db, scheduled) == {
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
        assert done_deal_scores(db, scheduled) == {
            ("held", "complete"): 0.375,
            **{
                ("held", key): None
                for key in ("invalid", "duplicate", "missing", "extra")
            },
        }


def test_readout_scopes_identical_members_to_the_selected_launch(
    tmp_path: Path,
) -> None:
    pytest.importorskip("duckdb")
    experiment = e3.EXPERIMENT
    checkpoint = CheckpointRef.model_validate(
        {
            "name": "out/policies/raw.safetensors",
            "experiment": experiment,
            "job": "flat-all",
            "seed": e3.SEEDS[0],
            "role": "policy",
            "at": {"updates": 600},
            "artifact": {"uri": (tmp_path / "unused").as_uri(), "sha256": "a" * 64},
        }
    )
    opponent = Code(name="heuristic", config={"version": "native-v4"})
    benchmark = Benchmark(
        name="held-out",
        environment=Environment(name="curriculum-2x2-fdn", files="b" * 64),
        seatings=tuple(
            Seating(
                name=f"deal {i}",
                players=(CheckpointSlot(), opponent),
                config=e3.Deal(
                    population="FDN",
                    seed=e3.DEAL_SEEDS["FDN"] + i,
                    first=2 * i,
                    second=2 * i + 1,
                    precision="bf16",
                ),
                games=1,
            )
            for i in range(2)
        ),
    )
    member = f"{experiment}/same-member"
    for launch, wins in (("original", None), ("retry", 3), ("conflict", 1)):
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
                id=f"{experiment}/{launch}",
                experiment=experiment,
                kind="evaluation",
                members=(member,),
            ).model_dump_json()
        )

    comparison = e3.Comparison("FDN", e3.Policy("flat-all", e3.SEEDS[0], 600), None)
    original = e3.read_scores(tmp_path, ["original"])
    assert original[comparison][0].delivered and original[comparison][0].score is None
    assert not original[comparison][1].delivered
    assert "| — | 0 / 1 / 2 / 160 |" in e3.render_readout(original)

    retried = e3.read_scores(tmp_path, ["original", "retry", f"retry/{member}"])
    assert retried[comparison][0].score == 0.75
    assert "| 75.00% [75.00%, 75.00%] | 1 / 1 / 2 / 160 |" in e3.render_readout(retried)
    with pytest.raises(ValueError, match="conflicting scored deliveries"):
        e3.read_scores(tmp_path, ["retry", "conflict"])


def test_contrasts_pair_shared_deals_and_report_the_two_seed_controls() -> None:
    scores: e3.StudyScores = {}
    for pop in e3.POPULATIONS:
        for arm, score in zip(e3.ARMS, (0.25, 0.5, 0.375, 0.5), strict=True):
            for index, seed in enumerate(e3.SEEDS):
                policy = e3.Policy(arm, seed, 600)
                scores[e3.Comparison(pop, policy, None)] = {
                    0: e3.DealScore("shared", True, score + 0.125 * index),
                    1: e3.DealScore(
                        "partial", True, None if arm == "flat-all" else 1.0
                    ),
                }
            scores[
                e3.Comparison(
                    pop,
                    e3.Policy(arm, e3.SEEDS[0], 600),
                    e3.Policy(arm, e3.SEEDS[1], 600),
                )
            ] = {0: e3.DealScore("seed-mirror", True, 0.625)}
    report = e3.render_readout(scores)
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

    del scores[e3.Comparison("FRA", e3.Policy("flat-all", e3.SEEDS[0], 600), None)]
    assert "| Set expansion | — | 7 / 14 / 1280 |" in e3.render_readout(scores)


def test_stratified_bootstrap_weights_strata_not_deliveries() -> None:
    rate = stratified_mean_interval([[0.0], [1.0] * 100])
    assert rate is not None
    assert rate.mean == rate.lower == rate.upper == 0.5
    assert stratified_mean_interval([[1.0], []]) is None
