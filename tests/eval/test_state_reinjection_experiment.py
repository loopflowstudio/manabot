"""The state re-injection recipe gates forks on the learner and compares raw policies."""

from collections import Counter
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

from etude.checkpoints import CheckpointRecord
from etude.eval.records import CheckpointPlayer, Code, Tournament
from etude.jobs import Checkpoints, ExperimentState, OutMember, TrainingRunSummary
from etude.reconciler.declarations import asked, read_experiment, read_training_jobs
from etude.records import ArtifactRef
import pytest

from experiments import credit_assignment_forks, state_reinjection as study
from manabot.pools import Pool, PoolSplit
from manabot.training.learning import DampedPolicyLearning
from manabot.training.panels import MODULE_NORMS

PATH = Path(study.__file__)
EXPERIMENT = PATH.stem


def _run(arm: study.Arm, *checkpoints: CheckpointRecord) -> TrainingRunSummary:
    seed = study.SEEDS[arm]
    return replace(
        TrainingRunSummary.queued(f"{arm}@{seed}", EXPERIMENT, arm, seed),
        state="finished",
        checkpoints=Checkpoints(checkpoints),
    )


def test_forks_unlock_only_from_the_finished_parent_learner() -> None:
    definition = read_experiment(PATH)
    assert definition.training is not None
    state = ExperimentState(experiment=EXPERIMENT)
    parent = _run("parent-u400")
    learner = OutMember(
        run=parent.address,
        key="out/policies/00000400-learner.safetensors",
        sha256="a" * 64,
        size_bytes=1234,
        uri=f"r2://manabot/jobs/{parent.address}/out/policies/00000400-learner.safetensors",
    )

    def with_output(member: OutMember) -> TrainingRunSummary:
        return replace(parent, stored=SimpleNamespace(out=(member,)))  # type: ignore[arg-type]

    for runs in (
        (),
        (parent,),
        (with_output(replace(learner, key=learner.key.replace("learner", "raw"))),),
        (replace(with_output(learner), state="running"),),
    ):
        [request] = read_training_jobs(
            PATH, local=True, state=replace(state, runs=runs)
        )
        assert (request.job.name, request.seed) == ("parent-u400", 78801)

    ready = replace(state, runs=(with_output(learner),))
    requests = read_training_jobs(PATH, local=True, state=ready)
    assert {r.job.name: r.seed for r in requests} == {
        "parent-u400": 78801,
        "control-a": 78811,
        "control-b": 78812,
        "late-restarts": 78811,
        "midgame-restarts": 78811,
    }
    for request in requests:
        starts = tuple(item for item in request.job.inputs if item.name == "start")
        assert starts == (
            () if request.job.name == "parent-u400" else (learner.input("start"),)
        )
    assert sum(r.job.max_usd or Decimal() for r in requests) == Decimal("6.50")


def test_production_shapes_keep_fresh_learning_fixed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cards = {"Mountain": 8, "Gray Ogre": 8}

    def pools(path: Path, expected_sha256: str, split: PoolSplit) -> tuple[Pool, ...]:
        assert expected_sha256 and split == "train"
        size = 2 if "mtg540" in str(path) else 3
        return tuple(
            Pool(id=f"pool-{i}", cards=cards, human_build=cards, split=split)
            for i in range(size)
        )

    monkeypatch.setattr(credit_assignment_forks, "read_playable_pools", pools)
    parent = study.settings(study.Config(arm="parent-u400"))
    learning = parent.learning
    assert isinstance(learning, DampedPolicyLearning)
    assert learning.rates(400) != learning.rates(401)
    start = Path("parent-learner.safetensors")
    for arm in study.SEEDS:
        if arm == "parent-u400":
            continue
        config = study.Config(arm=arm)
        settings = study.settings(config, pretrained=start)
        rule = settings.learning
        assert isinstance(rule, DampedPolicyLearning)
        assert rule.rates(1) == rule.rates(200) == learning.rates(401)
        assert (rule.value_lambda, rule.filter_scope) == (0.8, "actor_critic")
        assert settings.pretrained == start
        assert settings.model == parent.model
        assert (settings.model.hidden_dim, settings.model.attention_layers) == (384, 8)
        assert settings.batch_closure == "complete-games"
        assert settings.checkpoint_learner and settings.checkpoint_weights == "raw"
        roster = settings.deck_source
        assert roster == parent.deck_source
        assert (
            roster is not None
            and roster.group_sizes == (2, 3)
            and roster.decklists == "closed"
        )
        if arm.startswith("control"):
            assert settings.snapshot is None
            assert (rule.snapshot_critic_scope, rule.snapshot_value_lambda) == (
                "filtered",
                None,
            )
        else:
            snapshot = settings.snapshot
            assert snapshot is not None
            assert (snapshot.replay_fraction, snapshot.fresh_floor) == (0.2, 0.8)
            assert (snapshot.capacity, snapshot.group_size, snapshot.horizon) == (
                512,
                1,
                None,
            )
            assert snapshot.signal == "uniform" and snapshot.shuffle_libraries
            capture = snapshot.capture
            assert (
                capture.probability,
                capture.min_legal_actions,
                capture.max_captures_per_batch,
            ) == (0.05, 3, 32)
            assert capture.board_filter is not None
            expected = (6, None, None) if arm == "late-restarts" else (2, 7, 6)
            board = capture.board_filter
            assert (
                board.min_full_turn,
                board.max_full_turn,
                board.min_lowest_life,
            ) == expected
            assert board.max_life_diff == 10
            assert (rule.snapshot_critic_scope, rule.snapshot_value_lambda) == (
                "all",
                1.0,
            )


def _policy(arm: study.Arm, update: int, *, weights: str = "raw") -> CheckpointRecord:
    run = f"{arm}@{study.SEEDS[arm]}"
    file = f"out/policies/{update:08d}-{weights}.safetensors"
    return CheckpointRecord(
        experiment=EXPERIMENT,
        run=run,
        line=run,
        ordinal=update + 1,
        file=file,
        at={"updates": update},
        artifact=ArtifactRef(
            uri=f"r2://manabot/jobs/{EXPERIMENT}/{run}/{file}",
            sha256="a" * 64,
            size_bytes=1234,
        ),
    )


def test_held_out_schedule_matches_raw_endpoints_and_balances_complete_deals() -> None:
    runs = tuple(
        _run(
            arm,
            *(_policy(arm, u) for u in (0, 50, 100, 150, 200)),
            _policy(arm, 150, weights="ema"),
        )
        for arm in study.SEEDS
        if arm != "parent-u400"
    )
    definition = read_experiment(PATH)
    assert definition.eval is not None and definition.report is not None
    state = ExperimentState(experiment=EXPERIMENT, runs=runs)
    jobs = asked(definition.eval, state)
    h2h = [
        job for job in jobs if not job.tournament.name.startswith(f"{study.HEURISTIC}-")
    ]
    heuristics = [
        job for job in jobs if job.tournament.name.startswith(f"{study.HEURISTIC}-")
    ]
    assert [job.tournament.name for job in h2h] == [
        f"{arm}-against-{control}-u{update}"
        for control in ("control-a", "control-b")
        for update in (100, 150, 200)
        for arm in (
            (*study.FILTERS, "control-b")
            if control == "control-a"
            else tuple(study.FILTERS)
        )
    ]
    assert len(heuristics) == 12
    for job in jobs:
        is_heuristic = job in heuristics
        benchmark, gaps = Tournament(
            definition=job.tournament, checkpoints=job.recorded().checkpoints
        ).resolve(state.lines)
        assert not gaps
        matches = list(benchmark.schedule())
        expected_deals = 32 if is_heuristic else 64
        assert len(job.checkpoints) == 1
        assert Counter(
            (m.checkpoint, m.match.config["population"]) for m in matches
        ) == {
            (c.key, pop): expected_deals
            for c in job.checkpoints
            for pop in ("fdn", "tla")
        }
        assert all(
            c.file and c.file.endswith("-raw.safetensors") for c in job.checkpoints
        )
        for scheduled in matches:
            match = scheduled.match
            first, second = match.players
            assert isinstance(first, CheckpointPlayer)
            assert first.checkpoint.key == scheduled.checkpoint
            assert first.checkpoint.at["updates"] in (100, 150, 200)
            assert match.index is not None and match.games == 1
            if is_heuristic:
                assert isinstance(second, Code)
                assert second.config["version"] == "native-v4"
            else:
                assert isinstance(second, CheckpointPlayer)
                assert first.checkpoint.at == second.checkpoint.at
                assert first.checkpoint.key != second.checkpoint.key
    page = study.report()
    assert page.ml[-len(MODULE_NORMS) :] == MODULE_NORMS
    assert {
        "fresh_critic_brier/decile_4",
        "snapshot/starts",
        "source_selection/snapshot/critic_rows",
    } <= set(page.keys())
