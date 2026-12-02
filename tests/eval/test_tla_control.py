"""Etude resolves the standing trial into the planned deals and verified inputs."""

from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from etude.checkpoints import CheckpointRecord, PolicyKey
from etude.controller.experiment import Experiment
from etude.eval.query import statsdb
from etude.eval.records import (
    Benchmark,
    CheckpointPlayer,
    CheckpointSlot,
    Code,
    Match,
    Tournament,
    assemble,
)
from etude.eval.result import Result, Tables
from etude.eval.tournament import evaluating, stored_runs
from etude.experiment import state_of
from etude.jobs import (
    Checkpoints,
    EvalJob,
    ExperimentState,
    RunState,
    TrainingJob,
    TrainingRunSummary,
    evaluation_group,
)
from etude.page import Page, build
from etude.records import ArtifactRef, Continuation, RunRecord
from etude.report import Include, Matches
from etude.train.read import RunData, read_all
import pytest

from experiments import eval_throughput, tla_trial_template, tla_trophies
from manabot.data import DataFile, DataManifest
from manabot.eval import agents, batch_play, tla_control, tla_trophy_deals
from manabot.eval.agent_loader import EvalTarget
from manabot.eval.agents import PolicyCache
from manabot.eval.pairing import PairingSpec
from manabot.eval.tla_trophy_deals import Deal
from manabot.eval.vector import ForwardTiming
from manabot.infra.provenance import process_fingerprints
from manabot.pools import Pool, PoolCorpus, PoolProvenance, held_out_ids
from manabot.recipes import tla_trophy, tla_trophy_cohort, tla_trophy_pools
from manabot.recipes.tla_trophy_cohort import (
    LARGE,
    MEDIUM,
    SMALL,
    V2_MEDIUM_TOURNAMENTS,
    ControlRun,
    HeuristicEvaluation,
    HeuristicTournament,
    Preset,
    cohort,
    heuristic_archive,
)
from manabot.sim.heuristic import HEURISTIC_VERSION
from tests.fixtures.training_records import recording

EXPERIMENT = "tla_trial_template"
NAME = "epochs-2"
LARGE_NAME = "epochs-2-large"
COMPARISON = "tla-v2"
PREFIX = f"{COMPARISON}-medium-{NAME}"


def trial_training(
    preset: Preset = MEDIUM, *, name: str = NAME, seeds: tuple[int, ...] | None = None
) -> TrainingJob[tla_trial_template.Config]:
    return tla_trophy.training_job(
        name,
        preset=preset,
        train=tla_trial_template.train,
        config=tla_trophy.preset_config(preset, tla_trial_template.Config),
        smoke=tla_trophy.smoke_config(tla_trial_template.Config),
        seeds=seeds,
    )


def candidate(
    control: ControlRun,
    *,
    speed: float = 1.0,
    end: int = 400,
    seed: int | None = None,
    state: RunState = "finished",
    job: str = NAME,
    experiment: str = EXPERIMENT,
) -> TrainingRunSummary:
    seed = control.seed if seed is None else seed
    name = f"{job}@{seed}"
    return TrainingRunSummary(
        name=name,
        line=name,
        job=job,
        launch=job,
        experiment=experiment,
        seed=seed,
        state=state,
        checkpoints=Checkpoints(
            CheckpointRecord(
                run=name,
                line=name,
                experiment=experiment,
                policy=PolicyKey(experiment=experiment, job=job, seed=seed),
                ordinal=ordinal,
                artifact=ArtifactRef(
                    uri=f"r2://manabot/jobs/{experiment}/{name}/out/policies/u{pin.updates}.safetensors",
                    sha256="1" * 64,
                    size_bytes=640,
                ),
                at={
                    "updates": float(pin.updates),
                    "training_seconds": pin.training_seconds / speed,
                },
            )
            for ordinal, pin in enumerate(control.checkpoints, start=2)
            if pin.updates <= end
        ),
    )


def trial_state(*runs: TrainingRunSummary, preset: Preset = MEDIUM) -> ExperimentState:
    config = tla_trophy.preset_config(
        preset, tla_trial_template.Config
    ).model_dump_json()
    return ExperimentState(
        experiment=EXPERIMENT,
        runs=tuple(
            replace(
                run,
                stored=RunData(
                    experiment=run.experiment,
                    name=run.name,
                    file=RunRecord(
                        id=f"{run.experiment}/{run.name}",
                        experiment=run.experiment,
                        job_name=run.launch,
                        seed=run.seed,
                        config=config,
                    ),
                    checkpoints=run.checkpoints,
                    outcome=None,
                    writers=(),
                ),
            )
            if run.state != "queued"
            else run
            for run in runs
        ),
    )


def record_candidate(
    directory: Path,
    run: TrainingRunSummary,
    preset: Preset,
    updates: tuple[int, ...],
    *,
    config: tla_trial_template.Config | None = None,
    continues: Continuation | None = None,
) -> None:
    with recording(
        experiment=run.experiment,
        run=run.name,
        job=run.launch,
        seed=run.seed,
        config=config
        if config is not None
        else tla_trophy.preset_config(preset, tla_trial_template.Config),
        clocks=("updates", "training_seconds"),
        continues=continues,
        directory=directory,
        strict=True,
    ) as training:
        for checkpoint in run.checkpoints:
            if checkpoint.at["updates"] in updates:
                training.checkpoint(checkpoint.artifact, checkpoint.at)


@pytest.mark.parametrize(
    ("speed", "endpoint_update", "control_updates"),
    [(0.95, 350, (350, 400)), (0.98, 400, (400, 400)), (1.5, 400, (250, 300))],
)
def test_equal_time_has_one_endpoint_for_the_cohort(
    speed: float, endpoint_update: int, control_updates: tuple[int, ...]
) -> None:
    controls = cohort("tla-v1").medium
    run = candidate(controls[0], speed=speed)
    comparisons = tla_control.time_comparisons(run.checkpoints, controls, ended=True)
    (endpoint,) = (pair for pair in comparisons if pair.endpoint)
    assert comparisons[-1] == endpoint
    assert endpoint.candidate.at["updates"] == endpoint_update
    assert tuple(pin.updates for pin in endpoint.pins) == control_updates


def test_equal_time_requires_every_control_and_a_timed_checkpoint() -> None:
    first, second = cohort(COMPARISON).medium
    early = candidate(first, speed=3, end=50)
    assert (
        tla_control.time_comparisons(early.checkpoints, (first, second), ended=True)
        == []
    )
    run = candidate(first, end=50)
    late = replace(second, checkpoints=second.checkpoints[1:])
    assert tla_control.time_comparisons(run.checkpoints, (first,), ended=True)
    assert (
        tla_control.time_comparisons(run.checkpoints, (first, late), ended=True) == []
    )
    untimed = run.checkpoints[0].model_copy(update={"at": {"updates": 50}})
    assert tla_control.time_comparisons([untimed], (first, second), ended=True) == []


@pytest.mark.parametrize("preset", [MEDIUM, LARGE], ids=lambda preset: preset.name)
def test_equal_time_pairs_are_stable_across_running_prefixes(preset: Preset) -> None:
    controls = cohort(COMPARISON).controls(preset)
    overlap_end = sum(
        control.checkpoints[-1].training_seconds for control in controls
    ) / len(controls)
    for source in controls:
        for percent in range(40, 251, 5):
            records = candidate(
                source, speed=percent / 100, end=preset.updates
            ).checkpoints
            ended = tla_control.time_comparisons(records, controls, ended=True)
            (endpoint,) = (pair for pair in ended if pair.endpoint)
            assert ended[-1] == endpoint
            overlap = min(records[-1].at["training_seconds"], overlap_end)
            assert endpoint == min(
                ended,
                key=lambda pair: abs(pair.candidate.at["training_seconds"] - overlap),
            )
            assert len({pair.candidate.key for pair in ended}) == len(ended)
            for pair in ended:
                seconds = pair.candidate.at["training_seconds"]
                for pin, control in zip(pair.pins, controls, strict=True):
                    assert pin == min(
                        control.checkpoints,
                        key=lambda pin: abs(pin.training_seconds - seconds),
                    )
                    assert abs(seconds - pin.training_seconds) <= 0.15 * max(
                        seconds, pin.training_seconds
                    )
            final_pairs = [replace(pair, endpoint=False) for pair in ended]
            for size in range(1, len(records) + 1):
                running = tla_control.time_comparisons(
                    records[:size], controls, ended=False
                )
                assert running == [
                    pair
                    for pair in final_pairs
                    if pair.candidate.at["updates"] <= records[size - 1].at["updates"]
                ]


@pytest.mark.parametrize(("speed", "total_caps"), [(1.0, "23.55"), (1.5, "24.20")])
def test_medium_trial_budget_and_fanout(speed: float, total_caps: str) -> None:
    first, second = cohort("tla-v1").medium
    runs = (candidate(first, speed=speed), candidate(second, speed=speed))
    training = tla_trial_template.training_jobs()[0]
    jobs = tla_control.control_evaluations(
        trial_state(*runs), training=training, preset=MEDIUM, version="tla-v1"
    )
    assert len(jobs) == 21
    assert training.max_usd is not None
    assert sum(job.max_usd for job in jobs) + len(runs) * training.max_usd == Decimal(
        total_caps
    )

    third_seed = candidate(first, speed=speed, seed=40903)
    with_third_seed = tla_control.control_evaluations(
        trial_state(*runs, third_seed),
        training=trial_training(seeds=(*training.seeds, 40903)),
        preset=MEDIUM,
        version="tla-v1",
    )
    assert {job.name for job in with_third_seed} == {job.name for job in jobs}


def schedule(job: EvalJob, state: ExperimentState) -> Tournament:
    resolved, gaps = assemble([job.recorded()]).resolve(
        state.lines, experiment=state.experiment
    )
    assert not gaps
    return resolved


def family_jobs(
    jobs: list[EvalJob], family: str, *, prefix: str = PREFIX
) -> list[EvalJob]:
    tag = f"{prefix}-{family}"
    return [
        job
        for job in jobs
        if isinstance(job.tournament, Benchmark)
        and job.tournament.seatings[0].tags == (tag,)
    ]


def test_queued_seed_counts_toward_the_slot_game_quota() -> None:
    assert tla_trial_template.COMPARISON == COMPARISON
    first, second = cohort(COMPARISON).medium
    run = candidate(second, end=100)
    queued = TrainingRunSummary.queued(
        f"{NAME}@{first.seed}", EXPERIMENT, NAME, first.seed
    )
    state = trial_state(queued, run)
    heuristic, *_ = tla_trial_template.eval_jobs(state)
    assert isinstance(heuristic.tournament, Benchmark)
    assert all(seat.games == 2 for seat in heuristic.tournament.seatings)
    assert Counter(c.checkpoint for c in schedule(heuristic, state).schedule()) == {
        checkpoint.key: 32 for checkpoint in run.checkpoints
    }


def test_trial_uses_its_comparison_for_evaluations_and_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    comparison = "tla-v1"
    monkeypatch.setattr(tla_trial_template, "COMPARISON", comparison)
    state = trial_state(candidate(cohort(comparison).medium[0]))

    jobs = tla_trial_template.eval_jobs(state)
    assert jobs
    assert jobs == tla_control.control_evaluations(
        state, training=trial_training(), preset=MEDIUM, version=comparison
    )
    assert tla_trial_template.report() == tla_control.control_report(
        NAME, MEDIUM, version=comparison
    )


def test_evaluation_environment_hashes_playing_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = trial_state(candidate(cohort(COMPARISON).medium[0], end=100))

    def scorer_identity() -> tuple[str, str]:
        heuristic = tla_control.control_evaluations(
            state, training=trial_training(), preset=MEDIUM, version=COMPARISON
        )[0]
        assert isinstance(heuristic.tournament, Benchmark)
        match = schedule(heuristic, state).schedule()[0].match
        return heuristic.tournament.environment.identity, match.key

    environment, match_key = scorer_identity()
    read_bytes = Path.read_bytes
    changed_source: Path

    def changed_bytes(path: Path) -> bytes:
        original = read_bytes(path)
        return original + b"\n# Edited source\n" if path == changed_source else original

    monkeypatch.setattr(Path, "read_bytes", changed_bytes)
    root = tla_trophy_pools.ROOT
    for source in (
        "manabot/recipes/tla_trophy_cohort.py",
        "manabot/eval/tla_control.py",
        "manabot/eval/card_schedule.py",
        "manabot/backends/README.md",
    ):
        changed_source = root / source
        assert scorer_identity() == (environment, match_key), source
    for source in (
        "manabot/backends/torch/facts.py",
        "manabot/backends/torch/shared_effects.py",
        "manabot/recipes/tla_trophy_pools.py",
        "manabot/eval/tla_trophy_deals.py",
        "manabot/eval/vector.py",
        "manabot/eval/match.py",
        "manabot/eval/card_metrics.py",
        "manabot/semantic/learning.py",
        "manabot/semantic/policy_catalog.py",
        "content/semantic/current/learning_schema.json",
        "content/semantic/current/setups.json",
        "managym/src/flow/game.rs",
        "managym/state/src/lib.rs",
    ):
        changed_source = root / source
        changed_environment, changed_key = scorer_identity()
        assert changed_environment != environment, source
        assert changed_key == match_key, source


def test_evaluation_environment_binds_the_loaded_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    corpus = tla_trophy_pools.corpus_input()
    original = tla_trophy_deals.trophy_environment(corpus.sha256)
    monkeypatch.setattr(
        tla_trophy_deals.managym, "world_identity", lambda: {"card_digest": "0" * 64}
    )
    changed = tla_trophy_deals.trophy_environment(corpus.sha256)
    assert changed.files == original.files
    assert changed.identity != original.identity


@pytest.mark.parametrize("delivered", [False, True], ids=["checkout", "delivered"])
def test_worker_keeps_corpus_positions_and_records_the_selected_policy_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, delivered: bool
) -> None:
    ids = ("a", "b", "c", "d", "e")
    basics = ("Island", "Mountain", "Plains", "Forest", "Swamp")
    held_out = held_out_ids(ids, 4)
    corpus = PoolCorpus(
        pools=tuple(
            Pool(
                id=pool_id,
                cards={},
                human_build={basic: 40},
                split="held_out" if pool_id in held_out else "train",
            )
            for pool_id, basic in zip(ids, basics, strict=True)
        ),
        provenance=PoolProvenance(
            source_corpus_sha256="0" * 64,
            source_dump_sha256="0" * 64,
            url="",
            attribution="",
            license="",
            held_out_count=len(held_out),
            basic_lands=basics,
            human_build_indexes=dict.fromkeys(ids, 0),
        ),
    )
    data = corpus.model_dump_json().encode()
    digest = sha256(data).hexdigest()
    manifest = DataManifest(
        store="r2://fixture",
        files={tla_trophy_pools.POOLS: DataFile(sha256=digest, bytes=len(data))},
    )
    monkeypatch.setattr(tla_trophy_pools, "load_manifest", lambda: manifest)
    if delivered:
        monkeypatch.setenv("ETUDE_INPUTS_DIR", str(tmp_path))
    else:
        monkeypatch.delenv("ETUDE_INPUTS_DIR", raising=False)
        monkeypatch.setattr(tla_trophy_pools, "ROOT", tmp_path)
    path = tla_trophy_pools.corpus_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    reordered = corpus.model_copy(update={"pools": corpus.pools[::-1]})
    path.write_text(reordered.model_dump_json())

    state = trial_state(candidate(cohort(COMPARISON).medium[0], end=100))
    job = tla_trial_template.eval_jobs(state)[0]
    assert isinstance(job.tournament, Benchmark)
    scheduled = tuple(
        Match[Deal].model_validate(call.match)
        for call in schedule(job, state).schedule()
    )
    other = next(m for m in scheduled if m.config == tla_trophy_deals.held_out_deal(0))
    match = next(m for m in scheduled if m.config == tla_trophy_deals.held_out_deal(1))
    pools = tuple(pool for pool in corpus.pools if pool.id in held_out)
    expected_pair = tla_trophy_deals.filtered_pool_pairing(
        match.config, pools, digest, arena=tla_trophy_deals.ARENA
    )
    key = match.key
    earlier_card = next(iter(pools[other.config.first].human_build))
    selected = pools[match.config.first]
    selected_card = next(iter(selected.human_build))
    unsupported: set[str] = set()
    checked: set[str] = set()

    def unsupported_cards(names: list[str]) -> list[str]:
        checked.update(names)
        return sorted(unsupported.intersection(names))

    monkeypatch.setattr(
        tla_trophy_pools.managym, "unsupported_cards", unsupported_cards
    )
    target: EvalTarget = "cpu"
    caches = {"cpu": agents.policy_cache("cpu"), "mlx": agents.policy_cache("mlx")}
    monkeypatch.setattr(tla_trophy_deals, "select_device", lambda: target)
    monkeypatch.setattr(agents, "_worker_policies", caches.__getitem__)
    played: list[str] = []

    def score(
        batch: Sequence[tuple[Match[Deal], PairingSpec]],
        *,
        policies: PolicyCache,
        slots: int,
        replay_workers: int,
        output_dir: Path | None,
        timing: ForwardTiming,
    ) -> Iterator[tuple[Match[Deal], Result | Exception]]:
        assert policies is caches[target]
        for scheduled, spec in batch:
            if scheduled.key == key:
                assert spec == expected_pair
            played.append(scheduled.key)
            yield scheduled, Result(tables={"plays": [{"seat": 0, "score": 0.8}]})

    monkeypatch.setattr(batch_play, "play_pairings", score)
    outcomes: dict[str, Tables | Result | Exception] = {}

    def collect(scheduled: Match[Deal], result: Tables | Result | Exception) -> None:
        outcomes[scheduled.key] = result

    with pytest.raises(ValueError, match="TLA trophy corpus SHA-256 mismatch"):
        tla_trophy_deals.play_batch([match], collect)
    with pytest.raises(ValueError, match="TLA trophy corpus SHA-256 mismatch"):
        eval_throughput.local_pairings([match])
    with pytest.raises(ValueError, match="TLA trophy corpus SHA-256 mismatch"):
        eval_throughput.verified_corpus_sha256(2)
    assert not outcomes and not played and not checked
    path.write_bytes(data)

    for field, position in (("first", -1), ("second", len(pools))):
        invalid = match.config.model_copy(update={field: position})
        with pytest.raises(ValueError, match=f"held-out pool position {position}"):
            tla_trophy_deals.held_out_pairing(invalid, path, digest)

    unsupported.add(selected_card)
    tla_trophy_deals.play_batch([match, other], collect)
    assert played == [other.key]
    error = outcomes[key]
    assert isinstance(error, ValueError)
    assert str(error) == f"pool {selected.id} has unsupported cards: {selected_card}"
    assert isinstance(outcomes[other.key], Result)
    with pytest.raises(ValueError, match=f"pool {selected.id} has unsupported cards"):
        eval_throughput.local_pairings([match])

    fingerprints = process_fingerprints()
    for target, backend, device in (("cpu", "torch", "cpu"), ("mlx", "mlx", "mps")):
        unsupported.clear()
        if target == "cpu":
            unsupported.add(earlier_card)
        assert eval_throughput.verified_corpus_sha256(2) == digest
        assert eval_throughput.local_pairings([match])[key] == replace(
            expected_pair, arena=eval_throughput.ARENA
        )
        checked.clear()
        directory = tmp_path / target
        with evaluating(
            job.tournament.environment,
            experiment=EXPERIMENT,
            matches=(match,),
            lines=state.lines,
            directory=directory,
        ) as active:
            tla_trophy_deals.play_batch([match], active.store)

        stored = stored_runs(EXPERIMENT, directory=directory)
        (folder,) = stored.folders
        (record,) = stored.records(folder)
        assert record.match.key == key
        assert record.execution == {
            **fingerprints,
            "backend": backend,
            "device": device,
        }
        assert checked == {
            *pools[match.config.first].human_build,
            *pools[match.config.second].human_build,
        }

    assert played == [other.key, key, key]


@pytest.mark.experiment_data(tla_trophy_pools.POOLS)
def test_pinned_corpus_keeps_the_existing_192_deal_schedule() -> None:
    path = tla_trophy_pools.ROOT / tla_trophy_pools.POOLS
    digest = tla_trophy_pools.corpus_input().sha256
    pools = tla_trophy_pools.read_pools(path, digest, "held_out")
    previous = tla_trophy_pools.read_playable_pools(path, digest, "held_out")
    assert len(pools) == len(previous) == 873
    for index in range(192):
        deal = tla_trophy_deals.held_out_deal(index)
        pairing = tla_trophy_deals.held_out_pairing(deal, path, digest)
        frozen = tla_trophies.filtered_pool_pairing(deal, previous, digest)
        assert pairing == replace(frozen, arena=tla_trophy_deals.ARENA)
        assert pairing.matchup.entries == (
            previous[deal.first].id,
            previous[deal.second].id,
        )


def test_equal_time_claims_shared_matches_before_equal_updates() -> None:
    runs = tuple(candidate(control) for control in cohort(COMPARISON).medium)
    state = trial_state(*runs)
    jobs = tla_control.control_evaluations(
        state, training=trial_training(), preset=MEDIUM, version=COMPARISON
    )
    time_jobs = family_jobs(jobs, "equal-time")
    update_jobs = family_jobs(jobs, "equal-updates")
    assert jobs.index(time_jobs[-1]) < jobs.index(update_jobs[0])
    time_matches, update_matches = (
        {
            called.match.key
            for job in family
            for called in schedule(job, state).schedule()
        }
        for family in (time_jobs, update_jobs)
    )
    assert time_matches == update_matches


def test_presets_use_disjoint_tournament_names_and_tags() -> None:
    medium = tla_control.control_evaluations(
        trial_state(candidate(cohort(COMPARISON).medium[0])),
        training=trial_training(MEDIUM),
        preset=MEDIUM,
        version=COMPARISON,
    )
    large = tla_control.control_evaluations(
        trial_state(
            candidate(cohort(COMPARISON).large[0], end=LARGE.updates), preset=LARGE
        ),
        training=trial_training(LARGE),
        preset=LARGE,
        version=COMPARISON,
    )
    assert {job.name for job in medium}.isdisjoint(job.name for job in large)
    for preset, jobs in ((MEDIUM, medium), (LARGE, large)):
        prefix = f"{COMPARISON}-{preset.name}-{NAME}"
        assert {
            tag
            for job in jobs
            if isinstance(job.tournament, Benchmark)
            for tag in job.tournament.seatings[0].tags
        } == {
            f"{prefix}-{family}"
            for family in ("heuristic", "equal-updates", "equal-time", "anchors")
        }
        report = tla_control.control_report(NAME, preset, version=COMPARISON)
        for curve, family in zip(
            report.evals[1:3], ("equal-updates", "equal-time"), strict=True
        ):
            assert curve.matches == tuple(
                Matches(seating=f"{prefix}-{family}-deal-{i}") for i in range(1, 161)
            )


@pytest.mark.parametrize(
    ("run_state", "end"), [("running", 200), ("failed", 1400), ("finished", 2000)]
)
def test_fresh_large_run_schedules_deals_on_its_own_grid(
    run_state: RunState, end: int
) -> None:
    source = cohort(COMPARISON).large[0]
    initial = replace(source.checkpoints[0], updates=0, training_seconds=0)
    run = candidate(
        replace(source, checkpoints=(initial, *source.checkpoints)),
        end=end,
        state=run_state,
    )
    state = trial_state(run, preset=LARGE)
    prefix = f"{COMPARISON}-large-{NAME}"
    jobs = tla_control.control_evaluations(
        state, training=trial_training(LARGE), preset=LARGE, version=COMPARISON
    )
    for job in jobs:
        assert isinstance(job.tournament, Benchmark)
        assert Counter(c.checkpoint for c in schedule(job, state).schedule()) == {
            checkpoint.key: len(job.tournament.seatings)
            for checkpoint in job.checkpoints
        }

    by_name = {job.name: job for job in jobs}
    heuristic = by_name[f"{prefix}-heuristic"]
    assert [c.at["updates"] for c in heuristic.checkpoints] == list(
        range(0, end + 1, 100)
    )
    time_jobs = {name for name in by_name if name.startswith(f"{prefix}-equal-time-")}
    assert time_jobs
    time_endpoints = {name for name in time_jobs if name.endswith("-endpoint")}
    if run_state == "running":
        assert not time_endpoints
    else:
        pin = source.player(end).name.replace("/", "-")
        assert time_endpoints == {f"{prefix}-equal-time-{pin}-endpoint"}
        endpoint = by_name[next(iter(time_endpoints))]
        assert tuple(endpoint.checkpoints) == (run.checkpoints[-1],)
        assert len(schedule(endpoint, state).schedule()) == 128

    heuristic_endpoint = by_name.get(f"{prefix}-heuristic-endpoint")
    anchors = {name for name in by_name if name.startswith(f"{prefix}-anchors-")}
    if run_state == "finished":
        assert heuristic_endpoint is not None
        assert tuple(heuristic_endpoint.checkpoints) == (run.checkpoints[-1],)
        (anchor,) = anchors
        anchor_matches = {
            called.match.key for called in schedule(by_name[anchor], state).schedule()
        }
        control_matches = {
            called.match.key
            for job in jobs
            if job.name.startswith(
                (f"{prefix}-equal-updates-", f"{prefix}-equal-time-")
            )
            for called in schedule(job, state).schedule()
        }
        assert len(anchor_matches) == 32
        assert anchor_matches.isdisjoint(control_matches)
        assert len(jobs) == 24
        assert sum(job.max_usd for job in jobs) + LARGE.max_usd == Decimal("28.20")
    else:
        assert heuristic_endpoint is None
        assert not anchors


def test_same_preset_etude_continue_preserves_checkpoints_in_the_learner_line(
    tmp_path: Path,
) -> None:
    source = cohort(COMPARISON).medium[0]
    parent = candidate(source, end=200)
    record_candidate(tmp_path, parent, MEDIUM, (100, 200))
    (stored,) = read_all(tmp_path, EXPERIMENT)
    assert stored.file is not None
    child = candidate(source, job=f"{NAME}-continued")
    record_candidate(
        tmp_path,
        child,
        MEDIUM,
        (300, 400),
        continues=Continuation(
            parent=stored.file.source_key, clock="updates", value=200
        ),
    )
    state = state_of(read_all(tmp_path, EXPERIMENT), EXPERIMENT, retained=())
    (line,) = state.lines
    assert line.name == parent.name
    jobs = tla_control.control_evaluations(
        state, training=trial_training(), preset=MEDIUM, version=COMPARISON
    )
    heuristic, *_ = jobs
    assert heuristic.name == f"{PREFIX}-heuristic"
    assert {c.at["updates"]: c.run for c in heuristic.checkpoints} == {
        100: parent.name,
        200: parent.name,
        300: child.name,
        400: child.name,
    }
    assert Counter(c.checkpoint for c in schedule(heuristic, state).schedule()) == {
        c.key: 32 for c in heuristic.checkpoints
    }
    endpoints = [
        job for job in family_jobs(jobs, "equal-time") if job.name.endswith("-endpoint")
    ]
    assert len(endpoints) == 2
    assert all(
        [(c.run, c.at["updates"]) for c in job.checkpoints] == [(child.name, 400)]
        for job in endpoints
    )


def test_evaluator_rejects_mixed_checkpoint_roles() -> None:
    first, second = (candidate(control) for control in cohort(COMPARISON).medium)
    ema = second.checkpoints[-1].model_copy(update={"role": "ema"})
    state = trial_state(
        first, replace(second, checkpoints=Checkpoints((*second.checkpoints, ema)))
    )
    with pytest.raises(ValueError, match="one job and role"):
        tla_control.control_evaluations(
            state, training=trial_training(), preset=MEDIUM, version=COMPARISON
        )


def test_trial_seats_all_seeds_and_lowers_verified_control_inputs() -> None:
    v1_prefix = f"tla-v1-medium-{NAME}"
    selected = cohort("tla-v1")
    first, second = selected.medium
    third_seed = candidate(first, speed=1.8, seed=40903)
    runs = (candidate(first), candidate(second), third_seed)
    state = trial_state(*runs)
    jobs = tla_control.control_evaluations(
        state,
        training=trial_training(seeds=(first.seed, second.seed, 40903)),
        preset=MEDIUM,
        version="tla-v1",
    )
    by_name = {job.name: job for job in jobs}
    assert len(by_name) == len(jobs)
    for job in jobs:
        assert isinstance(job.tournament, Benchmark)
        extended = (
            len(job.tournament.seatings) > 32 or job.name == f"{v1_prefix}-heuristic"
        )
        assert job.require_hours() == (1 if extended else 0.5)
        assert job.max_usd == Decimal("1.30" if extended else "0.65")
    families = {
        family: family_jobs(jobs, family, prefix=v1_prefix)
        for family in ("equal-updates", "equal-time", "anchors")
    }
    assert len(families["equal-updates"]) == 8
    assert len(families["equal-time"]) == 18
    assert len(families["anchors"]) == 1
    for family, group in families.items():
        for job in group:
            assert isinstance(job.tournament, Benchmark)
            seatings = job.tournament.seatings
            assert all(isinstance(seat.players[0], CheckpointSlot) for seat in seatings)
            assert len({seat.players[1].key for seat in seatings}) == 1
            assert all(seat.games == 3 for seat in seatings)
            assert all(seat.seeds == "every" for seat in seatings)
            start = 161 if family == "anchors" else 1
            if job.name.endswith("-endpoint"):
                start = 33
            assert [seat.name for seat in seatings] == [
                f"{v1_prefix}-{family}-deal-{i}"
                for i in range(start, start + len(seatings))
            ]
            assert [seat.config for seat in seatings] == [
                tla_trophy_deals.held_out_deal(i - 1)
                for i in range(start, start + len(seatings))
            ]

    for suffix, deals in (("heuristic", 32), ("heuristic-endpoint", 128)):
        job = by_name[f"{v1_prefix}-{suffix}"]
        matches = schedule(job, state).schedule()
        assert Counter(c.checkpoint for c in matches) == dict.fromkeys(
            (c.key for c in job.checkpoints), deals
        )
        for called in matches:
            opponent = called.match.players[1]
            assert isinstance(opponent, Code)
            assert opponent.config["version"] == HEURISTIC_VERSION
            assert called.tags == (f"{v1_prefix}-heuristic",)

    # The faster seed meets earlier control pins at equal time.
    fast_pins = {100: 50, 200: 100, 300: 150, 400: 250}
    for family in ("equal-updates", "equal-time"):
        counts: Counter[tuple[str, int, str]] = Counter()
        match_keys = set()
        for job in families[family]:
            for called in schedule(job, state).schedule():
                a, b = called.match.players
                assert isinstance(a, CheckpointPlayer) and isinstance(
                    b, CheckpointPlayer
                )
                assert not b.checkpoint.at
                assert called.tags == (f"{v1_prefix}-{family}",)
                assert called.match.index == 0
                assert called.match.key not in match_keys
                match_keys.add(called.match.key)
                counts[
                    a.checkpoint.key, int(a.checkpoint.at["updates"]), b.checkpoint.key
                ] += 1

        expected = {}
        for run in runs:
            for checkpoint in run.checkpoints.at("updates", *fast_pins):
                update = int(checkpoint.at["updates"])
                pin = (
                    fast_pins[update]
                    if family == "equal-time" and run == third_seed
                    else update
                )
                for control in (first, second):
                    expected[
                        checkpoint.key, update, control.player(pin).checkpoint.key
                    ] = 160 if update == 400 else 32
        assert counts == expected

    anchors = [
        match
        for job in families["anchors"]
        for match in schedule(job, state).schedule()
    ]
    assert len(anchors) == 3 * 32
    assert all(c.match.players[1] == selected.anchors[0] for c in anchors)

    # Lower the real job using Etude's worker format. Pins arrive as verified
    # inputs, including when the slot holds candidates at different updates.
    for control in (first, second):
        opponent = control.player(100)
        (time_job,) = (
            job
            for job in families["equal-time"]
            if isinstance(job.tournament, Benchmark)
            and job.tournament.seatings[0].players[1] == opponent
        )
        assert {c.at["updates"] for c in time_job.checkpoints} == {100, 200}
        plain = time_job.lower(state, lines=state.lines)
        (recorded,) = evaluation_group(plain).evaluations
        assert recorded.play.module == "manabot.eval.tla_trophy_deals"
        assert recorded.play.load() is tla_trophy_deals.play_batch
        assert all(
            item.uri and item.sha256 and item.size_bytes for item in plain.inputs
        )
        ref = opponent.checkpoint
        assert any(
            item.uri == ref.address
            and item.sha256 == ref.artifact.sha256
            and item.size_bytes == ref.artifact.size_bytes
            for item in plain.inputs
        )


def test_failed_run_densifies_only_its_overlapping_endpoint() -> None:
    v1_prefix = f"tla-v1-medium-{NAME}"
    control = cohort("tla-v1").medium[0]
    run = candidate(control, speed=0.9, end=300, state="failed")
    jobs = tla_control.control_evaluations(
        trial_state(run), training=trial_training(), preset=MEDIUM, version="tla-v1"
    )
    assert not family_jobs(jobs, "anchors", prefix=v1_prefix)
    assert f"{v1_prefix}-heuristic-endpoint" not in {job.name for job in jobs}
    assert {
        job.tournament.seatings[0].players[1].key
        for job in family_jobs(jobs, "equal-time", prefix=v1_prefix)
        if job.name.endswith("-endpoint") and isinstance(job.tournament, Benchmark)
    } == {opponent.player(350).key for opponent in cohort("tla-v1").medium}


def test_terminal_time_pairs_extend_the_running_tournaments() -> None:
    v1_prefix = f"tla-v1-medium-{NAME}"
    first, second = cohort("tla-v1").medium
    runs = (
        candidate(first, speed=0.95, state="running"),
        candidate(second, state="running"),
    )
    running = {
        job.name: job
        for job in family_jobs(
            tla_control.control_evaluations(
                trial_state(*runs),
                training=trial_training(),
                preset=MEDIUM,
                version="tla-v1",
            ),
            "equal-time",
            prefix=v1_prefix,
        )
    }
    finished = tuple(replace(run, state="finished") for run in runs)
    state = trial_state(*finished)
    final = {
        job.name: job
        for job in family_jobs(
            tla_control.control_evaluations(
                state, training=trial_training(), preset=MEDIUM, version="tla-v1"
            ),
            "equal-time",
            prefix=v1_prefix,
        )
    }
    assert running.keys() < final.keys()
    for name, old in running.items():
        assert old.tournament == final[name].tournament
        assert {c.key for c in old.checkpoints} <= {
            c.key for c in final[name].checkpoints
        }

    first_endpoint = finished[0].checkpoints[-2].key  # u350 is off the stride.
    second_endpoint = finished[1].checkpoints[-1].key
    assert first_endpoint not in {
        c.key for job in running.values() for c in job.checkpoints
    }
    assert finished[0].checkpoints[-1].key not in {
        c.key for job in final.values() for c in job.checkpoints
    }
    expected_extra = {
        first.player(350).key: {first_endpoint: 128},
        first.player(400).key: {second_endpoint: 128},
        second.player(400).key: {first_endpoint: 128, second_endpoint: 128},
    }
    extra_by_pin = {
        job.tournament.seatings[0].players[1].key: job
        for name, job in final.items()
        if name.endswith("-endpoint") and isinstance(job.tournament, Benchmark)
    }
    assert extra_by_pin.keys() == expected_extra.keys()
    for pin, extra in extra_by_pin.items():
        assert (
            Counter(c.checkpoint for c in schedule(extra, state).schedule())
            == expected_extra[pin]
        )
        base = final[extra.name.removesuffix("-endpoint")]
        base_counts = Counter(c.checkpoint for c in schedule(base, state).schedule())
        assert all(base_counts[key] == 32 for key in expected_extra[pin])


def test_report_selects_family_tags_and_only_compatible_heuristic_overlays() -> None:
    # tla-v1 controls were scored against native-v3, so their heuristic curve is omitted.
    v1_prefix = f"tla-v1-medium-{NAME}"
    v1_report = tla_control.control_report(NAME, MEDIUM, version="tla-v1")
    assert v1_report.include == (
        Include(experiment="tla_learning_utilization", jobs=("control",)),
    )
    for control in cohort("tla-v1").medium:
        assert f"{control.experiment}/{control.run}" in v1_report.evals[0].title
    assert [panel.matches for panel in v1_report.evals] == [
        (Matches(tag=f"{v1_prefix}-heuristic"),),
        tuple(
            Matches(seating=f"{v1_prefix}-equal-updates-deal-{i}")
            for i in range(1, 161)
        ),
        tuple(
            Matches(seating=f"{v1_prefix}-equal-time-deal-{i}") for i in range(1, 161)
        ),
        Matches(tag=f"{v1_prefix}-anchors"),
    ]

    # The retained tla-v2 controls were scored against HEURISTIC_VERSION (native-v4),
    # so their heuristic tournaments overlay directly.
    report = tla_control.control_report(NAME, MEDIUM, version=COMPARISON)
    assert report.include == (
        Include(
            experiment="tla_aligned_bf16",
            jobs=("screen-ep2",),
            tournaments=(
                "tla-bf16-held-out-32-screen-ep2",
                "tla-bf16-held-out-extra-128-screen-ep2-u400",
            ),
        ),
    )
    assert (
        Matches(tournament="tla-bf16-held-out-32-screen-ep2") in report.evals[0].matches
    )
    assert [panel.matches for panel in report.evals[1:]] == [
        tuple(
            Matches(seating=f"{PREFIX}-equal-updates-deal-{i}") for i in range(1, 161)
        ),
        tuple(Matches(seating=f"{PREFIX}-equal-time-deal-{i}") for i in range(1, 161)),
        Matches(tag=f"{PREFIX}-anchors"),
    ]

    large = tla_control.control_report(NAME, LARGE, version=COMPARISON)
    assert large.include == (
        Include(experiment="tla_trophies_colab_500k_v2", jobs=("w160l8",)),
    )
    assert large.evals[0].matches == (
        Matches(tag=f"{COMPARISON}-large-{NAME}-heuristic"),
    )
    assert "tla_trophies_colab_500k_v2/w160l8@40902" in large.evals[0].title


def register_heuristic_tournaments(
    monkeypatch: pytest.MonkeyPatch, *evaluations: HeuristicEvaluation
) -> tuple[HeuristicTournament, ...]:
    archive = heuristic_archive(
        *tla_trophy_cohort.HEURISTIC_ARCHIVE.values(), *evaluations
    )
    monkeypatch.setattr(tla_trophy_cohort, "HEURISTIC_ARCHIVE", archive)
    return tuple(evaluation.key for evaluation in evaluations)


def test_reports_share_archive_scoring_across_comparisons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = cohort(COMPARISON)
    future = replace(selected, version="tla-next", medium=selected.medium[1:])
    monkeypatch.setitem(tla_trophy_cohort.COHORTS, future.version, future)

    retained = tla_control.control_report(NAME, MEDIUM, version=COMPARISON)
    next_report = tla_control.control_report(NAME, MEDIUM, version=future.version)
    assert retained.include == next_report.include
    assert retained.evals[0].title == next_report.evals[0].title
    assert "(float32 candidate, bf16 archive)" in next_report.evals[0].title


def test_report_keeps_distinct_archive_scoring_precisions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = cohort(COMPARISON)
    first, second = selected.medium
    tournaments = register_heuristic_tournaments(
        monkeypatch,
        HeuristicEvaluation(
            second.experiment,
            "float32-held-out",
            HEURISTIC_VERSION,
            "float32",
            job="screen-ep2",
        ),
    )
    second = replace(
        second, heuristic_tournaments=(*V2_MEDIUM_TOURNAMENTS, *tournaments)
    )
    monkeypatch.setitem(
        tla_trophy_cohort.COHORTS, COMPARISON, replace(selected, medium=(first, second))
    )

    report = tla_control.control_report(NAME, MEDIUM, version=COMPARISON)
    assert report.include[0].tournaments == tuple(
        sorted(evaluation.tournament for evaluation in second.heuristic_evaluations)
    )
    assert "(float32 candidate, bf16/float32 archive)" in report.evals[0].title


def test_mixed_heuristics_keep_both_controls_in_head_to_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retained = cohort(COMPARISON)
    older = cohort("tla-v1").medium[1]
    first = retained.medium[0]
    tournaments = register_heuristic_tournaments(
        monkeypatch,
        HeuristicEvaluation(
            first.experiment, "older-screen", "native-v3", "float32", job="older"
        ),
    )
    current = replace(
        first,
        heuristic_tournaments=(*tournaments, *first.heuristic_tournaments),
    )
    mixed = replace(retained, medium=(current, older))
    monkeypatch.setattr(tla_control, "cohort", lambda version: mixed)

    report = tla_control.control_report(NAME, MEDIUM, version=COMPARISON)
    tournaments = tuple(sorted(e.tournament for e in first.heuristic_evaluations))
    assert report.include == (
        Include(
            experiment=current.experiment, jobs=("screen-ep2",), tournaments=tournaments
        ),
        Include(experiment=older.experiment, jobs=("control",)),
    )
    heuristic = report.evals[0]
    assert heuristic.matches == (
        Matches(tag=f"{PREFIX}-heuristic"),
        *(Matches(tournament=tournament) for tournament in tournaments),
    )
    assert (
        f"no {HEURISTIC_VERSION} evaluation for {older.experiment}/{older.run}"
        in heuristic.title
    )
    assert current.run not in heuristic.title

    state = trial_state(candidate(current))
    jobs = tla_control.control_evaluations(
        state, training=trial_training(), preset=MEDIUM, version=COMPARISON
    )
    run_by_pin = {
        run.player(pin.updates).key: run.run
        for run in mixed.medium
        for pin in run.checkpoints
    }
    for family in ("equal-updates", "equal-time"):
        assert {
            run_by_pin[called.match.players[1].key]
            for job in family_jobs(jobs, family)
            for called in schedule(job, state).schedule()
        } == {current.run, older.run}


def test_report_selects_heuristic_tournaments_by_preset_in_one_experiment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    incumbent = cohort(COMPARISON)
    experiment = "tla-v2-rc"
    register_heuristic_tournaments(
        monkeypatch,
        *(
            HeuristicEvaluation(experiment, name, HEURISTIC_VERSION, "float32", job=job)
            for name, job in (
                ("medium-shared", "medium"),
                ("medium-40901", "medium"),
                ("medium-40902", "medium"),
                ("large-shared", "large"),
            )
        ),
    )
    medium = tuple(
        replace(
            run,
            experiment=experiment,
            run=f"medium@{run.seed}",
            heuristic_tournaments=(
                (experiment, "medium-shared"),
                (experiment, f"medium-{run.seed}"),
            ),
        )
        for run in incumbent.medium
    )
    large = replace(
        incumbent.large[0],
        experiment=experiment,
        run="large@40902",
        heuristic_tournaments=((experiment, "large-shared"),),
    )
    promoted = replace(
        incumbent,
        medium=medium,
        large=(large, replace(large, seed=40901, run="large@40901")),
    )
    monkeypatch.setattr(tla_control, "cohort", lambda version: promoted)

    for preset, tournaments in (
        (MEDIUM, ("medium-40901", "medium-40902", "medium-shared")),
        (LARGE, ("large-shared",)),
    ):
        report = tla_control.control_report(NAME, preset, version=COMPARISON)
        assert report.include == (
            Include(
                experiment=experiment, jobs=(preset.name,), tournaments=tournaments
            ),
        )
        assert report.evals[0].matches[1:] == tuple(
            Matches(tournament=tournament) for tournament in tournaments
        )
        assert report.evals[0].title == (
            "Score against the heuristic (source-tournament context, all scored seeds)"
        )
        assert "only under matching training conditions" in report.evals[2].title


@pytest.fixture
def trial_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ETUDE_HOME", str(tmp_path / "home"))
    directory = tmp_path / "runs"
    monkeypatch.setenv("ETUDE_TRACK_DIR", str(directory))
    monkeypatch.setattr(tla_control, "DEALS", 2)
    monkeypatch.setattr(tla_control, "ENDPOINT_DEALS", 4)
    return directory


def endpoint_deal_result(
    scores: tuple[float | None, ...], *, device: str = "cpu"
) -> Result:
    return Result(
        tables={
            "plays": [
                {
                    "seat": seat,
                    "game": leg,
                    "score": 1 - score if seat == 1 and score is not None else score,
                    "valid": score is not None,
                    "failure": "timeout" if score is None else None,
                }
                for leg, score in enumerate(scores)
                for seat in (0, 1)
            ]
        },
        execution={"backend": "torch", "device": device},
    )


@pytest.mark.parametrize("family", ["equal-time", "equal-updates"])
def test_endpoint_readout_keeps_absent_and_checkpointless_seeds(
    trial_records: Path, family: tla_control.EndpointFamily
) -> None:
    first, second = cohort(COMPARISON).medium
    state = trial_state(candidate(second, end=0, state="failed"))
    (training,) = tla_trial_template.training_jobs()
    results = tla_control.endpoint_results(
        state,
        training=training,
        preset=MEDIUM,
        version=COMPARISON,
        family=family,
        source=trial_records,
    )

    assert [(row.seed, row.control, row.missing) for row in results] == [
        (seed, control, missing)
        for seed, missing in (
            (first.seed, "no-training-line"),
            (second.seed, "no-saved-checkpoint"),
        )
        for control in (first, second)
    ]
    for row in results:
        assert row.candidate is None
        assert row.control_pin is None
        assert (row.scheduled, row.delivered, row.complete, row.score) == (
            0,
            0,
            0,
            None,
        )


@pytest.mark.parametrize("family", ["equal-time", "equal-updates"])
def test_endpoint_readout_scores_the_declared_verification_roster(
    trial_records: Path, family: tla_control.EndpointFamily
) -> None:
    first, second = cohort(COMPARISON).medium
    training = trial_training(name="verification-rc", seeds=(first.seed, 40903, 40904))
    admitted = candidate(first, job=training.name)
    verification = candidate(first, seed=40903, job=training.name)
    omitted = candidate(second, job=training.name)
    other_job = candidate(first, seed=40904)
    state = trial_state(admitted, verification, omitted, other_job)
    jobs = tla_control.control_evaluations(
        state, training=training, preset=MEDIUM, version=COMPARISON
    )
    original = tla_control.control_evaluations(
        state,
        training=trial_training(
            name=training.name, seeds=(*training.seeds, second.seed)
        ),
        preset=MEDIUM,
        version=COMPARISON,
    )
    prefix = f"{COMPARISON}-medium-{training.name}"
    admitted_keys = {c.key for run in (admitted, verification) for c in run.checkpoints}
    omitted_keys = {c.key for c in omitted.checkpoints}
    for scheduled_family in ("heuristic", "equal-time", "equal-updates", "anchors"):
        unfiltered = {
            (called.checkpoint, called.match.key)
            for job in family_jobs(original, scheduled_family, prefix=prefix)
            for called in schedule(job, state).schedule()
        }
        roster_matches = {
            (called.checkpoint, called.match.key)
            for job in family_jobs(jobs, scheduled_family, prefix=prefix)
            for called in schedule(job, state).schedule()
        }
        assert {checkpoint for checkpoint, _ in unfiltered} & omitted_keys
        assert roster_matches == {
            pair for pair in unfiltered if pair[0] in admitted_keys
        }

    assert verification.checkpoints.last is not None
    checkpoint = verification.checkpoints.last.ref
    matches = [
        called.match
        for job in family_jobs(jobs, family, prefix=prefix)
        for called in schedule(job, state).schedule()
        if called.checkpoint == checkpoint.key
    ]
    assert len(matches) == 8
    with evaluating(
        jobs[0].tournament.environment,
        experiment=EXPERIMENT,
        matches=matches,
        directory=trial_records,
        run="verification-endpoints",
    ) as active:
        for match in matches:
            active.store(match, endpoint_deal_result((1, 1, 0, 1)))

    rows = tla_control.endpoint_results(
        state,
        training=training,
        preset=MEDIUM,
        version=COMPARISON,
        family=family,
        source=trial_records,
    )
    assert [(row.seed, row.control) for row in rows] == [
        (seed, control) for seed in training.seeds for control in (first, second)
    ]
    for row in rows[2:4]:
        assert row.candidate == checkpoint
        assert row.control_pin == row.control.player(MEDIUM.updates)
        assert (row.scheduled, row.delivered, row.complete, row.score) == (
            4,
            4,
            4,
            0.75,
        )
    for row in rows[4:]:
        assert (row.candidate, row.control_pin, row.deals, row.missing) == (
            None,
            None,
            (),
            "no-training-line",
        )


def test_same_launch_name_requires_matching_config(trial_records: Path) -> None:
    first, _ = cohort(COMPARISON).medium
    (training,) = tla_trial_template.training_jobs()
    intended = candidate(first)
    wrong = replace(intended, name=f"{intended.name}-older")
    record_candidate(
        trial_records,
        wrong,
        MEDIUM,
        (400,),
        config=training.config.model_copy(update={"epochs": 1}),
    )
    wrong_only = state_of(read_all(trial_records, EXPERIMENT), EXPERIMENT, retained=())
    assert tla_trial_template.eval_jobs(wrong_only) == []
    rows = tla_control.endpoint_results(
        wrong_only,
        training=training,
        preset=MEDIUM,
        version=COMPARISON,
        family="equal-updates",
        source=trial_records,
    )
    assert all(row.missing == "no-training-line" and not row.deals for row in rows)

    record_candidate(trial_records, intended, MEDIUM, (400,))
    records = read_all(trial_records, EXPERIMENT)
    intended_only = state_of(
        [record for record in records if record.name == intended.name],
        EXPERIMENT,
        retained=(),
    )
    with_both = state_of(records, EXPERIMENT, retained=())
    assert {line.launch for line in with_both.lines} == {NAME}
    assert len({line.job for line in with_both.lines}) == 2
    original_jobs = tla_trial_template.eval_jobs(intended_only)
    jobs = tla_trial_template.eval_jobs(with_both)
    for family in ("heuristic", "equal-time", "equal-updates", "anchors"):
        original = {
            called.match.key
            for job in family_jobs(original_jobs, family)
            for called in schedule(job, intended_only).schedule()
        }
        assert original
        assert {
            called.match.key
            for job in family_jobs(jobs, family)
            for called in schedule(job, with_both).schedule()
        } == original
    assert {c.run for job in jobs for c in job.checkpoints} == {intended.name}

    job = family_jobs(original_jobs, "equal-updates")[0]
    match = next(iter(schedule(job, intended_only).schedule())).match
    with evaluating(
        job.tournament.environment,
        experiment=EXPERIMENT,
        matches=[match],
        directory=trial_records,
        run="intended-launch-eval",
    ) as active:
        active.store(match, endpoint_deal_result((1, 1, 1, 1)))
    rows = tla_control.endpoint_results(
        with_both,
        training=training,
        preset=MEDIUM,
        version=COMPARISON,
        family="equal-updates",
        source=trial_records,
    )
    assert all(row.missing is None for row in rows if row.seed == first.seed)
    assert [
        (deal.match.key, deal.run, deal.score)
        for row in rows
        for deal in row.deals
        if deal.run is not None
    ] == [(match.key, "intended-launch-eval", 1)]


def test_declared_smoke_config_schedules_heuristic_in_smoke_store(
    trial_records: Path,
) -> None:
    first, _ = cohort(COMPARISON).medium
    (training,) = tla_trial_template.training_jobs()
    assert training.smoke is not None
    initial = replace(first.checkpoints[0], updates=0, training_seconds=0)
    smoke = candidate(replace(first, checkpoints=(initial,)), end=0)
    record_candidate(trial_records, smoke, MEDIUM, (0,), config=training.smoke)
    smoke_state = state_of(read_all(trial_records, EXPERIMENT), EXPERIMENT, retained=())
    (heuristic,) = tla_trial_template.eval_jobs(smoke_state)
    assert heuristic.name == f"{PREFIX}-heuristic"
    assert len(schedule(heuristic, smoke_state).schedule()) == tla_control.DEALS

    full = replace(candidate(first), name=f"{smoke.name}-full")
    record_candidate(trial_records, full, MEDIUM, (400,))
    mixed_state = state_of(read_all(trial_records, EXPERIMENT), EXPERIMENT, retained=())
    jobs = tla_trial_template.eval_jobs(mixed_state)
    assert {c.run for job in jobs for c in job.checkpoints} == {full.name}


def test_final_update_families_schedule_the_last_save(trial_records: Path) -> None:
    control = cohort(COMPARISON).medium[0]
    run = candidate(control)
    first = run.checkpoints[-1]
    last = first.model_copy(
        update={
            "ordinal": first.ordinal + 1,
            "artifact": first.artifact.model_copy(
                update={
                    "uri": first.artifact.uri.replace("u400", "u400-last"),
                    "sha256": "2" * 64,
                }
            ),
        }
    )
    record_candidate(
        trial_records,
        replace(run, checkpoints=Checkpoints((first, last))),
        MEDIUM,
        (400,),
    )
    state = state_of(read_all(trial_records, EXPERIMENT), EXPERIMENT, retained=())
    assert tuple(c.key for c in state.run(run.name).checkpoints) == (
        first.key,
        last.key,
    )
    jobs = tla_trial_template.eval_jobs(state)
    heuristic, top_up = family_jobs(jobs, "heuristic")
    assert heuristic.name == f"{PREFIX}-heuristic"
    assert {call.checkpoint for call in schedule(heuristic, state).schedule()} == {
        first.key,
        last.key,
    }
    equal_updates = family_jobs(jobs, "equal-updates")
    anchors = family_jobs(jobs, "anchors")
    assert len(equal_updates) == 2 and len(anchors) == 1
    for job in [top_up, *equal_updates, *anchors]:
        assert {call.checkpoint for call in schedule(job, state).schedule()} == {
            last.key
        }

    (training,) = tla_trial_template.training_jobs()
    rows = tla_control.endpoint_results(
        state,
        training=training,
        preset=MEDIUM,
        version=COMPARISON,
        family="equal-updates",
        source=trial_records,
    )
    admitted = [row for row in rows if row.seed == control.seed]
    assert all(
        row.candidate is not None and row.candidate.key == last.key for row in admitted
    )
    assert {deal.match.key for row in admitted for deal in row.deals} == {
        call.match.key
        for job in equal_updates
        for call in schedule(job, state).schedule()
    }


def test_competing_roots_skip_the_seed_while_a_linked_continuation_plays(
    trial_records: Path,
) -> None:
    first, second = cohort(COMPARISON).medium
    primary = candidate(first)
    parent = candidate(second, end=200)
    record_candidate(trial_records, parent, MEDIUM, (200,))
    (stored,) = read_all(trial_records, EXPERIMENT)
    assert stored.file is not None
    child = candidate(second, job=f"{NAME}-continued")
    record_candidate(
        trial_records,
        child,
        MEDIUM,
        (400,),
        config=tla_trophy.preset_config(MEDIUM, tla_trial_template.Config, updates=500),
        continues=Continuation(
            parent=stored.file.source_key, clock="updates", value=200
        ),
    )
    record_candidate(trial_records, primary, MEDIUM, (400,))
    before = state_of(read_all(trial_records, EXPERIMENT), EXPERIMENT, retained=())
    original_jobs = tla_trial_template.eval_jobs(before)
    job = next(
        job
        for job in family_jobs(original_jobs, "equal-updates")
        if job.name.endswith("-u400")
    )
    primary_keys = {c.key for c in before.run(primary.name).checkpoints}
    original_match = next(
        called.match
        for called in schedule(job, before).schedule()
        if called.checkpoint in primary_keys
    )
    with evaluating(
        job.tournament.environment,
        experiment=EXPERIMENT,
        matches=[original_match],
        directory=trial_records,
        run="original-attempt-eval",
    ) as active:
        active.store(original_match, endpoint_deal_result((1, 1, 1, 1)))

    retry = replace(candidate(first, end=350), name=f"{primary.name}-retry")
    record_candidate(trial_records, retry, MEDIUM, (350,))
    after = state_of(read_all(trial_records, EXPERIMENT), EXPERIMENT, retained=())
    assert [(line.seed, line.name) for line in after.lines] == [
        (first.seed, primary.name),
        (first.seed, retry.name),
        (second.seed, parent.name),
    ]
    jobs = tla_trial_template.eval_jobs(after)
    assert {c.run for job in jobs for c in job.checkpoints} == {parent.name, child.name}
    continuation_keys = {
        c.key for run in after.runs if run.line == parent.name for c in run.checkpoints
    }
    assert all(
        called.checkpoint in continuation_keys
        for job in jobs
        for called in schedule(job, after).schedule()
    )
    delivery = tla_control.endpoint_deliveries(
        {original_match.key: original_match},
        experiment=EXPERIMENT,
        environment=job.tournament.environment,
        source=trial_records,
    )[original_match.key]
    assert (delivery.run, delivery.score) == ("original-attempt-eval", 1)

    (training,) = tla_trial_template.training_jobs()
    for family in ("equal-time", "equal-updates"):
        rows = tla_control.endpoint_results(
            after,
            training=training,
            preset=MEDIUM,
            version=COMPARISON,
            family=family,
            source=trial_records,
        )
        assert [(row.seed, row.control) for row in rows] == [
            (seed, control)
            for seed in (first.seed, second.seed)
            for control in (first, second)
        ]
        for row in rows[:2]:
            assert row.missing == "ambiguous-training-line"
            assert row.competing_lines == (primary.name, retry.name)
            assert (row.candidate, row.control_pin, row.deals, row.score) == (
                None,
                None,
                (),
                None,
            )
        for row in rows[2:]:
            assert row.missing is None
            assert row.candidate is not None
            assert row.candidate.line == parent.name
            assert row.candidate.key.endswith(
                f"/{child.name}/checkpoints/u400.safetensors"
            )
            assert row.scheduled == 4


@pytest.mark.parametrize(
    ("state", "missing"),
    [("finished", "no-comparable-time"), ("running", "training-in-progress")],
)
def test_endpoint_readout_keeps_seed_without_equal_time_endpoint(
    trial_records: Path, state: RunState, missing: tla_control.EndpointMissing
) -> None:
    first, second = cohort(COMPARISON).medium
    trial = trial_state(candidate(first), candidate(second, speed=10, state=state))
    (training,) = tla_trial_template.training_jobs()

    for family in ("equal-time", "equal-updates"):
        results = tla_control.endpoint_results(
            trial,
            training=training,
            preset=MEDIUM,
            version=COMPARISON,
            family=family,
            source=trial_records,
        )
        assert [row.seed for row in results] == [
            first.seed,
            first.seed,
            second.seed,
            second.seed,
        ]
        assert [row.control for row in results[2:]] == [first, second]
        for row in results:
            if family == "equal-time" and row.seed == second.seed:
                assert (row.candidate, row.missing, row.scheduled) == (None, missing, 0)
                assert row.control_pin is None
            else:
                assert row.candidate is not None
                assert row.control_pin == row.control.player(MEDIUM.updates)
                assert (row.missing, row.scheduled) == (None, 4)


def test_endpoint_readout_counts_complete_deals_after_same_target_continuation(
    trial_records: Path,
) -> None:
    control = cohort(COMPARISON).medium[0]
    (training,) = tla_trial_template.training_jobs()
    training = training.model_copy(update={"seeds": (control.seed,)})
    preset = MEDIUM
    parent = candidate(control, end=200, speed=30)
    record_candidate(trial_records, parent, preset, (100, 200))
    records = read_all(trial_records, EXPERIMENT)
    (stored,) = records
    assert stored.file is not None
    parent_state = state_of(records, EXPERIMENT, retained=())
    missing = tla_control.endpoint_results(
        parent_state,
        training=training,
        preset=preset,
        version=COMPARISON,
        family="equal-updates",
        source=trial_records,
    )
    assert [(row.seed, row.candidate, row.missing) for row in missing] == [
        (parent.seed, None, "no-final-update"),
        (parent.seed, None, "no-final-update"),
    ]
    missing_time = tla_control.endpoint_results(
        parent_state,
        training=training,
        preset=preset,
        version=COMPARISON,
        source=trial_records,
    )
    assert [(row.control_pin, row.missing) for row in missing_time] == [
        (None, "no-comparable-time"),
        (None, "no-comparable-time"),
    ]
    child = candidate(control, job=f"{NAME}-continued", speed=1.6)
    record_candidate(
        trial_records,
        child,
        preset,
        (300, 400),
        continues=Continuation(
            parent=stored.file.source_key, clock="updates", value=200
        ),
    )
    state = state_of(read_all(trial_records, EXPERIMENT), EXPERIMENT, retained=())
    jobs = tla_control.control_evaluations(
        state, training=training, preset=preset, version=COMPARISON
    )
    equal_time = family_jobs(jobs, "equal-time")
    filled = tla_control.endpoint_results(
        state,
        training=training,
        preset=preset,
        version=COMPARISON,
        family="equal-updates",
        source=trial_records,
    )
    assert [(row.seed, row.control) for row in filled] == [
        (row.seed, row.control) for row in missing
    ]
    for row in filled:
        assert (row.missing, row.scheduled) == (None, 4)
        assert row.control_pin == row.control.player(preset.updates)
        assert row.candidate is not None
        assert row.candidate.key.endswith(f"{child.name}/checkpoints/u400.safetensors")
    left, right = tla_control.endpoint_results(
        state,
        training=training,
        preset=preset,
        version=COMPARISON,
        source=trial_records,
    )
    assert [(row.seed, row.control) for row in (left, right)] == [
        (row.seed, row.control) for row in missing_time
    ]
    assert all(
        (pair.scheduled, pair.delivered, pair.complete, pair.score) == (4, 0, 0, None)
        for pair in (left, right)
    )
    for pair in (left, right):
        assert pair.control_pin == pair.control.player(250)
        assert pair.candidate is not None
        assert pair.candidate.key.endswith(f"{child.name}/checkpoints/u400.safetensors")
        assert pair.candidate.policy is not None
        assert pair.candidate.policy.seed == parent.seed
        exact_keys = {
            item.match.key
            for job in equal_time
            for item in schedule(job, state).schedule()
            if item.checkpoint == pair.candidate.key
            and item.match.players[1] == pair.control_pin
        }
        assert {deal.match.key for deal in pair.deals} == exact_keys

    loss = left.deals[0].match
    partial = right.deals[0].match
    for name, match, result in (
        ("original-cpu", loss, endpoint_deal_result((0, 0, 0, 0))),
        ("continued-cpu", partial, endpoint_deal_result((1, 1, 1, None))),
    ):
        with evaluating(
            left.environment,
            experiment=EXPERIMENT,
            matches=[match],
            directory=trial_records,
            run=name,
        ) as active:
            active.store(match, result)

    first, second = tla_control.endpoint_results(
        state,
        training=training,
        preset=preset,
        version=COMPARISON,
        source=trial_records,
    )
    assert (first.scheduled, first.delivered, first.complete, first.score) == (
        4,
        1,
        1,
        0,
    )
    assert (second.scheduled, second.delivered, second.complete, second.score) == (
        4,
        1,
        0,
        None,
    )
    assert first.deals[0].execution == {"backend": "torch", "device": "cpu"}
    assert second.deals[0] == tla_control.EndpointDeal(
        partial, "continued-cpu", None, None
    )
    assert second.deals[1].run is None
    with statsdb(EXPERIMENT, trial_records) as db:
        assert db.execute(
            "select valid, score, failure from plays where match = ? and game = 3 and seat = 0",
            [partial.key],
        ).fetchone() == (False, None, "timeout")

    with evaluating(
        second.environment,
        experiment=EXPERIMENT,
        matches=[second.deals[0].match],
        directory=trial_records,
        run="recovered-cpu",
    ) as recovery:
        recovery.store(partial, endpoint_deal_result((1, 1, 0, 0)))
    _, recovered = tla_control.endpoint_results(
        state,
        training=training,
        preset=preset,
        version=COMPARISON,
        source=trial_records,
    )
    assert (recovered.delivered, recovered.complete, recovered.score) == (1, 1, 0.5)
    assert recovered.deals[0].run == "recovered-cpu"
    assert recovered.deals[0].match.key == partial.key


def test_endpoint_readout_uses_deliveries_from_each_target_and_tournament(
    trial_records: Path,
) -> None:
    control = cohort(COMPARISON).medium[0]
    state = trial_state(candidate(control))
    (training,) = tla_trial_template.training_jobs()
    jobs = tla_control.control_evaluations(
        state, training=trial_training(), preset=MEDIUM, version=COMPARISON
    )
    aligned = next(
        job
        for job in family_jobs(jobs, "equal-updates")
        if job.name.endswith(f"{control.run}-u400")
    )
    assert isinstance(aligned.tournament, Benchmark)
    first, second, third, fourth = (
        item.match for item in schedule(aligned, state).schedule()
    )
    environment = aligned.tournament.environment
    with evaluating(
        environment,
        experiment=EXPERIMENT,
        matches=[first, second],
        directory=trial_records,
        run="a-local-cpu",
    ) as active:
        active.store(first, endpoint_deal_result((0, 0.5, 0.5, 1)))
        active.store(second, endpoint_deal_result((0, 0, 0, 0)))

    with evaluating(
        aligned.tournament,
        experiment=EXPERIMENT,
        matches=[second, third],
        checkpoints=tuple(c.ref for c in aligned.checkpoints),
        lines=state.lines,
        directory=trial_records,
        run=aligned.name,
    ) as active:
        active.store(second, endpoint_deal_result((1, 1, 1, 1), device="cuda"))
        active.store(third, endpoint_deal_result((1, 1, 1, 0), device="cuda"))

    with evaluating(
        environment.model_copy(update={"files": "b" * 64}),
        experiment=EXPERIMENT,
        matches=[fourth],
        directory=trial_records,
        run="other-environment",
    ) as active:
        active.store(fourth, endpoint_deal_result((1, 1, 1, 1), device="cuda"))

    for family in ("equal-time", "equal-updates"):
        results = tla_control.endpoint_results(
            state,
            training=training,
            preset=MEDIUM,
            version=COMPARISON,
            family=family,
            source=trial_records,
        )
        pair = next(pair for pair in results if pair.control_pin == first.players[1])
        assert (pair.scheduled, pair.delivered, pair.complete) == (4, 3, 3)
        assert pair.score == pytest.approx(0.75)
        deliveries = {deal.match.key: deal for deal in pair.deals}
        assert deliveries[first.key].execution == {"backend": "torch", "device": "cpu"}
        for match in (second, third):
            assert deliveries[match.key].run == aligned.name
            assert deliveries[match.key].execution == {
                "backend": "torch",
                "device": "cuda",
            }
        assert deliveries[fourth.key].run is None


def store_results(
    directory: Path, state: ExperimentState, jobs: list[EvalJob]
) -> Counter[tuple[str, int, str]]:
    coverage: Counter[tuple[str, int, str]] = Counter()
    stored: set[tuple[str, str]] = set()
    for job in jobs:
        assert isinstance(job.tournament, Benchmark)
        checkpoints = {c.key: c for c in job.checkpoints}
        scheduled = tuple(schedule(job, state).schedule())
        assert len(scheduled) == len(job.checkpoints) * len(job.tournament.seatings)
        matches = []
        for called in scheduled:
            match = called.match
            learner = match.players[0]
            assert isinstance(learner, CheckpointPlayer)
            checkpoint = checkpoints[learner.checkpoint.key]
            # The page credits every schedule that can read this result.
            coverage[checkpoint.run, checkpoint.ordinal, job.name] += 1
            key = (job.tournament.environment.identity, match.key)
            if key not in stored:
                stored.add(key)
                matches.append(match)
        if not matches:
            continue
        with evaluating(
            job.tournament,
            experiment=state.experiment,
            checkpoints=tuple(c.ref for c in job.checkpoints),
            lines=state.lines,
            matches=matches,
            directory=directory,
            run=job.name,
        ) as active:
            for match in active.matches:
                opponent = match.players[1]
                value = 0.6 if "@40902-" in opponent.name else 0.8
                active.store(
                    match,
                    {
                        "plays": [
                            {"seat": 0, "score": value},
                            {"seat": 1, "score": 1 - value},
                        ]
                    },
                )
    return coverage


def trial_page(
    directory: Path,
    coverage: Counter[tuple[str, int, str]],
    *,
    preset: Preset = MEDIUM,
) -> Page:
    page = build(
        directory,
        Experiment(
            name=EXPERIMENT,
            eval=tla_trial_template.eval_jobs,
            file=Path(tla_trial_template.__file__),
            report=tla_trial_template.report,
        ),
    )
    selected = cohort(tla_trial_template.COMPARISON)
    external_overlays = {
        f"A Curve panel names tournament {evaluation.tournament!r}, which nothing holds."
        for run in selected.controls(preset)
        for evaluation in run.heuristic_evaluations
        if evaluation.version == HEURISTIC_VERSION
    }
    assert set(page.notes) <= external_overlays
    assert {
        (entry.run, entry.ordinal, entry.tournament): entry.played
        for entry in page.coverage
    } == coverage
    assert all(not entry.unplayed and not entry.failed for entry in page.coverage)

    return page


def test_medium_report_keeps_played_comparisons_when_fresh_large_starts(
    trial_records: Path,
) -> None:
    selected = cohort(tla_trial_template.COMPARISON)
    first, second = selected.medium
    record_candidate(trial_records, candidate(first), MEDIUM, (100, 200, 300, 400))
    record_candidate(
        trial_records, candidate(second, speed=1.5), MEDIUM, (100, 200, 300, 400)
    )
    before = state_of(read_all(trial_records, EXPERIMENT), EXPERIMENT, retained=())
    jobs = tla_trial_template.eval_jobs(before)
    coverage = store_results(trial_records, before, jobs)

    large = candidate(selected.large[0], end=200, job=LARGE_NAME)
    record_candidate(trial_records, large, LARGE, (100, 200))
    after = state_of(read_all(trial_records, EXPERIMENT), EXPERIMENT, retained=())
    assert tla_trial_template.eval_jobs(after) == jobs
    large_jobs = tla_control.control_evaluations(
        after,
        training=trial_training(LARGE, name=LARGE_NAME),
        preset=LARGE,
        version=selected.version,
    )
    assert {c.run for job in large_jobs for c in job.checkpoints} == {large.name}
    trial_page(trial_records, coverage)


@pytest.mark.parametrize("select_other_source", [False, True])
def test_heuristic_context_draws_extra_seed_and_names_colliding_source(
    trial_records: Path, monkeypatch: pytest.MonkeyPatch, select_other_source: bool
) -> None:
    selected = cohort(COMPARISON)
    first, second = selected.medium
    tournament = first.heuristic_evaluations[0].tournament
    source_job = first.run.split("@", 1)[0]
    other_experiment = "other-screen"
    other_seed = 40904

    def store_context(experiment: str, seeds: tuple[int, ...]) -> None:
        for seed in seeds:
            run = candidate(first, seed=seed, job=source_job, experiment=experiment)
            record_candidate(trial_records, run, MEDIUM, (100,))
        state = state_of(read_all(trial_records, experiment), experiment, retained=())
        jobs = tla_control.control_evaluations(
            state,
            training=trial_training(name=source_job, seeds=seeds),
            preset=MEDIUM,
            version=COMPARISON,
        )
        (job,) = family_jobs(
            jobs, "heuristic", prefix=f"{COMPARISON}-medium-{source_job}"
        )
        assert isinstance(job.tournament, Benchmark)
        job = job.model_copy(
            update={
                "name": tournament,
                "tournament": job.tournament.model_copy(update={"name": tournament}),
            }
        )
        store_results(trial_records, state, [job])

    store_context(first.experiment, (first.seed, second.seed, 40903))
    store_context(other_experiment, (other_seed,))
    controls = selected.medium
    if select_other_source:
        other = replace(
            second,
            experiment=other_experiment,
            run=f"{source_job}@{other_seed}",
            seed=other_seed,
            heuristic_tournaments=register_heuristic_tournaments(
                monkeypatch,
                HeuristicEvaluation(
                    other_experiment,
                    tournament,
                    HEURISTIC_VERSION,
                    "tf32",
                    job=source_job,
                ),
            ),
        )
        controls = (first, other)
        selected = replace(selected, medium=controls)
        monkeypatch.setitem(tla_trophy_cohort.COHORTS, COMPARISON, selected)
    record_candidate(trial_records, candidate(first), MEDIUM, (100, 400))
    state = state_of(read_all(trial_records, EXPERIMENT), EXPERIMENT, retained=())
    jobs = tla_trial_template.eval_jobs(state)
    for family in ("equal-updates", "equal-time"):
        assert {
            called.match.players[1].key
            for job in family_jobs(jobs, family)
            for called in schedule(job, state).schedule()
        } == {run.player(update).key for run in controls for update in (100, 400)}
    page = trial_page(trial_records, store_results(trial_records, state, jobs))

    title = page.report.evals[0].title
    assert "source-tournament context, all scored seeds" in title
    assert "(float32 candidate, bf16 archive)" in title
    assert "tf32" not in title
    assert (
        f"duplicate tournament names omit {other_experiment}/{tournament}" in title
    ) == (select_other_source)
    if select_other_source:
        assert page.report.include[1] == Include(
            experiment=other_experiment, jobs=(source_job,)
        )
    selection = page.panel_selections[0].selection
    assert selection is not None
    (heuristic,) = (
        i for i, player in enumerate(page.players) if player.name == "heuristic"
    )
    assert {
        (
            page.players[cell.subject].line,
            page.players[cell.subject].at["updates"],
        ): cell.value
        for cell in page.cells
        if cell.selection == selection
        and cell.opponent == heuristic
        and cell.commit is None
        and not cell.split
        and not cell.fixed
    } == pytest.approx(
        {
            (f"{NAME}@{first.seed}", 100): 0.8,
            (f"{NAME}@{first.seed}", 400): 0.8,
            (first.run, 100): 0.8,
            (second.run, 100): 0.8,
            (f"{source_job}@40903", 100): 0.8,
        }
    )


def test_archive_only_source_includes_its_scored_job(
    trial_records: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selected = cohort(COMPARISON)
    first, second = selected.medium
    archive_experiment = "old-screen"
    archive_job = "scored"
    tournament = "held-out-round"
    scored = candidate(first, job=archive_job, experiment=archive_experiment)
    unrelated = candidate(first, job="unrelated", experiment=archive_experiment)
    with monkeypatch.context() as launch:
        for run in (scored, unrelated):
            launch.setenv("ETUDE_JOB_NAME", run.launch)
            record_candidate(trial_records, run, MEDIUM, (100,))
    archive_state = state_of(
        read_all(trial_records, archive_experiment), archive_experiment, retained=()
    )
    (job,) = family_jobs(
        tla_control.control_evaluations(
            archive_state,
            training=trial_training(name=archive_job),
            preset=MEDIUM,
            version=COMPARISON,
        ),
        "heuristic",
        prefix=f"{COMPARISON}-medium-{archive_job}",
    )
    assert isinstance(job.tournament, Benchmark)
    archived = job.model_copy(
        update={
            "name": tournament,
            "tournament": job.tournament.model_copy(update={"name": tournament}),
        }
    )
    coverage = store_results(trial_records, archive_state, [archived])
    first = replace(
        first,
        heuristic_tournaments=register_heuristic_tournaments(
            monkeypatch,
            HeuristicEvaluation(
                archive_experiment,
                tournament,
                HEURISTIC_VERSION,
                "float32",
                job=archive_job,
            ),
        ),
    )
    monkeypatch.setitem(
        tla_trophy_cohort.COHORTS, COMPARISON, replace(selected, medium=(first, second))
    )
    trial = candidate(first)
    record_candidate(trial_records, trial, MEDIUM, (100, 400))
    state = state_of(read_all(trial_records, EXPERIMENT), EXPERIMENT, retained=())
    coverage.update(
        store_results(trial_records, state, tla_trial_template.eval_jobs(state))
    )
    page = trial_page(trial_records, coverage)

    assert {run.name for run in page.training.runs} == {trial.name, scored.name}
    assert (
        Include(
            experiment=archive_experiment,
            jobs=(archive_job,),
            tournaments=(tournament,),
        )
        in page.report.include
    )
    selection = page.panel_selections[0].selection
    assert selection is not None
    (heuristic,) = (
        i for i, player in enumerate(page.players) if player.name == "heuristic"
    )
    assert {
        (
            page.players[cell.subject].line,
            page.players[cell.subject].at["updates"],
        ): cell.value
        for cell in page.cells
        if cell.selection == selection
        and cell.opponent == heuristic
        and cell.commit is None
        and not cell.split
        and not cell.fixed
    } == pytest.approx(
        {(trial.line, 100): 0.8, (trial.line, 400): 0.8, (scored.line, 100): 0.8}
    )


def test_candidate_heuristic_tournaments_name_colliding_control_archive(
    trial_records: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selected = cohort(COMPARISON)
    first, second = selected.medium
    source_job = first.run.split("@", 1)[0]
    archived_run = candidate(first, job=source_job, experiment=first.experiment)
    record_candidate(trial_records, archived_run, MEDIUM, (100, 400))
    archived = state_of(
        read_all(trial_records, first.experiment), first.experiment, retained=()
    )
    archived_jobs = family_jobs(
        tla_control.control_evaluations(
            archived,
            training=trial_training(name=source_job),
            preset=MEDIUM,
            version=COMPARISON,
        ),
        "heuristic",
        prefix=f"{COMPARISON}-medium-{source_job}",
    )
    names = tuple(job.name.replace(source_job, NAME) for job in archived_jobs)
    assert names == (f"{PREFIX}-heuristic", f"{PREFIX}-heuristic-endpoint")
    for job, name in zip(archived_jobs, names, strict=True):
        assert isinstance(job.tournament, Benchmark)
        store_results(
            trial_records,
            archived,
            [
                job.model_copy(
                    update={
                        "name": name,
                        "tournament": job.tournament.model_copy(update={"name": name}),
                    }
                )
            ],
        )
    first = replace(
        first,
        heuristic_tournaments=register_heuristic_tournaments(
            monkeypatch,
            *(
                HeuristicEvaluation(
                    first.experiment, name, HEURISTIC_VERSION, "bf16", job=source_job
                )
                for name in names
            ),
        ),
    )
    second = replace(second, heuristic_tournaments=())
    monkeypatch.setitem(
        tla_trophy_cohort.COHORTS, COMPARISON, replace(selected, medium=(first, second))
    )

    run = candidate(first)
    record_candidate(trial_records, run, MEDIUM, (100, 400))
    state = state_of(read_all(trial_records, EXPERIMENT), EXPERIMENT, retained=())
    jobs = tla_trial_template.eval_jobs(state)
    for family in ("equal-updates", "equal-time"):
        assert {
            called.match.players[1].key
            for job in family_jobs(jobs, family)
            for called in schedule(job, state).schedule()
        } == {
            control.player(update).key
            for control in (first, second)
            for update in (100, 400)
        }
    page = trial_page(trial_records, store_results(trial_records, state, jobs))

    assert all(not included.tournaments for included in page.report.include)
    title = page.report.evals[0].title
    assert "source-tournament context" not in title
    assert " candidate, " not in title
    for name in names:
        assert f"{first.experiment}/{name}" in title
    selection = page.panel_selections[0].selection
    assert selection is not None
    assert {
        (page.players[cell.subject].line, page.players[cell.subject].at["updates"])
        for cell in page.cells
        if cell.selection == selection
        and cell.commit is None
        and not cell.split
        and not cell.fixed
    } == {(run.name, 100), (run.name, 400)}


@pytest.mark.parametrize("preset", [MEDIUM, LARGE], ids=["medium", "large"])
def test_page_pools_paired_controls_and_places_only_candidates(
    trial_records: Path,
    monkeypatch: pytest.MonkeyPatch,
    preset: Preset,
) -> None:
    directory = trial_records
    monkeypatch.setattr(tla_trial_template, "PRESET", preset)

    selected = cohort(tla_trial_template.COMPARISON)
    controls = selected.controls(preset)
    first_update = 2 * preset.checkpoint_every
    for index, control in enumerate(controls):
        run = candidate(control, end=preset.updates, speed=2.0 if index == 1 else 1.0)
        record_candidate(
            directory, run, preset, (first_update, 2 * first_update, preset.updates)
        )

    state = state_of(read_all(directory, EXPERIMENT), EXPERIMENT, retained=())
    runs = state.runs
    jobs = tla_trial_template.eval_jobs(state)
    assert jobs
    if preset == MEDIUM:
        prefix = f"{selected.version}-{preset.name}-{NAME}"
        assert any(
            {record.at["updates"] for record in job.checkpoints} == {100, 200}
            for job in family_jobs(jobs, "equal-time", prefix=prefix)
        )
    checkpoints = {c.key: c for run in runs for c in run.checkpoints}
    expected_coverage = store_results(directory, state, jobs)
    if preset == LARGE:
        stored = stored_runs(EXPERIMENT, directory=directory).tournaments
        assert any("-equal-time-" in name for name in stored)
        assert not any("-equal-updates-" in name for name in stored)

    page = trial_page(directory, expected_coverage, preset=preset)
    assert page.report.evals[2].title == (
        "Score at equal active training time (only under matching training conditions)"
    )
    # The compiler offers each tournament and its family tag, the fixed
    # deal names, and a handful of panel unions and global choices.
    assert len(page.selections) <= 2 * len(jobs) + 2 * tla_control.ENDPOINT_DEALS + 5
    assert {
        (player.run, player.ordinal) for player in page.players if player.placed
    } == {(checkpoint.run, checkpoint.ordinal) for checkpoint in checkpoints.values()}
    for panel_index in (1, 2):
        selection = page.panel_selections[panel_index].selection
        assert selection is not None and page.drawn[selection].seated
        points = {
            (point.line, point.at["updates"]): point.value
            for point in page.points
            if point.selection == selection and point.commit is None and not point.split
        }
        expected = {
            (run.line, checkpoint.at["updates"]): 0.7 if preset == MEDIUM else 0.6
            for run in runs
            for checkpoint in run.checkpoints
        }
        assert points == pytest.approx(expected)

    anchor_selection = page.panel_selections[3].selection
    assert anchor_selection is not None and not page.drawn[anchor_selection].seated
    anchor = next(
        index
        for index, player in enumerate(page.players)
        if player.name == selected.anchors[0].name
    )
    assert not page.players[anchor].placed
    assert {
        (
            page.players[cell.subject].line,
            page.players[cell.subject].at["updates"],
        ): cell.value
        for cell in page.cells
        if cell.selection == anchor_selection
        and cell.opponent == anchor
        and cell.commit is None
        and not cell.split
        and not cell.fixed
    } == pytest.approx({(run.line, preset.updates): 0.6 for run in runs})


def test_empty_trial_and_unsupported_declarations() -> None:
    state = trial_state()
    assert (
        tla_control.control_evaluations(
            state, training=trial_training(), preset=MEDIUM, version=COMPARISON
        )
        == []
    )
    with pytest.raises(ValueError, match="small has no controls"):
        tla_control.control_evaluations(
            state, training=trial_training(SMALL), preset=SMALL, version=COMPARISON
        )
    with pytest.raises(ValueError, match="small has no controls"):
        tla_control.control_report(NAME, SMALL, version=COMPARISON)
    with pytest.raises(ValueError, match="tla-v0"):
        tla_control.control_evaluations(
            state, training=trial_training(), preset=MEDIUM, version="tla-v0"
        )
