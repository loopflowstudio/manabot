"""Manabot's experiment files are what `etude launch`, `etude train` and `etude report` read.

Each kept file reads through Etude's declaration reader into one addressed run
per job and seed, and its declarations return typed jobs that lower to plain
ones: `training_jobs` only `TrainingJob`s, `eval_jobs(state)` only `EvalJob`s.
`NOT_YET_RUNNABLE` lists the files checked in ahead of the Etude support they
need; move one out of it, into the checks below, when it runs.
"""

import ast
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from decimal import Decimal
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace

from etude.checkpoints import CheckpointRecord
from etude.errors import EtudeError
from etude.eval.records import (
    TOURNAMENT_FILE,
    Benchmark,
    CheckpointPlayer,
    Code,
    Environment,
    Match,
    Tournament,
    TournamentRun,
)
from etude.eval.tournament import evaluating
from etude.jobs import (
    Checkpoints,
    EvalJob,
    ExperimentState,
    OutMember,
    TrainingJob,
    TrainingRunSummary,
    checkpoint_inputs,
    evaluation_group,
)
from etude.reconciler.declarations import asked, read_experiment, read_training_jobs
from etude.records import ArtifactRef, Continuation, RunRecord, SourceKey
from etude.report import Curve, Matches, Ranking, Series
from etude.train.read import RunData
import pytest

from experiments import (
    batched_baseline,
    belief,
    collection_overlap,
    credit_assignment_forks as forks,
    cross_set_deck_belief,
    curriculum_2x2,
    elemental,
    fdn_vs_fdn_tla,
    four_set_curriculum,
    fra_vow_curriculum,
    gpu_packing_bench,
    llm_claude,
    mana_taps,
    opponent_memory,
    seat_comparison,
    tla_aligned_bf16,
    tla_compile,
    tla_fdn_epoch_bracket,
    tla_frontier,
    tla_frontier_snapshots,
    tla_learning_utilization,
    tla_nested_curriculum,
    tla_scene_parity,
    tla_scene_program_compile,
    tla_scene_stabilized as stabilized,
    tla_trial_template,
    tla_trophies,
    tla_trophies_colab,
    tla_trophies_floor,
    tla_trophies_kickstart,
    tla_turn_lambda,
)
from experiments.elemental_grid import DECKS
from experiments.elemental_long import heuristic_games, pair_design, rated_updates
from manabot.eval import tla_trophy_deals
from manabot.eval.agents import NativeHeuristic, code_seat
from manabot.eval.card_metrics import CARD_ROLLUPS
from manabot.eval.timing_drift import TimingDeal, play as play_timing_drift
from manabot.policy.cast_timing import CAST_TIMING_BUCKETS
from manabot.sim.heuristic import HEURISTIC_VERSION
from manabot.sim.registration import EvalPrecision
from manabot.training.deck_schedule import active_group_weights, active_stage

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "experiments"
FRONTIER_JOBS = {"tla-frontier-c5fba4-w64": 1, "tla-frontier-c5fba4-w160l8": 1}
# Each file, the flags its declaration needs, and its runs per job.
DECLARED: list[tuple[ModuleType, tuple[str, ...], dict[str, int]]] = [
    (batched_baseline, (), {"batched_baseline": 1}),
    (curriculum_2x2, (), {arm: 2 for arm in curriculum_2x2.ARMS}),
    (
        cross_set_deck_belief,
        (),
        {
            "e0-tla-s0": 1,
            "e0-tla-s1": 1,
            "e0-tla-s2": 1,
            "e0-tla-s3": 1,
            "e0-fdn-s0": 1,
            "e0-fdn-s1": 1,
            "e0-vow-s0": 1,
            "e0-vow-s1": 1,
            "e0-fra-s0": 1,
            "e0-fra-s1": 1,
        },
    ),
    (
        collection_overlap,
        (),
        {
            "w160l8-fresh-complete": 1,
            "w160l8-fresh-exact": 1,
            "w384l8-complete": 1,
            "w384l8-exact": 1,
        },
    ),
    (
        elemental,
        ("--revision", "HEAD", "--updates", "2", "--hours", "1", "--usd-per-run", "1"),
        {"elemental": 1},
    ),
    (fdn_vs_fdn_tla, (), {"fdn-only": 1, "fdn-tla": 1}),
    (
        four_set_curriculum,
        (),
        {"joint-4set": 2, "uniform-expanding": 2, "asymmetric-75-25": 2},
    ),
    (fra_vow_curriculum, (), {"fra-vow": 1, "curriculum-s1-fdn": 1}),
    (
        tla_fdn_epoch_bracket,
        (),
        {
            "ep1-lr1": 1,
            "ep2-lr1": 1,
            "ep4-lr1": 1,
            "ep1-lr4": 1,
            "ep2-lr3": 1,
            "ep4-lr3": 1,
        },
    ),
    (
        forks,
        (),
        {forks.PARENT_JOB: 1}
        if forks.PARENT_LEARNER is None
        else dict.fromkeys(
            (
                "w160-control-a",
                "w160-control-b",
                "w160-round-raw",
                "w160-round-fixed",
                "w160-round-000",
                "w160-round-010",
                "w160-strat",
                "w160-v095",
                "w160-segment-070",
            ),
            1,
        ),
    ),
    (
        gpu_packing_bench,
        (),
        {
            "runpod-l4": 1,
            "runpod-l40s": 1,
            "runpod-a100": 1,
            "runpod-pro6000": 1,
        },
    ),
    (
        seat_comparison,
        ("--revision", "HEAD"),
        {"seat-comparison-one": 4, "seat-comparison-both": 4},
    ),
    (
        tla_aligned_bf16,
        (),
        {
            **{name: 1 for name in tla_aligned_bf16.BENCH_ARMS},
            **{name: 2 for name in tla_aligned_bf16.SCREEN_ARMS},
        },
    ),
    (
        tla_compile,
        (),
        {"solo-timing": 1, "v3-parity-rerun": 1, "integrated-scale": 1},
    ),
    (tla_frontier, ("--revision", "HEAD"), FRONTIER_JOBS),
    (tla_scene_parity, (), {"scene-smoke": 1, "scene-medium": 2}),
    (
        tla_scene_program_compile,
        (),
        {"program-compile": 2, "program-compile-l40s": 1, "replay-blackwell": 1},
    ),
    (
        tla_frontier_snapshots,
        (),
        {"plr-vine-rloo": 2, "warm-h20": 1, "warm-h60": 1, "warm-full": 1},
    ),
    (
        tla_learning_utilization,
        (),
        {"control": 2, "keep-50": 2, "keep-all": 2, "epochs-2": 2},
    ),
    (tla_trophies, (), {"trophy-w64-raw": 3}),
    (
        tla_nested_curriculum,
        (),
        {"flat-full": 2, "jace-nested-pool": 2, "color-pair-ramp": 2},
    ),
    (tla_trophies_colab, (), {"w64": 1, "w160l8": 1}),
    (
        tla_trophies_floor,
        (),
        {
            "control": 3,
            "floor-0.002": 3,
            "floor-0.01": 3,
            "pullback-0": 1,
            "pullback-0.01": 1,
            "tau-x2": 2,
            "tau-x4": 2,
            "tau-x2-floor-0.002": 2,
        },
    ),
    (
        tla_trophies_kickstart,
        (),
        {
            "w64-ks-0.2-f200": 2,
            "w64-ks-0.5-f200": 2,
            "w160l8-fresh": 1,
            "w160l8-ks-0.2-f200": 1,
        },
    ),
    (tla_trial_template, (), {"epochs-2": 2}),
    (
        tla_turn_lambda,
        (),
        dict.fromkeys(
            (
                "control",
                "decision-085",
                "policy-030",
                "policy-050",
                "policy-070",
                "policy-085",
                "value-050",
                "value-070",
                "value-085",
                "both-030-050",
                "both-050-080",
                "both-070-085",
            ),
            1,
        ),
    ),
    (mana_taps, (), {"mana-taps-w64-off": 3, "mana-taps-w64-usable": 3}),
]


# Eval-only files Etude cannot run yet (EXP-70): a served or hosted player and
# what its job needs (a secret, an API dollar limit, a server for the job's
# lifetime, a per-game time limit). They are found as experiments and declare
# `eval_jobs`; only Claude's declaration is read below, since Qwen's imports
# need the `llm` extra.
NOT_YET_RUNNABLE = {"llm_claude", "llm_qwen"}


def _name(module: ModuleType) -> str:
    return module.__name__.rsplit(".", 1)[-1]


def defined_functions(path: Path) -> set[str]:
    return {
        item.name
        for item in ast.parse(path.read_bytes(), filename=str(path)).body
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def experiment_files(directory: Path) -> list[Path]:
    hooks = {"training_jobs", "eval_jobs", "report"}
    return [
        path
        for path in sorted(directory.glob("*.py"))
        if not path.name.startswith("_") and defined_functions(path) & hooks
    ]


def test_current_experiment_files_match_inventory() -> None:
    found = {path.stem for path in experiment_files(EXPERIMENTS)}
    assert found - NOT_YET_RUNNABLE == {
        "batched_baseline",
        "belief",
        "collection_overlap",
        "credit_assignment_forks",
        "cross_set_deck_belief",
        "curriculum_2x2",
        "elemental",
        "etude_execution",
        "fdn_vs_fdn_tla",
        "forge_champion_search_eval",
        "forge_external_eval_pilot",
        "four_set_curriculum",
        "fra_vow_curriculum",
        "gpu_packing_bench",
        "jace_vs_manabot_search",
        "mana_taps",
        "native_heuristic_v5",
        "opponent_memory",
        "search_auto_mana",
        "search_beta_and_heuristic",
        "search_exit",
        "search_filtering",
        "search_ladder",
        "search_sweep",
        "search_tree_architecture",
        "search_u1868_meta",
        "search_world_sampling",
        "seat_comparison",
        "state_reinjection",
        "tla_aligned_bf16",
        "tla_compile",
        "tla_fdn_epoch_bracket",
        "tla_frontier",
        "tla_frontier_snapshots",
        "tla_learning_utilization",
        "tla_nested_curriculum",
        "tla_scene_encoder_2x2",
        "tla_scene_l4_parity",
        "tla_scene_object_stats",
        "tla_scene_parity",
        "tla_scene_program_compile",
        "tla_scene_scale",
        "tla_scene_stabilized",
        "tla_scene_throughput",
        "tla_teacher_actor_rows",
        "tla_trophies",
        "tla_trophies_colab",
        "tla_trophies_floor",
        "tla_trophies_kickstart",
        "tla_trial_template",
        "tla_turn_lambda",
    }
    assert NOT_YET_RUNNABLE <= found


def test_search_auto_mana_lowers_paired_waves(monkeypatch: pytest.MonkeyPatch) -> None:
    from experiments.search_auto_mana import WAVES

    file = EXPERIMENTS / "search_auto_mana.py"
    declared = read_experiment(file)
    state = ExperimentState(experiment=file.stem)
    caps = Decimal("0")
    monkeypatch.setenv("MANABOT_AUTO_MANA_HORIZON", "full-turn-cycle")
    for wave, shards, deals in zip(WAVES, (6, 3, 3, 6), (64, 16, 16, 32), strict=True):
        monkeypatch.setenv("MANABOT_AUTO_MANA_WAVE", wave)
        jobs = asked(declared.eval, state)
        assert len(jobs) == shards
        assert len({job.name for job in jobs}) == shards
        assert all(job.workers == 1 and job.max_hours is None for job in jobs)
        assert all(len(job.tournament.seatings) == deals for job in jobs)
        caps += sum(job.max_usd for job in jobs)
        head_to_head = []
        screen_horizons = set()
        for job in jobs:
            tournament = job.tournament
            first, second = tournament.seatings[0].players
            closed = wave == "live-parity"
            assert tournament.environment.config["decklists"] == (
                "closed" if closed else "open"
            )
            if not isinstance(second, CheckpointPlayer):
                assert second.config["version"] == HEURISTIC_VERSION
                if wave == "confirm" and first.config["algorithm"] == "flat_mirror":
                    assert first.config["params"]["rollout_mana_payment"] == "auto"
                continue
            assert first.checkpoint == second.checkpoint
            if closed:
                assert first.config == {"mana_payment": "auto"}
                assert second.config == {"mana_payment": "manual"}
                continue
            if second.config["algorithm"] == "raw":
                assert wave.startswith("search-")
                params = first.config["params"]
                assert params["rollout_mana_payment"] == "auto"
                assert params["gate"] == "no_mana_payment"
                assert params["worlds"] == 32
                assert params["beta"] == 0.05
                screen_horizons.add((params["depth"], params.get("turns")))
                continue
            a, b = dict(first.config["params"]), dict(second.config["params"])
            assert a.pop("rollout_mana_payment") == "auto"
            assert b.pop("rollout_mana_payment") == "manual"
            assert a == b
            assert a["gate"] == "no_mana_payment"
            assert a["worlds"] == 32
            assert a["beta"] == 0.05
            head_to_head.append(a)
        if wave.startswith("search-"):
            assert not head_to_head
            assert screen_horizons == {(12, None), (48, 1), (64, 2)}
        elif wave == "confirm":
            assert len(head_to_head) == 2
            assert all(
                params["turns"] == 2 and params["depth"] == 64
                for params in head_to_head
            )
    assert caps == Decimal("9.90")


def test_search_auto_mana_readout_pairs_only_complete_shared_deals() -> None:
    from experiments.search_auto_mana import HeldComparison, LiveWork, summarize
    from manabot.eval.search_benchmark import DealResult

    trial = HeldComparison(
        "fdn",
        "live",
        "auto-vs-native-v4",
        "trial/",
        "test-environment",
        (DealResult(1, score=1.0), DealResult(2, score=1.0), DealResult(3)),
        LiveWork({1: 100.0, 2: 10.0}, 8, 2.0),
    )
    control = HeldComparison(
        "fdn",
        "live",
        "manual-vs-native-v4",
        "control/",
        "test-environment",
        (DealResult(1, score=0.5), DealResult(2), DealResult(3, score=0.0)),
        LiveWork({1: 120.0, 3: 90.0}, 8, 4.0),
    )
    text = summarize((trial, control))
    assert "paired auto − manual · +50.0% [+50.0%, +50.0%], 1/3 deals" in text
    assert "paired decisions/game · -20.0 [-20.0, -20.0]" in text
    assert "4.00 games/s (8 timed games)" in text
    with pytest.raises(ValueError, match="paired arms disagree"):
        summarize((trial, replace(control, environment="other revision")))
    pooled = summarize((trial, replace(control, population="tla", label=trial.label)))
    assert "Per-worker pooled · 80.0 " in pooled
    assert "2.67 games/s (16 timed games)" in pooled


def test_search_auto_mana_screen_pairs_held_manual_baseline_by_deal() -> None:
    from experiments.search_auto_mana import HeldComparison, summarize
    from manabot.eval.search_benchmark import DealResult

    trial = HeldComparison(
        "tla",
        "screen",
        "depth12-auto-vs-raw",
        "trial/",
        "gated-auto",
        (DealResult(1, score=1.0, pools=(0, 1)),),
    )
    baseline = replace(
        trial,
        label="depth12-manual-vs-raw",
        path="baseline/",
        environment="historical-manual",
        deals=(DealResult(1, score=0.5, pools=(0, 1)),),
        historical=True,
    )
    text = summarize((trial, baseline))
    assert "earlier ungated manual revision" in text
    assert "TLA paired auto − manual · +50.0%" in text
    with pytest.raises(ValueError, match="paired arms disagree"):
        summarize((trial, replace(baseline, deals=(DealResult(1, pools=(2, 3)),))))

    confirmation = replace(trial, panel="confirm", label="depth12-auto-vs-native-v4")
    raw = replace(
        baseline,
        panel="confirm",
        label="depth12-raw-vs-native-v4",
        environment=confirmation.environment,
        historical=False,
    )
    assert "TLA paired auto − raw · +50.0%" in summarize((confirmation, raw))


def test_search_auto_mana_confirmation_pools_decisions_and_root_work() -> None:
    from experiments.search_auto_mana import HeldComparison, PhaseWork, summarize
    from manabot.eval.search_benchmark import DealResult

    tla = HeldComparison(
        "tla",
        "confirm",
        "end-of-turn-auto-vs-manual",
        "tla/",
        "test-environment",
        (DealResult(1, score=0.5, times=((0.1,) * 20, (0.2,) * 20)),),
        phases=(
            PhaseWork(0, "early", 4, 20, 16, 8.0, 4.0, 4),
            PhaseWork(1, "early", 9, 80, 64, 27.0, 9.0, 9),
        ),
    )
    fdn = replace(
        tla,
        population="fdn",
        path="fdn/",
        deals=(DealResult(2, score=1.0, times=((0.5,), (1.0,))),),
        phases=(
            PhaseWork(0, "late", 1, 20, 14, 6.0, 1.0, 1),
            PhaseWork(1, "late", 1, 40, 36, 8.0, 1.0, 1),
        ),
    )
    pooled = summarize((tla, fdn)).split("Pooled · ")[1]
    assert "75.0%" in pooled
    assert "auto mean/p95 decision latency 119.0/100.0 ms" in pooled
    assert "5 searched roots · 8.0 Commands/root · 6.0 forward rows/root" in pooled
    assert "manual mean/p95 decision latency 238.1/200.0 ms" in pooled
    assert "10 searched roots · 12.0 Commands/root · 10.0 forward rows/root" in pooled


def test_search_auto_mana_retry_fills_only_missing_held_deals() -> None:
    from experiments.search_auto_mana import (
        HeldComparison,
        PhaseWork,
        horizon_arm,
        rollout_arm,
        summarize,
    )
    from manabot.eval.search_benchmark import DealResult

    base = horizon_arm("end-of-turn")
    primary = HeldComparison(
        "tla",
        "confirm",
        "end-of-turn-auto-vs-manual",
        "first/",
        "test-environment",
        (DealResult(1, score=0.5, times=((0.1,) * 4, ())), DealResult(2)),
        phases=(PhaseWork(0, "early", 4, 16, 14, 12.0, 2.0, 2),),
        arms=(rollout_arm(base, "auto"), rollout_arm(base, "manual")),
    )
    retry = replace(
        primary,
        path="retry/",
        deals=(
            DealResult(
                2, score=1.0, times=((0.4,), ()), timing_issue="placement unverified"
            ),
        ),
        phases=(PhaseWork(0, "early", 1, 4, 4, 3.0, 2.0, 1),),
    )
    result = summarize((primary, retry))
    assert "75.0% [50.0%, 100.0%], 2/2 deals" in result
    assert "early (5 roots) · 3.00 plies · 1.33 turns" in result
    assert "Timing provenance · placement unverified" in result
    with pytest.raises(ValueError, match="choose one held copy"):
        summarize((primary, replace(retry, deals=primary.deals[:1])))
    with pytest.raises(ValueError, match="choose one held copy"):
        summarize((primary, replace(retry, environment="other revision")))


def test_search_auto_mana_counts_only_search_and_checks_every_root() -> None:
    from experiments.search_auto_mana import PhaseWork, search_work
    from experiments.search_ladder import HeldMember

    duckdb = pytest.importorskip("duckdb")
    environment = Environment(name="test", files="0" * 64)
    held = TournamentRun(tournament=Benchmark(name="raw", environment=environment))
    member = HeldMember("raw/", None)
    with duckdb.connect() as db:
        db.execute("create table runs (run text, name text, environment text)")
        db.execute("insert into runs values ('raw', 'raw', ?)", [environment.identity])
        db.execute(
            "create table matches as select 'raw' as run, 'a' as match, 'done' as state"
        )
        db.execute("""
            create table search_decisions as select 'raw' as run, 'a' as match,
                0 as seat, 'early' as turn_phase, 'raw' as reason, 0 as commands,
                0 as root_branches, 0 as mean_leaf_ply, 1 as turn_number,
                0 as root_truncated, 0 as truncated_decisions
            """)
        assert search_work(db, member, held, ["a"]) == ()
        db.execute("update search_decisions set reason = 'search'")
        with pytest.raises(ValueError, match="missing search root evidence"):
            search_work(db, member, held, ["a"])
        db.execute("alter table search_decisions add column evidence json")
        db.execute("""
            update search_decisions set commands = 5, root_branches = 2, mean_leaf_ply = 3,
                evidence = '{"terminal_frac": 0.5, "leaf_turns": 2}'
        """)
        db.execute(
            "insert into search_decisions select * replace ('gate-skip' as reason) from search_decisions"
        )
        assert search_work(db, member, held, ["a"]) == (
            PhaseWork(0, "early", 1, 5, 4, 3, 1, 1),
        )
        db.execute(
            "update search_decisions set root_truncated = 1 where reason = 'gate-skip'"
        )
        with pytest.raises(ValueError, match="truncated offers"):
            search_work(db, member, held, ["a"])


@pytest.mark.parametrize(
    ("experiment", "matches"),
    [
        (elemental, Matches(tag="heuristic")),
        (seat_comparison, None),
        (tla_trophies, Matches(tournament="tla-trophies-held-out-32")),
    ],
)
def test_checkpoint_report_shows_behaviour_next_to_strength(
    experiment: ModuleType, matches: Matches | None
) -> None:
    strength, *rest = experiment.report().evals
    assert strength.title == "Score against the heuristic" and strength.score is None
    curves = rest[:11]
    assert all(
        isinstance(c, Curve) and c.matches == matches and c.score.table == "behaviour"
        for c in curves
    )
    assert {c.score.value: c.score.per for c in curves} == {
        "lands_played": "land_turns",
        "casts_made": "cast_turns",
        "mana_use_early": "mana_turns_early",
        "mana_use_mid": "mana_turns_mid",
        "mana_use_late": "mana_turns_late",
        "attackers_declared": "attackers_offered",
        "blockers_declared": "blockers_offered",
        "chump_attacks": "attackers_committed",
        "chump_blocks": "blockers_committed",
        "casts_off_turn": "casts",
        "turns": "games",
    }


def test_four_set_report_explores_the_native_v4_curves() -> None:
    report = four_set_curriculum.report()

    assert isinstance(report.lead, Curve)
    assert report.lead.matches == Matches(tag="tla-native-v4")
    curves = tuple(panel for panel in report.body if isinstance(panel, Curve))
    assert tuple(curve.matches for curve in curves) == tuple(
        Matches(tag=f"{population}-native-v4") for population in ("fdn", "vow", "fra")
    )


def test_self_play_experiments_and_recipes_report_the_combat_probe() -> None:
    non_self_play = {
        "cross_set_deck_belief",
        "forge_champion_search_eval",
        "forge_external_eval_pilot",
        "search_sweep",
        "tla_scene_l4_parity",
        "tla_scene_program_compile",
    }
    files = [
        path
        for path in experiment_files(EXPERIMENTS)
        if path.stem not in non_self_play and "training_jobs" in defined_functions(path)
    ]
    files.extend(
        ROOT / "manabot/recipes" / f"{name}.py"
        for name in ("baseline", "belief_policy", "elemental", "local", "tla_trophy")
    )
    for path in files:
        assert "report" in defined_functions(path), path
        module = import_module(".".join(path.relative_to(ROOT).with_suffix("").parts))
        report = module.report()
        ml = {
            panel.title: panel.keys for panel in report.ml if isinstance(panel, Series)
        }
        assert ml["Attack and block log-odds"] == (
            "combat/attack/gap",
            "combat/block/gap",
        )
        for kind in ("attack", "block"):
            assert set(ml[f"{kind.title()} gap shift under board edits"]) == {
                f"combat/{kind}/shift/{edit}"
                for edit in (
                    "my_creatures_0_1",
                    "my_creatures_9_9",
                    "their_creatures_0_1_tapped",
                    "their_creatures_9_9_untapped",
                )
            }
        (update_time,) = (
            p for p in report.perf if isinstance(p, Series) and p.title == "Update time"
        )
        assert "time/combat_probe" in update_time.keys
    assert belief.report().other_metrics


def test_no_experiment_file_keeps_a_retired_declaration() -> None:
    """Etude refuses `runs()` and `eval()`; no file may define either."""
    for path in experiment_files(EXPERIMENTS):
        assert not {"runs", "training_runs", "eval"} & defined_functions(path)


def test_not_yet_runnable_files_are_eval_only() -> None:
    for name in sorted(NOT_YET_RUNNABLE):
        defined = defined_functions(EXPERIMENTS / f"{name}.py")
        assert {"eval_jobs", "play_match", "report"} <= defined
        assert "training_jobs" not in defined


def test_claude_seats_the_outside_checkpoint_with_its_extras() -> None:
    (job,) = llm_claude.eval_jobs(ExperimentState(experiment="llm_claude"))
    assert "--extra evaluation --extra openrouter" in job.plain().command
    matches = job.recorded().tournament.seatings[0].matches()
    (seated,) = checkpoint_inputs(matches, ExperimentState(experiment="llm_claude"))
    assert seated == llm_claude.MTG183_FINAL


@pytest.mark.parametrize(
    ("module", "given", "jobs"), DECLARED, ids=[_name(each[0]) for each in DECLARED]
)
def test_training_jobs_read_as_addressed_runs(
    module: ModuleType, given: tuple[str, ...], jobs: dict[str, int]
) -> None:
    name = _name(module)
    requests = read_training_jobs(EXPERIMENTS / f"{name}.py", given)
    assert Counter(request.job.name for request in requests) == jobs
    assert {request.job.experiment for request in requests} == {name}
    assert {request.id for request in requests} == {
        f"{name}/{request.job.name}@{request.seed}" for request in requests
    }
    assert all("etude.call" in request.job.command for request in requests)
    assert all(request.job.smoke is not None for request in requests)


def test_training_declarations_return_typed_jobs_that_lower() -> None:
    declared = [
        *batched_baseline.training_jobs(),
        *elemental.training_jobs("HEAD", 2, 1.0, 1.0),
        *seat_comparison.training_jobs("HEAD"),
        *tla_frontier.training_jobs("HEAD"),
        *belief.training_jobs(ExperimentState(experiment="belief")),
    ]
    assert len(declared) == 7
    for job in declared:
        assert isinstance(job, TrainingJob)
        plain = job.plain()
        assert plain.name == job.name and plain.config is not None


def _checkpoint(
    tmp_path: Path, run: str, ordinal: int, update: int
) -> CheckpointRecord:
    path = tmp_path / run / f"updates-{update}.pt"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(str(update).encode())
    return CheckpointRecord(
        run=run,
        line=run,
        experiment="fixture",
        ordinal=ordinal,
        artifact=ArtifactRef(uri=path.as_uri(), sha256="0" * 64, size_bytes=1),
        at={"updates": float(update)},
        # An hour of wall time per update, from update zero.
        wall_ms=update * 3_600_000,
    )


def _finished_run(
    tmp_path: Path,
    updates: Sequence[int],
    *,
    name: str = "seed-1",
    job: str = "seed-1",
    seed: int = 0,
) -> TrainingRunSummary:
    return TrainingRunSummary(
        name=name,
        experiment="fixture",
        job=job,
        launch=job,
        line=name,
        state="finished",
        checkpoints=Checkpoints(
            _checkpoint(tmp_path, name, ordinal, update)
            for ordinal, update in enumerate(updates, start=1)
        ),
        seed=seed,
    )


def test_scene_stabilized_declares_matched_probe_and_screen() -> None:
    file = EXPERIMENTS / "tla_scene_stabilized.py"
    (parity,) = read_training_jobs(file, ("--stage", "parity"))
    assert parity.job.name == "cuda-collection-parity"
    assert parity.job.max_attempts == 2
    assert parity.job.max_usd == Decimal("6.20")
    probe_jobs = read_training_jobs(file, ("--stage", "probe"))
    probe = {
        request.job.name: stabilized.Config.model_validate_json(request.job.config)
        for request in probe_jobs
    }
    assert len(probe) == 4
    init = probe["probe-no-combat-w256l8-p4-init"]
    clip = probe["probe-no-combat-w256l8-p4-clip"]
    swiglu = probe["probe-no-combat-w256l8-p4-swiglu"]
    wide = probe["probe-no-combat-w384l8-p4-swiglu"]
    assert init.updates == 200 and init.scene.program_depth == init.scene.mlp_mult == 4
    assert init.run_settings.combat_probe_every == 0
    assert clip == init.model_copy(update={"separate_critic_clip": True})
    assert swiglu == init.model_copy(
        update={"scene": replace(init.scene, backbone="rmsnorm_swiglu")}
    )
    assert wide == swiglu.model_copy(
        update={"scene": replace(swiglu.scene, width=384, heads=6)}
    )

    screen = read_training_jobs(
        file,
        (
            "--stage",
            "screen",
            "--screen-backbone",
            "rmsnorm_swiglu",
            "--separate-critic-clip",
            "--wide-learning-rate-max",
            "0.0000667",
        ),
    )
    assert {request.seed for request in screen} == {40903}
    assert parity.job.max_hours == 2.01
    assert {request.job.max_hours for request in (*probe_jobs, *screen)} == {None}
    assert {request.job.max_usd for request in probe_jobs} == {Decimal("1.80")}
    assert {request.job.max_usd for request in screen} == {Decimal("3.90")}
    configs = {
        request.job.name: stabilized.Config.model_validate_json(request.job.config)
        for request in screen
    }
    assert len(configs) == 6
    assert {config.updates for config in configs.values()} == {500}
    control = configs.pop(stabilized.CONTROL)
    assert control.scene is None and not control.separate_critic_clip
    assert control.learning_rate_max is None
    assert (
        control.run_settings.combat_probe_every
        == stabilized.Config().combat_probe_every
    )
    assert all(
        config.run_settings.combat_probe_every == 0 for config in configs.values()
    )
    assert {name: config.scene for name, config in configs.items()} == {
        "scene-w256l8-p4": swiglu.scene,
        "scene-w256l8-p2": replace(swiglu.scene, program_depth=2),
        "scene-w256l8-p6": replace(swiglu.scene, program_depth=6),
        "scene-w256l12-p4": replace(swiglu.scene, depth=12),
        "scene-w384l8-p4": wide.scene,
    }
    assert all(config.separate_critic_clip for config in configs.values())
    assert {
        name: config.learning_rate_max
        for name, config in configs.items()
        if config.learning_rate_max is not None
    } == {"scene-w384l8-p4": 0.0000667}


@pytest.mark.parametrize("endpoint", [500, 475])
def test_scene_stabilized_seats_matched_updates_and_active_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, endpoint: int
) -> None:
    finalists = tuple(stabilized.SCREEN_ARMS)[:3]
    monkeypatch.delenv(stabilized.FINALISTS, raising=False)
    names = (*stabilized.SCREEN_ARMS, stabilized.CONTROL)
    runs = []
    for name in names:
        stopped_early = endpoint == 475 and name == finalists[0]
        run = _finished_run(
            tmp_path,
            (475,) if stopped_early else (475, 500),
            name=f"{name}@40903",
            job=name,
            seed=40903,
        )
        seconds = {475: 95, 500: 100 if name == stabilized.CONTROL else 110}
        checkpoints = Checkpoints(
            record.model_copy(
                update={
                    "at": record.at
                    | {"training_seconds": seconds[record.at["updates"]]}
                }
            )
            for record in run.checkpoints
        )
        runs.append(
            replace(
                run,
                state="failed" if stopped_early else run.state,
                checkpoints=checkpoints,
            )
        )
    prior = replace(runs[0], line=f"{finalists[0]}@40902", seed=40902, state="failed")
    state = ExperimentState(experiment="tla_scene_stabilized", runs=(prior, *runs))
    screen = asked(stabilized.eval_jobs, state)
    assert [job.tournament.name for job in screen] == [
        "scene-stabilized-tla-screen-agents-v1",
        "scene-stabilized-tla-screen-head-to-head-agents-v1",
        "scene-stabilized-tla-screen-board-head-to-head-agents-v1",
    ]
    assert all(
        job.tournament.environment == screen[0].tournament.environment for job in screen
    )
    monkeypatch.setenv(stabilized.FINALISTS, ",".join(finalists))
    jobs = asked(stabilized.eval_jobs, state)
    specs = (
        ("tla", "native-v4", 6, 1),
        ("tla", stabilized.CONTROL, 3, 0),
        ("tla", stabilized.CONTROL, 2, 0),
        ("tla", "scene-duel", 3, 0),
        ("fdn", "native-v4", 4, 1),
        ("fdn", stabilized.CONTROL, 3, 0),
    )
    for job, (population, family, pairs_per_panel, shared_pairs) in zip(
        jobs, specs, strict=True
    ):
        assert job.resources.exclusive and job.resources.vcpus == 12
        seats = job.tournament.seatings
        if endpoint == 475:
            shared_pairs = pairs_per_panel
        assert len(seats) == (2 * pairs_per_panel - shared_pairs) * 64
        for panel in ("updates", "time"):
            tagged = [s for s in seats if f"{population}-{panel}-{family}" in s.tags]
            assert len(tagged) == pairs_per_panel * 64
            if endpoint == 475:
                assert {
                    player.checkpoint.at["updates"]
                    for seating in tagged
                    for player in seating.players
                    if isinstance(player, CheckpointPlayer)
                } == {475}
            if family == stabilized.CONTROL:
                for seating in tagged:
                    candidate, control = seating.players
                    assert candidate.checkpoint.at["updates"] == (
                        endpoint if panel == "updates" else 475
                    )
                    assert control.checkpoint.at["updates"] == endpoint
        assert {seating.config.population for seating in seats} == {population}
        assert {seating.config.precision for seating in seats} == {"bf16"}
        assert {seating.config.seed for seating in seats} == {
            (40900 if population == "tla" else 54000) + i for i in range(64)
        }
        assert {seating.games for seating in seats} == {1}
        matches = [match for seating in seats for match in seating.matches()]
        assert len({match.key for match in matches}) == len(matches)
        assert all(
            isinstance(record, CheckpointRecord)
            for record in checkpoint_inputs(matches, state).values()
        )
    assert all(job.max_hours is None for job in jobs)
    assert len({job.environment[0].value for job in jobs}) == len(jobs)
    assert sum(job.max_usd for job in jobs[:3]) == Decimal("2.50")
    assert sum(job.max_usd for job in jobs[3:]) == Decimal("2.50")


def test_scene_stabilized_probe_uses_only_endpoint_on_both_sets(tmp_path: Path) -> None:
    runs = tuple(
        _finished_run(
            tmp_path,
            (175, 200) if i else (175,),
            name=f"{arm}@40902",
            job=arm,
            seed=40902,
        )
        for i, arm in enumerate(stabilized.PROBE_ARMS)
    )
    state = ExperimentState(experiment="tla_scene_stabilized", runs=runs)
    assert asked(stabilized.eval_jobs, replace(state, runs=runs[1:])) == []
    running = replace(runs[0], state="running")
    assert asked(stabilized.eval_jobs, replace(state, runs=(running, *runs[1:]))) == []
    jobs = asked(stabilized.eval_jobs, state)
    assert len(jobs) == 2
    assert all(job.max_hours is None for job in jobs)
    assert sum(job.max_usd for job in jobs) == Decimal("2.50")
    assert jobs[0].environment != jobs[1].environment
    for job in jobs:
        seats = job.tournament.seatings
        assert len(seats) == 4 * 32
        for seat in seats:
            candidate, opponent = seat.players
            assert candidate.checkpoint.at["updates"] == 175
            assert opponent.config["version"] == "native-v4"
    assert {job.tournament.seatings[0].config.population for job in jobs} == {
        "tla",
        "fdn",
    }


def test_credit_forks_lower_waves_and_hold_parent_rates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert forks.training_jobs(stage="evaluate") == []

    # Default pinned/calibrated state declares all 9 warm-Adam forks directly.
    live_forks = forks.training_jobs()
    assert len(live_forks) == 9
    assert forks.PARENT_LEARNER is not None
    assert forks.PARENT_POLICY is not None
    assert forks.ADVANTAGE_SCALES_CALIBRATED is True
    assert sum(job.max_usd or Decimal() for job in live_forks) <= Decimal("25.00")

    # Without a pinned or finished parent learner, default stage declares the anchor.
    monkeypatch.setattr(forks, "PARENT_LEARNER", None)
    monkeypatch.setattr(forks, "ADVANTAGE_SCALES_CALIBRATED", False)
    (anchor,) = forks.training_jobs()
    assert anchor.name == forks.PARENT_JOB
    assert anchor.max_hours == forks.COLAB_LEASE_HOURS == 11.9
    assert anchor.config.checkpoint_learner is True
    assert anchor.config.use_pretrained is False
    assert anchor.config.scene == forks.MODEL

    parent = _finished_run(
        tmp_path,
        (0, 200, 400),
        name=f"{forks.PARENT_JOB}@{forks.PARENT_SEED}",
        job=forks.PARENT_JOB,
        seed=forks.PARENT_SEED,
    )
    learner = OutMember(
        run=parent.address,
        key="out/policies/00000400-learner.safetensors",
        sha256="b" * 64,
        size_bytes=4096,
        uri=f"r2://manabot/jobs/{parent.address}/out/policies/00000400-learner.safetensors",
    )
    parent_ready = replace(parent, stored=SimpleNamespace(out=(learner,)))  # type: ignore[arg-type]
    ready_state = ExperimentState(
        experiment="credit_assignment_forks", runs=(parent_ready,)
    )

    # Wave 1 needs no scale calibration; wave 2/3 block until Scene scales are calibrated.
    wave1 = forks.training_jobs(state=ready_state, wave="wave1")
    assert [job.name for job in wave1] == [
        forks.CONTROL,
        forks.AA_CONTROL,
        "w160-round-raw",
    ]
    with pytest.raises(ValueError, match="Scene-calibrated ADVANTAGE_SCALES"):
        forks.training_jobs(state=ready_state, wave="wave2")

    calibrated = {
        "own-turn-0.00": 0.78,
        "own-turn-0.10": 0.76,
        "own-turn-0.50": 0.65,
        "phase-segment-0.70": 0.74,
    }
    monkeypatch.setattr(forks, "ADVANTAGE_SCALES", calibrated)
    monkeypatch.setattr(forks, "ADVANTAGE_SCALES_CALIBRATED", True)

    wave2 = forks.training_jobs(state=ready_state, wave="wave2")
    traces = {job.name: job.config.learning for job in wave2}
    for name, decay in (("w160-round-000", 0.0), ("w160-round-010", 0.1)):
        trace = traces[name]
        assert (trace.policy_lambda_clock, trace.policy_lambda) == ("own-turn", decay)
        assert (trace.selection_lambda_clock, trace.selection_lambda) == (
            "decision",
            0.5,
        )
    assert traces["w160-strat"].filter_stratify == "action_type"
    assert traces["w160-v095"].value_lambda == 0.95

    all_forks = forks.training_jobs(state=ready_state)
    assert len(all_forks) == 9
    assert sum(job.max_usd or Decimal() for job in all_forks) <= Decimal("25.00")
    assert anchor.max_usd + sum(
        job.max_usd or Decimal() for job in all_forks
    ) <= Decimal("25.00")
    arm_scales = {
        "w160-round-fixed": 0.65,
        "w160-round-000": 0.78,
        "w160-round-010": 0.76,
        "w160-segment-070": 0.74,
    }
    for job in all_forks:
        config = job.config
        if job.name in arm_scales:
            assert config.learning.advantage_scale == arm_scales[job.name]
        assert (config.updates, config.checkpoint_every) == (400, 100)
        assert config.scene == forks.MODEL
        assert config.checkpoint_learner is False
        assert config.learning.filter_scope == "actor_critic"
        assert config.learning.kickstart is None
        assert config.learning.ema == pytest.approx(0.99)
        assert config.learning.ema_warmup is True
        assert config.learning.rates(1) == pytest.approx(
            forks.PARENT_LEARNING.rates(forks.PARENT_UPDATE + 1)
        )
        assert config.learning.rates(400) == config.learning.rates(1)
        assert config.use_pretrained
        assert job.max_hours == forks.COLAB_LEASE_HOURS == 11.9
        assert job.resources == forks.FORK_RESOURCES
        pretrained = next(item for item in job.inputs if item.name == "pretrained")
        assert pretrained.sha256 == learner.sha256
        smoke = forks.Config.model_validate_json(job.plain().smoke.config)
        assert (smoke.device, smoke.updates, smoke.use_pretrained, smoke.fixture) == (
            "cpu",
            1,
            False,
            True,
        )


def test_credit_forks_schedule_balanced_deals_and_matched_updates(
    tmp_path: Path,
) -> None:
    parent = _finished_run(
        tmp_path,
        (0, 200, 400),
        name=f"{forks.PARENT_JOB}@{forks.PARENT_SEED}",
        job=forks.PARENT_JOB,
        seed=forks.PARENT_SEED,
    )
    control = _finished_run(
        tmp_path, (0, 100, 200, 300, 400), name="control", job="w160-control-a"
    )
    aa = _finished_run(
        tmp_path, (0, 100, 200), name="aa", job="w160-control-b", seed=67902
    )
    extended = _finished_run(
        tmp_path, (100, 200, 400, 450), name="continued", job="w160-round-000"
    )
    # A learner checkpoint can follow the final policy at the same update.
    learner = extended.checkpoints[-1].model_copy(
        update={"role": "learner", "ordinal": 5}
    )
    extended = replace(
        extended,
        checkpoints=Checkpoints((*extended.checkpoints, learner)),
        continues=Continuation(
            parent=SourceKey(
                namespace="etude", kind="run", source_id="fixture/original"
            ),
            clock="updates",
            value=200,
        ),
    )
    state = ExperimentState(
        experiment="credit_assignment_forks", runs=(parent, control, aa, extended)
    )
    jobs = forks.eval_jobs(state)
    expected_curve = {
        ("control", 100),
        ("control", 200),
        ("control", 300),
        ("control", 400),
        ("aa", 100),
        ("aa", 200),
        ("continued", 400),
        ("continued", 450),
    }
    expected_endpoint = {
        ("control", 400),
        ("aa", 200),
        ("continued", 400),
        ("continued", 450),
    }

    curve = next(job for job in jobs if job.name == "tla-w160-native-v4-curve")
    assert curve.play_batch is tla_trophy_deals.play_batch
    assert {(c.run, c.at["updates"]) for c in curve.checkpoints} == expected_curve
    assert all(c.role == "policy" for c in curve.checkpoints)
    tournament = Tournament(
        definition=curve.tournament, checkpoints=curve.recorded().checkpoints
    )
    schedule = tournament.schedule()
    assert len(schedule) == len(expected_curve) * 64
    deals = [tla_trophy_deals.Deal.model_validate(row.match.config) for row in schedule]
    assert {deal.precision for deal in deals} == {"bf16"}
    assert {(deal.first, deal.second) for deal in deals} == {
        (2 * i, 2 * i + 1) for i in range(64)
    }
    assert all(
        row.match.players[1].config["version"] == "native-v4" for row in schedule
    )

    extra = next(job for job in jobs if job.name == "tla-w160-native-v4-endpoint-extra")
    assert {(c.run, c.at["updates"]) for c in extra.checkpoints} == expected_endpoint
    assert len(extra.tournament.seatings) == 64

    matches = [job for job in jobs if job.name.startswith("tla-w160-control-a-")]
    assert [job.name for job in matches] == [
        "tla-w160-control-a-u200",
        "tla-w160-control-a-u400",
    ]
    assert len(matches[0].tournament.seatings) == 64
    assert len(matches[1].tournament.seatings) == 128
    for job in matches:
        seat = job.tournament.seatings[0].players[1]
        assert seat.kind == "model"
        for candidate in job.checkpoints:
            assert seat.checkpoint.at["updates"] == candidate.at["updates"]

    timing = next(job for job in jobs if job.name == "tla-w160-parent-kl")
    assert timing.play is play_timing_drift
    assert len(timing.tournament.seatings) == 32
    expected_timing = {
        ("control", 200),
        ("control", 400),
        ("aa", 200),
        ("continued", 400),
        ("continued", 450),
    }
    assert {(c.run, c.at["updates"]) for c in timing.checkpoints} == expected_timing
    parent_u400 = (
        forks.PARENT_POLICY
        if forks.PARENT_POLICY is not None
        else next(c for c in parent.checkpoints if c.at["updates"] == 400)
    )
    for seating in timing.tournament.seatings:
        assert seating.config is not None
        config = TimingDeal.model_validate(seating.config)
        assert config.corpus_sha256 == timing.inputs[0].sha256
        assert config.precision == "bf16"
        parent_seat = seating.players[1]
        assert (
            parent_seat.kind == "model"
            and parent_seat.checkpoint.key == parent_u400.key
        )
        assert not parent_seat.checkpoint.at

    kl_curves = [
        curve
        for curve in forks.report().evals
        if isinstance(curve, Curve) and curve.score and curve.score.table == "timing_kl"
    ]
    assert len(kl_curves) == 6
    assert {
        (curve.score.value, curve.score.per) for curve in kl_curves if curve.score
    } == {
        *((f"{bucket}_kl_sum", f"{bucket}_rows") for bucket in CAST_TIMING_BUCKETS),
        *(
            (f"{bucket}_cast_delta_sum", f"{bucket}_rows")
            for bucket in CAST_TIMING_BUCKETS
        ),
    }


def test_trophy_calibration_job_and_held_out_deals(tmp_path: Path) -> None:
    (train,) = tla_trophies.training_jobs()
    assert train.config == tla_trophies.Config(
        updates=400, threads=2, streams=256, rows=512, checkpoint_every=100
    )
    assert {v.name: v.value for v in train.plain().environment} == {
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
    }
    assert train.max_attempts == 1
    assert train.max_hours == 10.75
    assert train.max_usd * len(train.seeds) == Decimal("7.80")
    pilot = _finished_run(tmp_path, range(2), job="trophy-w64")
    raw = _finished_run(tmp_path, range(0, 201, 100), name="raw", job=train.name)
    second = _finished_run(
        tmp_path,
        range(0, 201, 100),
        name="raw-2",
        job=train.name,
        seed=1,
    )
    state = ExperimentState(experiment="fixture", runs=(pilot, raw, second))
    (evaluation,) = tla_trophies.eval_jobs(state)
    assert evaluation.name == "tla-trophies-held-out-32"
    assert "heuristic_version" not in evaluation.tournament.environment.config
    assert evaluation.max_usd == Decimal("1.30")
    assert evaluation.max_attempts == 1
    assert list(evaluation.checkpoints) == [*raw.checkpoints, *second.checkpoints]
    tournament, gaps = Tournament(
        definition=evaluation.tournament,
        checkpoints=evaluation.recorded().checkpoints,
    ).resolve(state.lines)
    assert not gaps
    assert Counter(m.checkpoint for m in tournament.schedule()) == {
        checkpoint.key: 32 for checkpoint in evaluation.checkpoints
    }
    assert tla_trophies.report().evals[0].matches == Matches(tournament=evaluation.name)
    assert [
        tla_trophies.Deal.model_validate(s.config)
        for s in evaluation.tournament.seatings
    ] == [
        tla_trophies.Deal(first=2 * i, second=2 * i + 1, seed=40900 + i)
        for i in range(32)
    ]


@pytest.mark.parametrize("job", ["w64", "w160l8"])
def test_trophy_job_omitted_precision_keeps_float32_identity(
    tmp_path: Path, job: str
) -> None:
    run = _finished_run(tmp_path, [100], name=job, job=job)
    (default,) = tla_trophies.held_out_jobs([run])
    (explicit,) = tla_trophies.held_out_jobs([run], precision="float32")
    assert default.recorded() == explicit.recorded()
    assert default.play_batch is explicit.play_batch


@pytest.mark.parametrize("heuristic_version", ["native-v2", "native-v3"])
def test_trophy_job_uses_one_precision_for_environment_and_deals(
    tmp_path: Path,
    heuristic_version: str,
) -> None:
    raw = _finished_run(tmp_path, [100], name="raw", job=tla_trophies.RAW_JOB)
    (float32,) = tla_trophies.held_out_jobs([raw], heuristic_version=heuristic_version)
    (bf16,) = tla_trophies.held_out_jobs(
        [raw], precision="bf16", heuristic_version=heuristic_version
    )
    assert float32.name == f"tla-trophies-held-out-32-{heuristic_version}"
    assert bf16.name == f"tla-trophies-held-out-32-{heuristic_version}-bf16"
    assert "precision" not in float32.tournament.environment.config
    assert bf16.play_batch is tla_trophies.play_batch
    assert bf16.tournament.environment.config["precision"] == "bf16"
    page = tla_trophies.report(precision="bf16", heuristic_version=heuristic_version)
    assert page.evals[0].matches == Matches(tournament=bf16.name)

    # Open both jobs in the same store so Etude sees the float32 definition
    # when scheduling bf16. The deals keep the same pool indices and seeds.
    directory = tmp_path / "tournaments"
    for job, precision in ((float32, "float32"), (bf16, "bf16")):
        with evaluating(
            job.tournament,
            checkpoints=job.recorded().checkpoints,
            experiment="fixture",
            directory=directory,
        ) as active:
            assert all(
                match.players[1].config["version"] == heuristic_version
                for match in active.matches
            )
            deals = [tla_trophies.Deal.model_validate(m.config) for m in active.matches]
            assert sorted(deals, key=lambda deal: deal.seed) == [
                tla_trophies.held_out_deal(i, precision) for i in range(32)
            ]
    stored = [
        TournamentRun.model_validate_json(path.read_bytes())
        for path in directory.rglob(TOURNAMENT_FILE)
    ]
    assert {run.tournament.name: run.tournament.environment for run in stored} == {
        job.tournament.name: job.tournament.environment for job in (float32, bf16)
    }


@pytest.mark.parametrize(
    ("precision", "heuristic_version"),
    [("float32", ""), ("bf16", None), ("bf16", ""), ("tf32", None), ("tf32", "")],
)
def test_trophy_rejects_missing_heuristic_version(
    precision: EvalPrecision, heuristic_version: str | None
) -> None:
    error = (
        "heuristic_version must not be empty"
        if heuristic_version == ""
        else f"precision {precision} requires a heuristic_version"
    )
    with pytest.raises(ValueError, match=error):
        tla_trophies.held_out_jobs(
            [], precision=precision, heuristic_version=heuristic_version
        )
    with pytest.raises(ValueError, match=error):
        tla_trophies.report(precision=precision, heuristic_version=heuristic_version)


def test_trophy_job_binds_a_versioned_heuristic_to_a_new_benchmark(
    tmp_path: Path,
) -> None:
    run = _finished_run(tmp_path, [100], name="raw", job=tla_trophies.RAW_JOB)
    (stored,) = tla_trophies.held_out_jobs([run])
    (current,) = tla_trophies.held_out_jobs([run], heuristic_version=HEURISTIC_VERSION)
    assert (
        current.tournament.environment.config["heuristic_version"] == HEURISTIC_VERSION
    )
    assert (
        current.tournament.environment.identity
        != stored.tournament.environment.identity
    )
    page = tla_trophies.report(heuristic_version=HEURISTIC_VERSION)
    assert page.evals[0].matches == Matches(tournament=current.name)

    with evaluating(
        current.tournament,
        checkpoints=current.recorded().checkpoints,
        experiment="fixture",
        directory=tmp_path / "tournaments",
    ) as active:
        assert len(active.matches) == 32
        assert all(
            code_seat(match.players[1]) == NativeHeuristic(64)
            for match in active.matches
        )


def test_trophy_final_environment_keeps_the_stored_identity() -> None:
    # The identity the stored colab and floor final tournaments recorded.
    assert tla_trophies_floor.final_environment().identity == (
        "34d75d78ade089db20d32c820e7ddd29adf71a12274ab92aca4684bd44274b8f"
    )


def test_floor_resume_only_serializes_an_explicit_tau_scale() -> None:
    for job in tla_trophies_floor.training_jobs(attempts=2):
        assert job.smoke is not None
        for config in (job.config, job.smoke):
            fields = config.model_dump()
            if job.name.startswith("tau-"):
                assert fields["tau_scale"] == (0.2 if job.name == "tau-x4" else 0.1)
            else:
                assert "tau_scale" not in fields


def test_floor_arms_play_each_held_out_deal_once_per_checkpoint(tmp_path: Path) -> None:
    runs = tuple(
        _finished_run(tmp_path, [100], name=f"{job}@{seed}", job=job, seed=seed)
        for job, seeds in (
            ("control", (1, 2, 3)),
            ("floor-0.01", (1, 2, 3)),
            ("tau-x2", (1, 2)),
            ("pullback-0", (2,)),
        )
        for seed in seeds
    )
    state = ExperimentState(experiment="fixture", runs=runs)
    counts = Counter()
    for job in tla_trophies_floor.eval_jobs(state):
        if job.name.startswith(tla_trophies_floor.HELD_OUT):
            tournament, gaps = Tournament(
                definition=job.tournament, checkpoints=job.recorded().checkpoints
            ).resolve(state.lines)
            assert not gaps
            counts.update(
                (m.checkpoint, tla_trophies.Deal.model_validate(m.match.config).seed)
                for m in tournament.schedule()
            )
    assert counts == {
        (run.checkpoints[0].key, deal): 1
        for run in runs
        if run.launch != "pullback-0"
        for deal in range(40900, 40932)
    }


def test_floor_arms_meet_their_own_line_at_half_their_updates(tmp_path: Path) -> None:
    runs = tuple(
        _finished_run(
            tmp_path, range(0, 401, 100), name=f"{job}@{seed}", job=job, seed=seed
        )
        for job, seed in (("tau-x2", 1), ("tau-x2", 2), ("pullback-0", 2))
    )
    state = ExperimentState(experiment="fixture", runs=runs)
    _, half, *_ = tla_trophies_floor.eval_jobs(state)
    assert half.tournament.name == f"{tla_trophies_floor.HALF_TRAINING}-tau-x2"
    tournament, gaps = Tournament(
        definition=half.tournament, checkpoints=half.recorded().checkpoints
    ).resolve(state.lines)
    assert gaps
    by_key = {
        c.key: (run.name, c.at["updates"]) for run in runs for c in run.checkpoints
    }
    pairs = Counter(
        (by_key[m.checkpoint], by_key[m.match.players[1].checkpoint.key])
        for m in tournament.schedule()
    )
    # Every pairing stays within one line, at exactly half, once per deal.
    assert pairs == {
        ((run, update), (run, update // 2)): 32
        for run in ("tau-x2@1", "tau-x2@2")
        for update in (200, 400)
    }
    curve = tla_trophies_floor.report().evals[1]
    assert curve.title == "Against itself at half its updates"


def test_treated_floor_arms_meet_each_control_seed_at_matched_updates(
    tmp_path: Path,
) -> None:
    runs = tuple(
        _finished_run(
            tmp_path, range(0, 401, 100), name=f"{job}@{seed}", job=job, seed=seed
        )
        for job, seeds in (
            ("control", (1, 2, 3)),
            ("floor-0.01", (1, 2, 3)),
            ("tau-x2", (1, 2)),
        )
        for seed in seeds
    )
    state = ExperimentState(experiment="fixture", runs=runs)
    by_key = {
        c.key: (run.name, c.at["updates"]) for run in runs for c in run.checkpoints
    }
    pairs = Counter()
    for job in tla_trophies_floor.eval_jobs(state):
        if job.name.startswith(tla_trophies_floor.HEAD_TO_HEAD):
            tournament, gaps = Tournament(
                definition=job.tournament, checkpoints=job.recorded().checkpoints
            ).resolve(state.lines)
            assert not gaps
            pairs.update(
                (
                    by_key[m.checkpoint],
                    by_key[m.match.players[1].checkpoint.key],
                    tla_trophies.Deal.model_validate(m.match.config).seed,
                )
                for m in tournament.schedule()
            )
    assert pairs == {
        ((run.name, update), (f"control@{control}", update), deal): 1
        for run in runs
        if run.launch != "control"
        for update in (200, 400)
        for control in (1, 2, 3)
        for deal in range(40900, 40932)
    }


# ---------------------------------------------------------------------------
# Belief: a later stage declared from stored state


def test_belief_declares_the_sampler_once_the_policy_has_finished(
    tmp_path: Path,
) -> None:
    file = EXPERIMENTS / "belief.py"
    empty = ExperimentState(experiment="belief")
    first = read_training_jobs(file, local=True, state=empty)
    assert [request.id for request in first] == ["belief/policy@0"]

    policy = _finished_run(tmp_path, range(0, 2), name="policy@0", job=belief.POLICY)
    running = replace(policy, state="running")
    waiting = read_training_jobs(
        file, local=True, state=replace(empty, runs=(running,))
    )
    assert [request.id for request in waiting] == ["belief/policy@0"]

    both = read_training_jobs(file, local=True, state=replace(empty, runs=(policy,)))
    assert [request.id for request in both] == ["belief/policy@0", "belief/sampler@0"]
    (start,) = both[1].job.inputs
    final = policy.checkpoints[-1]
    assert (start.name, start.sha256) == ("start", final.artifact.sha256)
    assert ("ETUDE_START", final.key) in {
        (variable.name, variable.value) for variable in both[1].job.environment
    }


# ---------------------------------------------------------------------------
# Elemental: the rated grid and pairing graph


def test_elemental_eval_jobs_ask_for_the_rated_design(tmp_path: Path) -> None:
    run = _finished_run(tmp_path, range(0, 501, 50))
    state = ExperimentState(experiment="elemental", runs=(run,))
    declared = elemental.eval_jobs(state)
    assert all(isinstance(job, EvalJob) for job in declared)
    specs = {job.name: job.recorded() for job in declared}
    assert set(specs) == {elemental.GRID, elemental.SUBSET, elemental.PAIRS}
    file = EXPERIMENTS / "elemental.py"
    assert [job.name for job in asked(read_experiment(file).eval, state)] == list(specs)

    rated = rated_updates(500, 500)
    kinds = {update: heuristic_games(update, 500)[0] for update in rated}
    held = {
        name: sorted(int(each.at["updates"]) for each in spec.checkpoints)
        for name, spec in specs.items()
    }
    assert held == {
        elemental.GRID: [u for u in rated if kinds[u] == "full"],
        elemental.SUBSET: [u for u in rated if kinds[u] == "subset"],
        elemental.PAIRS: [],
    }
    # A new match owns one deck/seat group, never a whole grid row.
    grid = specs[elemental.GRID].tournament.seatings
    matches = [m for seating in grid for m in seating.matches(run.checkpoints[0].ref)]
    assert {m.config["deck"] for m in matches} == set(DECKS)
    assert all(len(m.config["groups"]) == 1 and m.games == 1 for m in matches)
    assert len(matches) == len(DECKS) ** 2 * 2
    assert {m.players[1].name for m in matches} == {"heuristic"}
    # Each pair of the design is one fixed seating: newer checkpoint first.
    pairs: list[Match] = []
    for seating in specs[elemental.PAIRS].tournament.seatings:
        assert seating.fixed
        pairs += seating.matches()
    design = pair_design(rated, 500)
    assert len(pairs) == len(design) * len(DECKS) ** 2 * 2
    assert {(match.players[0].name, match.players[1].name) for match in pairs} == {
        (f"updates-{pair.newer}.pt", f"updates-{pair.older}.pt") for pair in design
    }


# ---------------------------------------------------------------------------
# Frontier: one evaluation pass, and the recorded lost endpoint


def test_frontier_eval_jobs_declare_one_typed_pass(tmp_path: Path) -> None:
    small, large = (
        _finished_run(tmp_path, range(0, 51, 25), name=f"{job}@21501", job=job)
        for job in FRONTIER_JOBS
    )
    state = ExperimentState(experiment="tla_frontier", runs=(small, large))
    (job,) = tla_frontier.eval_jobs(state)
    assert isinstance(job, EvalJob)
    plain = job.plain()
    assert plain.name == f"tla-frontier-c5fba4-paired-{HEURISTIC_VERSION}-agents-v1"
    assert "UV_NO_SYNC" not in {v.name for v in plain.environment}
    assert "--extra evaluation" in plain.command
    assert plain.setup is not None and "--extra evaluation" in plain.setup
    seatings = job.recorded().tournament.seatings
    assert {tag for seating in seatings for tag in seating.tags} >= {
        f"heuristic-w64-{HEURISTIC_VERSION}",
        f"heuristic-w160l8-{HEURISTIC_VERSION}",
    }
    heuristic = next(
        seating.matches()[0].players[1]
        for seating in job.tournament.seatings
        if f"heuristic-w64-{HEURISTIC_VERSION}" in seating.tags
    )
    assert heuristic.config["version"] == HEURISTIC_VERSION
    assert code_seat(heuristic) == NativeHeuristic(max_actions=64)


def test_frontier_card_frames_require_scene_policy_input() -> None:
    default = tla_frontier.FrontierConfig(size=tla_frontier.SMALL)
    assert tla_frontier.settings(default).scene is None

    scene = default.model_copy(update={"policy_input": "scene"})
    without_frames = tla_frontier.settings(scene).scene
    assert without_frames is not None and not without_frames.card_frames

    with_frames = tla_frontier.settings(
        scene.model_copy(update={"card_frames": True})
    ).scene
    assert with_frames is not None and with_frames.card_frames

    for invalid in (
        tla_frontier.FrontierConfig(size=tla_frontier.SMALL, card_frames=True),
        default.model_copy(update={"card_frames": True}),
    ):
        with pytest.raises(ValueError, match='requires policy_input="scene"'):
            tla_frontier.settings(invalid)


def test_frontier_medium_input_training_and_evaluation_use_matched_seeds(
    tmp_path: Path,
) -> None:
    state = ExperimentState(experiment=tla_frontier.MEDIUM_INPUT_COMPARISON)
    path = EXPERIMENTS / "tla_frontier.py"
    jobs = read_training_jobs(path, state=state, local=True)
    expected = {"scene-medium", "v11-medium"}
    assert {(job.job.name, job.seed) for job in jobs} == {
        (name, seed) for name in expected for seed in (40901, 40902)
    }
    for job in tla_frontier.training_jobs(state=state):
        assert job.config.updates == 400
        assert job.config.streams == 16
        assert job.max_usd == Decimal("4.50")
        settings = tla_frontier.settings(job.config, compare_inputs=True)
        assert settings.checkpoint_every == 50
        assert settings.checkpoint_weights == "raw"

    def run(job: str, seed: int, updates: tuple[int, ...]) -> TrainingRunSummary:
        return _finished_run(
            tmp_path, updates, name=f"{job}@{seed}", job=job, seed=seed
        )

    scene_one = run("scene-medium", 40901, (50, 100, 400))
    v11_two = run("v11-medium", 40902, (50, 100, 400))
    assert not tla_frontier.eval_jobs(replace(state, runs=(scene_one, v11_two)))
    runs = (
        scene_one,
        v11_two,
        run("v11-medium", 40901, (50, 100)),
        run("scene-medium", 40902, (50, 400)),
    )
    (evaluation,) = asked(read_experiment(path).eval, replace(state, runs=runs))
    assert isinstance(evaluation, EvalJob)
    seatings = evaluation.tournament.seatings
    assert all(seating.seeds == "one" for seating in seatings)
    refs = {
        record.ref.key: (run.seed, int(record.at["updates"]))
        for run in runs
        for record in run.checkpoints
    }
    matched = Counter()
    for seating in seatings:
        (match,) = seating.matches()
        candidate, opponent = match.players
        assert isinstance(candidate, CheckpointPlayer)
        assert isinstance(opponent, CheckpointPlayer)
        seed_update = refs[candidate.checkpoint.key]
        assert seed_update == refs[opponent.checkpoint.key]
        matched[seed_update] += 1
    assert matched == {
        (40901, 50): 16,
        (40901, 100): 16,
        (40902, 50): 16,
        (40902, 400): 16,
    }


def test_frontier_medium_rerun_scores_available_checkpoints_against_fixed_anchors(
    tmp_path: Path,
) -> None:
    state = ExperimentState(experiment=tla_frontier.MEDIUM_INPUT_RERUN)
    path = EXPERIMENTS / "tla_frontier.py"
    jobs = read_training_jobs(path, state=state, local=True)
    assert {(job.job.name, job.seed) for job in jobs} == {
        (family, seed)
        for family in ("scene-medium", "v11-medium")
        for seed in (40903, 40904)
    }
    for job in tla_frontier.training_jobs(state=state):
        settings = tla_frontier.settings(job.config, compare_inputs=True)
        assert job.config.updates == 400
        assert settings.checkpoint_every == 50
        assert settings.checkpoint_weights == "raw"
        assert settings.game_errors.unreadable_threshold == (
            0.01 if job.name == "scene-medium" else 0
        )
        assert job.max_usd == Decimal("4.50")

    runs = (
        _finished_run(tmp_path, updates, name=f"{job}@{seed}", job=job, seed=seed)
        for job, seed, updates in (
            ("scene-medium", 40903, (50, 150, 400)),
            ("v11-medium", 40903, (50,)),
            ("v11-medium", 40904, (50, 400)),
        )
    )
    runs = tuple(runs)
    refs = {
        record.ref.key: (run.job, run.seed, int(record.at["updates"]))
        for run in runs
        for record in run.checkpoints
    }
    (evaluation,) = asked(read_experiment(path).eval, replace(state, runs=runs))
    assert isinstance(evaluation, EvalJob)
    schedules: dict[str, set[int]] = {}
    keys = set()
    for seating in evaluation.tournament.seatings:
        assert seating.seeds == "one"
        (match,) = seating.matches()
        assert match.key not in keys
        keys.add(match.key)
        name, _, _ = seating.name.rpartition(" group ")
        schedules.setdefault(name, set()).add(
            tla_frontier.Pair.model_validate(match.config).deal
        )
        candidate, opponent = match.players
        if "vs-native-v4" in seating.tags:
            assert isinstance(opponent, Code)
            assert code_seat(opponent) == NativeHeuristic(max_actions=64)
            assert opponent.config["version"] == "native-v4"
        if "vs-retained-v11-u50" in seating.tags:
            assert opponent == tla_frontier.V11_U50_ANCHOR
        if "vs-own-u50" in seating.tags:
            assert isinstance(candidate, CheckpointPlayer)
            assert isinstance(opponent, CheckpointPlayer)
            family, seed, update = refs[candidate.checkpoint.key]
            assert update == 400
            assert refs[opponent.checkpoint.key] == (family, seed, 50)

    deals = {pair.deal for pair in tla_frontier.PROTOCOL.pairs[:8]}
    assert schedules == {
        "Scene vs v11 at update 50 seed 40903": {
            pair.deal for pair in tla_frontier.PROTOCOL.pairs
        },
        "scene u400 seed 40903 vs own u50": deals,
        "v11 u400 seed 40904 vs own u50": deals,
        **{
            f"{family} u{update} seed {seed} vs {anchor}": deals
            for family, seed, updates in (
                ("scene", 40903, (50, 150, 400)),
                ("v11", 40903, (50,)),
                ("v11", 40904, (50, 400)),
            )
            for update in updates
            for anchor in ("native-v4", "v11 u50@40902")
        },
    }


def test_scene_parity_scores_each_endpoint_on_crossed_frontier_deals(
    tmp_path: Path,
) -> None:
    experiment = tla_scene_parity.EXPERIMENT
    experiment_file = EXPERIMENTS / f"{experiment}.py"
    smoke, medium = tla_scene_parity.training_jobs()
    assert smoke.config.updates == 10
    assert smoke.seeds == (tla_scene_parity.SMOKE_SEED,)
    settings = tla_frontier.settings(medium.config, compare_inputs=True)
    assert settings.scene is not None
    assert (settings.scene.width, settings.scene.heads, settings.scene.depth) == (
        64,
        4,
        2,
    )
    assert settings.precision == "bf16" and settings.scene.encoder == "gru"
    assert settings.checkpoint_every == 50 and settings.checkpoint_weights == "raw"
    assert settings.collection_rows == settings.learner_rows == 16
    assert smoke.max_usd + len(medium.seeds) * medium.max_usd == Decimal(11)

    runs = tuple(
        _finished_run(
            tmp_path,
            (50, 400),
            name=f"scene-medium@{seed}",
            job="scene-medium",
            seed=seed,
        )
        for seed in medium.seeds
    )
    state = ExperimentState(experiment=experiment, runs=runs)
    (evaluation,) = asked(read_experiment(experiment_file).eval, state)
    by_seed = {run.checkpoints.last.ref.key: run for run in runs}
    counts: Counter[tuple[int, str]] = Counter()
    for seating in evaluation.tournament.seatings:
        assert seating.seeds == "one"
        candidate, opponent = seating.players
        assert isinstance(candidate, CheckpointPlayer)
        run = by_seed[candidate.checkpoint.key]
        tag = seating.tags[0]
        counts[run.seed, tag] += 1
        if tag == "vs-v11-u400":
            assert opponent == tla_scene_parity.CONTROLS[
                medium.seeds.index(run.seed)
            ].player(400)
        if tag == "vs-own-u50":
            assert isinstance(opponent, CheckpointPlayer)
            assert opponent.checkpoint == run.checkpoints.at("updates", 50).last.ref
        if tag == "vs-retained-v11-u50":
            assert opponent == tla_frontier.V11_U50_ANCHOR
    assert counts == {
        (seed, tag): count
        for seed in medium.seeds
        for tag, count in (
            ("vs-v11-u400", 16),
            ("vs-native-v4", 8),
            ("vs-retained-v11-u50", 8),
            ("vs-own-u50", 8),
        )
    }


def test_frontier_keeps_its_recorded_lost_endpoint_without_a_launcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(name: str) -> None:
        raise EtudeError(f"no run '{name}'")

    monkeypatch.setattr(tla_frontier.client, "status", unavailable)
    stored = _finished_run(tmp_path, range(1, 3))
    lost = replace(stored, name="5b7d8fa7b38c", state="running")
    state = ExperimentState(experiment="tla_frontier", runs=(lost, stored))
    closed = tla_frontier.with_launcher_ends(state)
    assert closed.runs[0].state == "failed"
    assert closed.runs[0].checkpoints == lost.checkpoints
    assert closed.runs[1] == stored
    assert lost.state == "running"

    # A run this pass only queues is not asked about: the launcher has no record yet.
    queued = replace(stored, name="unknown-run", state="queued")
    assert tla_frontier.with_launcher_ends(replace(state, runs=(queued,))).runs == (
        queued,
    )

    unknown = replace(lost, name="unknown-run")
    with pytest.raises(EtudeError, match="unknown-run"):
        tla_frontier.with_launcher_ends(replace(state, runs=(unknown,)))


# ---------------------------------------------------------------------------
# Opponent memory: trunks, then both arms of each finished trunk


def test_opponent_memory_declares_trunks_then_both_arms_of_a_finished_trunk(
    tmp_path: Path,
) -> None:
    file = EXPERIMENTS / "opponent_memory.py"
    empty = ExperimentState(experiment="opponent_memory")
    for wide in (False, True):
        given = ("--revision", "HEAD", *(("--size", "wide") if wide else ()))
        trunks = read_training_jobs(file, given, state=empty)
        assert [(request.job.name, request.seed) for request in trunks] == [
            (f"decision-memory-{name}", seed)
            for seed, name in (
                dict.fromkeys(opponent_memory.SEEDS, "wide-trunk")
                if wide
                else opponent_memory.TRUNK_NAMES
            ).items()
        ]
        assert all(request.job.max_attempts == 3 for request in trunks)
    recipe = opponent_memory.settings(opponent_memory.PilotConfig(size="wide"))
    assert (recipe.model.hidden_dim, recipe.model.attention_layers) == (128, 3)
    assert recipe.model.decision_memory == "none"
    assert recipe.observation.max_decision_records == 1024
    assert recipe.learner_transitions == 3_300_000
    assert recipe.learning.decision_schedule.transitions == 3_300_000
    assert (recipe.collection_rows, recipe.learner_rows) == (128, 128)
    for request in trunks:
        # The declared CPU smoke must be a valid recipe of its own.
        smoke = opponent_memory.PilotConfig.model_validate_json(
            request.job.smoke.config
        )
        assert opponent_memory.settings(smoke).learner_transitions == 64
    arm = opponent_memory.settings(opponent_memory.PilotConfig(stage="gru-k1"))
    assert arm.model.decision_memory == "gru"
    assert arm.learner_transitions == 8_800_000

    seed = opponent_memory.SEEDS[0]
    trunk = replace(
        _finished_run(
            tmp_path, range(0, 81, 40), name="trunk", job="decision-memory-trunk-2"
        ),
        seed=seed,
    )
    both = read_training_jobs(
        file, ("--revision", "HEAD"), state=replace(empty, runs=(trunk,))
    )
    arms = [request for request in both if request.job.inputs]
    assert [(request.job.name, request.seed) for request in arms] == [
        (f"decision-memory-control-{seed}", seed),
        (f"decision-memory-gru-k1-{seed}", seed),
    ]
    final = trunk.checkpoints[-1]
    assert {request.job.inputs[0].sha256 for request in arms} == {final.artifact.sha256}
    assert opponent_memory.eval_jobs(empty) == []


def test_opponent_memory_evaluation_draws_every_declared_seating(
    tmp_path: Path,
) -> None:

    runs = tuple(
        replace(
            _finished_run(
                tmp_path, range(0, final + 1, 40), name=f"{prefix}{arm}-{seed}"
            ),
            experiment="opponent_memory",
            seed=seed,
            job=f"decision-memory-{prefix}{arm}",
            launch=f"decision-memory-{prefix}{arm}",
        )
        for seed in opponent_memory.SEEDS
        for prefix in ("", "wide-")
        for arm, final in (("control", 160), ("gru-k1", 200))
    )
    jobs = opponent_memory.eval_jobs(
        ExperimentState(experiment="opponent_memory", runs=runs)
    )
    assert len(jobs) == 1
    seatings = jobs[0].tournament.seatings
    assert jobs[0].tournament.environment.identity == (
        "6d8bfa592ede2a97a25660b028a8bd2af8bbd3a82c835535b7a9595dc4b2ead2"
    )
    assert len(seatings) == 168
    assert jobs[0].max_hours == 3 and jobs[0].max_usd == 4
    curves = [
        panel for panel in opponent_memory.report().evals if isinstance(panel, Curve)
    ]
    # Each seed must remain visible; Etude unions a panel's selections by job.
    for size in ("small", "wide"):
        for seed in opponent_memory.SEEDS:
            curve = next(c for c in curves if size in c.title and str(seed) in c.title)
            assert isinstance(curve.matches, tuple)
            assert {selection.seating for selection in curve.matches} == {
                opponent_memory.seating_name(size, seed, disclosure, "control", point)
                for disclosure in opponent_memory.DISCLOSURES
                for point in (40, 80, 120, "final")
            }
        rankings = {
            panel.matches
            for panel in opponent_memory.report().evals
            if isinstance(panel, Ranking) and size in panel.title
        }
        assert rankings == {
            Matches(tag=f"{size}-control"),
            Matches(tag=f"{size}-heuristic"),
        }
    drawn = {
        selection.seating
        for panel in curves
        for selection in (
            panel.matches if isinstance(panel.matches, tuple) else (panel.matches,)
        )
        if isinstance(selection, Matches)
    }
    heuristic = [seating for seating in seatings if "heuristic" in seating.tags]
    head_to_head = [seating for seating in seatings if seating not in heuristic]
    assert {seating.name for seating in head_to_head} == drawn
    # Against the heuristic, per size, seed and disclosure: both arms' finals
    # (50 deals), and 25-deal curves over control's 0/40/80/120 and GRU's
    # 40/80/120.
    finals = [seating for seating in heuristic if seating.name.endswith("-final")]
    assert (len(finals), len(heuristic)) == (2 * 3 * 2 * 2, 2 * 3 * 2 * 9)
    for seating in heuristic:
        opponent = seating.players[1]
        assert opponent.kind == "code" and opponent.name == "heuristic"
        assert len(seating.configs) == (50 if seating in finals else 25)
    games = sum(len(seating.configs) * seating.games for seating in seatings)
    assert games == 19200 + len(finals) * 200 + (len(heuristic) - len(finals)) * 100
    for seating in head_to_head:
        assert seating.fixed and seating.seeds == "one"
        size, _, seed, *_ = seating.name.split("-")
        prefix = "wide-" if size == "wide" else ""
        first, second = seating.players
        assert first.checkpoint.line == f"{prefix}gru-k1-{seed}"
        opponent = "gru-k1" if "reliance" in seating.tags else "control"
        assert second.checkpoint.line == f"{prefix}{opponent}-{seed}"
        if "control-final" in seating.name:
            assert [player.checkpoint.at["updates"] for player in seating.players] == [
                200,
                160,
            ]
        if "reliance" in seating.tags:
            first, blanked = seating.players
            assert first.checkpoint == blanked.checkpoint
            assert first.key != blanked.key and not first.config
            assert blanked.config == {"blank_decision_memory": True}
    # Stored milestones remain playable while final checkpoints are unavailable.
    running = tuple(replace(run, state="running") for run in runs)
    interiors = opponent_memory.evaluation_matchups(
        ExperimentState(experiment="opponent_memory", runs=running)
    )
    # 36 head-to-heads plus the 84 heuristic-curve seatings.
    assert len(interiors) == 36 + 84
    assert all("final" not in seating.name for seating in interiors)


def test_combined_arm_meets_every_tau_x4_seed_at_matched_updates(
    tmp_path: Path,
) -> None:
    runs = tuple(
        _finished_run(
            tmp_path, range(0, 401, 100), name=f"{job}@{seed}", job=job, seed=seed
        )
        for job, seeds in (("tau-x2-floor-0.002", (1, 2)), ("tau-x4", (1, 2)))
        for seed in seeds
    )
    state = ExperimentState(experiment="fixture", runs=runs)
    by_key = {
        c.key: (run.name, c.at["updates"]) for run in runs for c in run.checkpoints
    }
    pairs = Counter()
    for job in tla_trophies_floor.eval_jobs(state):
        if job.name.startswith(tla_trophies_floor.TREATED_HEAD_TO_HEAD):
            tournament, gaps = Tournament(
                definition=job.tournament, checkpoints=job.recorded().checkpoints
            ).resolve(state.lines)
            assert not gaps
            pairs.update(
                (
                    by_key[m.checkpoint],
                    by_key[m.match.players[1].checkpoint.key],
                    tla_trophies.Deal.model_validate(m.match.config).seed,
                )
                for m in tournament.schedule()
            )
    assert pairs == {
        ((f"tau-x2-floor-0.002@{seed}", update), (f"tau-x4@{rival}", update), deal): 1
        for seed in (1, 2)
        for update in (200, 400)
        for rival in (1, 2)
        for deal in range(40900, 40932)
    }


def test_floor_seed_plays_128_more_deals_on_fresh_pools(tmp_path: Path) -> None:
    runs = (
        _finished_run(
            tmp_path, range(0, 1001, 100), name="tau-x2@2", job="tau-x2", seed=2
        ),
    )
    state = ExperimentState(experiment="fixture", runs=runs)
    jobs = {job.name: job for job in tla_trophies_floor.eval_jobs(state)}
    first = jobs[f"{tla_trophies_floor.SEED_HEURISTIC}-tau-x2"].tournament.seatings
    more = jobs[
        f"{tla_trophies_floor.SEED_HEURISTIC}-{tla_trophies_floor.SEED_MORE}-tau-x2"
    ].tournament.seatings
    deals = [tla_trophies.Deal.model_validate(s.config) for s in first + more]
    pools = [p for d in deals for p in (d.first, d.second)]
    assert len(deals) == 160
    assert sorted(pools) == list(range(320))
    assert len({d.seed for d in deals}) == 160
    assert {s.seeds for s in more} == {"one"}
    more_job = jobs[
        f"{tla_trophies_floor.SEED_HEURISTIC}-{tla_trophies_floor.SEED_MORE}-tau-x2"
    ]
    assert more_job.play_batch is tla_trophies.play_batch
    assert more_job.tournament.rollups == CARD_ROLLUPS
    assert (
        jobs[f"{tla_trophies_floor.SEED_HEURISTIC}-tau-x2"].play_batch
        is tla_trophies.play_batch
    )


def test_fra_vow_curriculum_chains_stages_and_evaluates_all_four_sets(
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace

    from etude.jobs import OutMember

    empty = ExperimentState(experiment="fra_vow_curriculum")
    initial = fra_vow_curriculum.training_jobs(state=empty)
    assert [job.name for job in initial] == ["fra-vow", "curriculum-s1-fdn"]

    def finished_stage(
        name: str, updates: int, *, seed: int = 40902
    ) -> TrainingRunSummary:
        base = _finished_run(
            tmp_path,
            range(0, updates + 1, 100),
            name=f"{name}@{seed}",
            job=name,
            seed=seed,
        )
        milestone = OutMember(
            run=f"fra_vow_curriculum/{name}@{seed}",
            key=f"out/policies/{updates:08d}-learner.safetensors",
            sha256="a" * 64,
            size_bytes=1234,
            uri=f"r2://manabot/jobs/fra_vow_curriculum/{name}@{seed}/out/policies/{updates:08d}-learner.safetensors",
        )
        return replace(base, stored=SimpleNamespace(out=(milestone,)))  # type: ignore[arg-type]

    s1 = finished_stage("curriculum-s1-fdn", 100)
    after_s1 = fra_vow_curriculum.training_jobs(state=replace(empty, runs=(s1,)))
    assert [job.name for job in after_s1] == [
        "fra-vow",
        "curriculum-s1-fdn",
        "curriculum-s2-vow",
    ]
    assert any(inp.name == "start" for inp in after_s1[2].inputs)

    dead_u0 = replace(
        _finished_run(
            tmp_path,
            (0,),
            name="fra-vow@40902",
            job="fra-vow",
            seed=40902,
        ),
        state="failed",
    )
    all_runs = (
        dead_u0,
        finished_stage("fra-vow", 400, seed=40903),
        s1,
        finished_stage("curriculum-s2-vow", 100),
        finished_stage("curriculum-s3-fra", 100),
        finished_stage("curriculum-s4-tla", 100),
    )
    all_jobs = fra_vow_curriculum.training_jobs(state=replace(empty, runs=all_runs))
    assert [job.name for job in all_jobs] == [
        "fra-vow",
        "curriculum-s1-fdn",
        "curriculum-s2-vow",
        "curriculum-s3-fra",
        "curriculum-s4-tla",
    ]
    evals = fra_vow_curriculum.eval_jobs(replace(empty, runs=all_runs))
    names = {job.name for job in evals}
    for pop in ("fra", "vow", "tla", "fdn"):
        assert f"fvc2-{pop}-heur-32-fra-vow" in names
        assert f"fvc2-{pop}-heur-extra-128-fra-vow" in names
        assert f"fvc2-{pop}-heur-32-curriculum-s1-fdn" in names
        assert f"fvc2-{pop}-heur-32-curriculum-s4-tla" in names
        assert f"fvc2-{pop}-heur-extra-128-curriculum-s4-tla" in names
        assert f"fvc2-{pop}-h2h-32-u400" in names
    fra_vow_eval = next(job for job in evals if job.name == "fvc2-fra-heur-32-fra-vow")
    assert dead_u0.checkpoints[0] not in fra_vow_eval.checkpoints
    assert len(fra_vow_eval.checkpoints) == 5
    assert all(job.play_batch is fra_vow_curriculum.play_batch for job in evals)


@pytest.mark.parametrize(
    ("updates", "edges"), [(600, (100, 200, 300, 400)), (400, (66, 133, 200, 266))]
)
def test_four_set_curriculum_blends_and_consolidates(
    updates: int, edges: tuple[int, ...]
) -> None:
    from manabot.recipes import tla_trophy
    from manabot.recipes.builders import REFERENCE_UPDATES
    from manabot.recipes.tla_trophy_cohort import LARGE
    from manabot.training.decks import UniformDecks
    import managym

    jobs = four_set_curriculum.training_jobs(updates=updates)
    assert {job.seeds for job in jobs} == {(40901, 40902)}
    assert {inp.name for inp in jobs[0].inputs} == {
        "fdn_pools.json",
        "vow_pools.json",
        "fra_pools.json",
        "pools.json",
    }
    source = UniformDecks(
        decks=tuple(
            managym.Deck({land: 40}) for land in ("Plains", "Island", "Swamp", "Forest")
        ),
        group_sizes=(1, 1, 1, 1),
        sampling="uniform-independent-v1",
        decklists="closed",
    )
    expected = {
        "uniform-expanding": (
            (1.0, 0.0, 0.0, 0.0),
            (0.5, 0.5, 0.0, 0.0),
            (1 / 3, 1 / 3, 1 / 3, 0.0),
            (0.25,) * 4,
            (0.25,) * 4,
        ),
        "asymmetric-75-25": (
            (1.0, 0.0, 0.0, 0.0),
            (0.25, 0.75, 0.0, 0.0),
            (0.125, 0.125, 0.75, 0.0),
            (1 / 12, 1 / 12, 1 / 12, 0.75),
            (0.25,) * 4,
        ),
    }
    for job in jobs:
        config = job.config
        assert (
            config.updates,
            config.checkpoint_every,
            config.workers,
            config.threads,
        ) == (
            updates,
            100,
            1,
            1,
        )
        schedule = four_set_curriculum.deck_schedule(config.arm, config.updates)
        resolved = tla_trophy.settings(
            config, scene=None, deck_source=source, deck_schedule=schedule
        )
        assert resolved.deck_schedule is schedule
        assert resolved.game_errors.recover_capacity
        assert resolved.deck_source.decklists == "closed"
        rates = resolved.learning.iteration_schedule
        assert (rates.steps, rates.reference_steps) == (
            LARGE.updates,
            REFERENCE_UPDATES,
        )
        assert schedule.groups == ("FDN", "VOW", "FRA", "TLA")
        assert schedule.same_group_prob == 1
        if config.arm == "joint-4set":
            assert (
                active_group_weights(schedule, 1)
                == active_group_weights(schedule, updates)
                == (0.25,) * 4
            )
            continue
        targets = expected[config.arm]
        for i, edge in enumerate(edges):
            assert active_stage(schedule, edge) == i
            assert active_stage(schedule, edge + 1) == i + 1
            assert active_group_weights(schedule, edge) == pytest.approx(targets[i])
            assert active_group_weights(schedule, edge + 1) == pytest.approx(
                [
                    0.9 * a + 0.1 * b
                    for a, b in zip(targets[i], targets[i + 1], strict=True)
                ]
            )
            assert active_group_weights(schedule, edge + 10) == pytest.approx(
                targets[i + 1]
            )
        assert active_group_weights(schedule, updates) == (0.25,) * 4


def _curriculum_state(
    tmp_path: Path,
    arms: Sequence[str],
    updates: int,
) -> ExperimentState:
    runs: list[TrainingRunSummary] = []
    for arm in arms:
        for seed in (40901, 40902):
            run = _finished_run(
                tmp_path,
                range(0, updates + 1, 100),
                name=f"{arm}@{seed}",
                job=arm,
                seed=seed,
            )
            data = RunData(
                experiment=run.experiment,
                name=run.name,
                file=RunRecord(
                    id=run.address,
                    experiment=run.experiment,
                    config=f'{{"updates": {updates}}}',
                ),
                outcome=None,
                checkpoints=run.checkpoints,
                writers=(),
            )
            runs.append(replace(run, stored=data))
    return ExperimentState(experiment="fixture", runs=tuple(runs))


@pytest.mark.parametrize(
    ("file", "arms", "populations", "ladder_updates"),
    [
        (
            "four_set_curriculum",
            four_set_curriculum.ARMS,
            ("fdn", "vow", "fra", "tla"),
            (100, 200, 300, 400, 500, 600),
        ),
        (
            "four_set_curriculum",
            four_set_curriculum.ARMS,
            ("fdn", "vow", "fra", "tla"),
            (100, 200, 300, 400),
        ),
        (
            "tla_nested_curriculum",
            tla_nested_curriculum.ARMS,
            ("tla",),
            (100, 200, 300, 400, 600),
        ),
        (
            "curriculum_2x2",
            curriculum_2x2.ARMS,
            ("fdn", "vow", "fra", "tla"),
            (200, 400, 600),
        ),
    ],
    ids=("four-set-u600", "four-set-u400", "tla-u600", "curriculum_2x2"),
)
def test_deck_curriculum_resolves_endpoint_deals_and_cross_seed_seats(
    tmp_path: Path,
    file: str,
    arms: tuple[str, ...],
    populations: tuple[str, ...],
    ladder_updates: tuple[int, ...],
) -> None:
    from experiments import deck_schedule_eval

    declared = read_experiment(EXPERIMENTS / f"{file}.py")
    assert declared.eval is not None
    assert declared.report is not None
    (score,) = declared.report().scores()
    assert (score.table, score.value) == ("plays", "score")
    updates = ladder_updates[-1]
    state = _curriculum_state(tmp_path, arms, updates)
    declared_jobs = asked(declared.eval, state)
    assert all(len(job.checkpoints) == 1 for job in declared_jobs)
    jobs = {job.name: job for job in declared_jobs}
    assert len(jobs) == len(declared_jobs)
    if file == "curriculum_2x2":
        assert len(jobs) == 192
        assert sum(job.max_usd for job in jobs.values()) == Decimal("14.40")
        assert all(job.workers == 1 for job in jobs.values())
        assert all(
            job.play_batch is deck_schedule_eval.play_batch for job in jobs.values()
        )
        assert all(
            "precision" not in job.tournament.environment.config
            for job in jobs.values()
        )
        assert all(
            seat.config.precision == "bf16"
            for job in jobs.values()
            for seat in job.tournament.seatings
        )
    assert {name.split("-", 1)[0] for name in jobs} == set(populations)
    lines = state.lines
    for population in populations:
        prefix = f"{population}-native-v4-32-"
        ladders = {name: job for name, job in jobs.items() if name.startswith(prefix)}
        assert {
            name: (job.checkpoints[0].run, job.checkpoints[0].at["updates"])
            for name, job in ladders.items()
        } == {
            f"{prefix}{run.name}-u{update}": (run.name, update)
            for run in state.runs
            for update in ladder_updates
        }
        for ladder in ladders.values():
            assert len(ladder.tournament.seatings) == 32
            assert all(
                seat.games == 2
                and isinstance(seat.players[1], Code)
                and seat.players[1].config["version"] == "native-v4"
                and seat.tags == (f"{population}-native-v4",)
                for seat in ladder.tournament.seatings
            )
        for seed in (40901, 40902):
            ladder = ladders[f"{prefix}{arms[0]}@{seed}-u{updates}"]
            (resolved,) = evaluation_group(ladder.lower(state, lines=lines)).evaluations
            assert set(resolved.files) == {ladder.checkpoints[0].key}
            assert len(resolved.matches) == 32
            assert {match.config["seed"] for match in resolved.matches} == {
                seat.config.seed
                for seat in ladder.tournament.seatings
                if isinstance(seat.config, deck_schedule_eval.Deal)
            }
        assert (
            len([n for n in jobs if n.startswith(f"{population}-h2h-")])
            == len(arms) ** 2
        )
        for arm in arms:
            name = f"{population}-h2h-{arm}-40901-vs-{arm}-40902-u{updates}"
            job = jobs[name]
            (resolved,) = evaluation_group(job.lower(state, lines=lines)).evaluations
            assert len(resolved.matches) == 32
            assert {match.config["seed"] for match in resolved.matches} == {
                seat.config.seed
                for seat in ladder.tournament.seatings
                if isinstance(seat.config, deck_schedule_eval.Deal)
            }
            for match in resolved.matches:
                left, right = match.players
                assert isinstance(left, CheckpointPlayer) and isinstance(
                    right, CheckpointPlayer
                )
                assert left.checkpoint.line == f"{arm}@40901"
                assert right.checkpoint.line == f"{arm}@40902"
                assert (
                    left.checkpoint.at["updates"]
                    == right.checkpoint.at["updates"]
                    == updates
                )
            for seed in (40901, 40902):
                extra = jobs[
                    f"{population}-native-v4-extra-128-{arm}-{seed}-u{updates}"
                ]
                assert len(extra.tournament.seatings) == 128
                assert extra.checkpoints[0].at["updates"] == updates
    name = f"tla-h2h-{arms[0]}-40902-vs-{arms[-1]}-40902-u{updates}"
    (resolved,) = evaluation_group(jobs[name].lower(state, lines=lines)).evaluations
    assert len(resolved.matches) == 32
    left, right = resolved.matches[0].players
    assert isinstance(left, CheckpointPlayer) and isinstance(right, CheckpointPlayer)
    assert (left.checkpoint.line, right.checkpoint.line) == (
        f"{arms[0]}@40902",
        f"{arms[-1]}@40902",
    )


def test_curriculum_2x2_training_and_smoke_use_matched_bounded_configs(
    tmp_path: Path,
) -> None:
    from manabot.recipes import tla_trophy
    from manabot.training.decks import UniformDecks
    import managym

    source = UniformDecks(
        decks=(managym.Deck({"Plains": 40}),), sampling="uniform-independent-v1"
    )
    for job in curriculum_2x2.training_jobs():
        assert job.max_attempts == 6
        assert job.max_usd == Decimal("2.0")
        assert job.seeds == (40901, 40902)
        assert len(job.inputs) == 4
        assert job.config.workers == job.config.threads == 1
        assert job.config.updates == 600
        assert job.config.checkpoint_every == 200
        assert job.smoke is not None
        assert job.smoke.workers == job.smoke.threads == 1
        assert job.smoke.updates == job.smoke.checkpoint_every == 1
        assert job.smoke.streams == 2
        smoke = tla_trophy.settings(job.smoke, scene=None, deck_source=source)
        assert smoke.precision == "float32"
        full = tla_trophy.settings(job.config, scene=None, deck_source=source)
        assert full.precision == "bf16"
    run = _finished_run(tmp_path, (0, 1), job="expand-piecewise", seed=40901)
    jobs = curriculum_2x2.eval_jobs(ExperimentState(experiment="fixture", runs=(run,)))
    assert len(jobs) == 4
    for job in jobs:
        (seat,) = job.tournament.seatings
        assert seat.games == 1
        assert seat.config.precision == "float32"
        assert job.workers == 1
        assert job.checkpoints[0].at["updates"] == 1


def test_declared_eval_callbacks_and_seatings_are_canonical(tmp_path: Path) -> None:
    """EvalJob callbacks come from canonical importable modules and seatings are plain JSON."""
    import json

    from pydantic import BaseModel

    run = _finished_run(tmp_path, (0, 100, 200), name="train@1", job="train", seed=1)
    curriculum_arms = {
        "curriculum_2x2": curriculum_2x2.ARMS,
        "four_set_curriculum": four_set_curriculum.ARMS,
        "tla_nested_curriculum": tla_nested_curriculum.ARMS,
    }
    for path in experiment_files(EXPERIMENTS):
        if path.name in NOT_YET_RUNNABLE or path.stem in NOT_YET_RUNNABLE:
            continue
        experiment = read_experiment(path)
        if experiment.eval is None:
            continue
        arms = curriculum_arms.get(path.stem)
        if arms is None:
            state = ExperimentState(experiment=path.stem, runs=(run,))
        else:
            state = _curriculum_state(tmp_path, arms, 600)
        jobs = asked(experiment.eval, state)
        if arms is not None:
            assert jobs, f"{path.name}: curriculum fixture declared no evaluation jobs"
        for job in jobs:
            for attr in ("play", "play_batch"):
                cb = getattr(job, attr, None)
                if cb is None:
                    continue
                assert cb.__module__ not in {"<run_path>", "__main__"}, (
                    f"{path.name}: {job.name}.{attr} defined in {cb.__module__}"
                )
                mod = import_module(cb.__module__)
                assert getattr(mod, cb.__qualname__) is cb
            for seating in job.tournament.seatings:
                if seating.config is not None:
                    if isinstance(seating.config, BaseModel):
                        # A BaseModel with exclude_if fields whose values differ
                        # between Python dump and JSON dump breaks resume equality.
                        assert json.loads(
                            json.dumps(seating.config.model_dump(mode="json"))
                        ) == json.loads(json.dumps(seating.config.model_dump())), (
                            f"{path.name}: {job.name} seating {seating.name} has "
                            "JSON/Python dump drift; pass .model_dump(mode='json')"
                        )
                    else:
                        assert json.loads(json.dumps(seating.config)) == seating.config
