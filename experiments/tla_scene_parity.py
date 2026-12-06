"""Compare the parity-aligned Scene policy with the retained R11 v11 arms."""

from decimal import Decimal

from etude.eval.records import Seating, checkpoint_player
from etude.jobs import EvalJob, ExperimentState, TrainingJob
from etude.report import Curve, Matches, Report, Score, markdown_file

from experiments import tla_frontier as frontier
from manabot.eval.tla_trophy_deals import trophy_heuristic
from manabot.experiment.setup import machine_setup
from manabot.recipes.tla_trophy_cohort import ControlCheckpoint, ControlRun
from manabot.training.panels import ML, PERF

EXPERIMENT = "tla_scene_parity"
SMOKE_SEED = 50901
SEEDS = (50903, 50904)
R11 = "256cd61df1c6ab4571a8629df4fe3f392ad61fa8"
CONTROLS = (
    ControlRun(
        frontier.MEDIUM_INPUT_RERUN,
        "v11-medium@40903",
        40903,
        R11,
        "mtg344-l4-bf29cfe8844e",
        1,
        (
            ControlCheckpoint(
                400,
                3937.611061510397,
                "1ada9817e6456ae70c0b7011616da6561d7fd7f4de03b01de259d0f63968a632",
                14415570,
            ),
        ),
    ),
    ControlRun(
        frontier.MEDIUM_INPUT_RERUN,
        "v11-medium@40904",
        40904,
        R11,
        "mtg344-l4-3f87048138c8",
        1,
        (
            ControlCheckpoint(
                400,
                5204.28028477123,
                "939434ad4f8feece115d056b517e3a90154a48651b138f7378b94c62a5c7a82d",
                14415562,
            ),
        ),
    ),
)


def training_jobs(revision: str = "HEAD") -> list[TrainingJob[frontier.FrontierConfig]]:
    setup = machine_setup(" --extra artifacts")
    config = frontier.FrontierConfig(
        size=frontier.SMALL,
        updates=400,
        streams=16,
        policy_input="scene",
        checkpoint_every=50,
        checkpoint_weights="raw",
        unreadable_threshold=0.01,
    )
    medium = TrainingJob(
        name="scene-medium",
        train=frontier.train_input_comparison,
        config=config,
        smoke=config.model_copy(
            update={"device": "cpu", "updates": 1, "workers": 2, "streams": 2}
        ),
        seeds=SEEDS,
        repo=str(frontier.ROOT),
        revision=revision,
        setup=setup,
        max_hours=6,
        max_usd=Decimal("5.00"),
        max_attempts=1,
    )
    smoke = medium.model_copy(
        update={
            "name": "scene-smoke",
            "config": config.model_copy(update={"updates": 10, "checkpoint_every": 10}),
            "seeds": (SMOKE_SEED,),
            "max_hours": 0.5,
            "max_usd": Decimal("1.00"),
            "max_attempts": 2,
            "setup": setup
            + "uv run --no-sync --with pytest==9.0.2 python -m pytest -qs "
            "tests/training/test_scene_self_play.py -k 'train_mode_collection_and_learner_agree and w64l2-gru and cpu'\n",
        }
    )
    return [smoke, medium]


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    protocol = frontier.PROTOCOL
    anchors = protocol.model_copy(update={"pairs": protocol.pairs[:8]})
    matchups: list[Seating] = []
    for seed, control in zip(SEEDS, CONTROLS, strict=True):
        run = frontier.one_run(state, "scene-medium", seed=seed)
        if run is None:
            continue
        endpoint = run.checkpoints.at("updates", 400).last
        first = run.checkpoints.at("updates", 50).last
        if endpoint is None or first is None:
            continue
        candidate = checkpoint_player(endpoint.ref)
        for label, tag, opponent, deals in (
            (f"v11 u400@{control.seed}", "vs-v11-u400", control.player(400), protocol),
            ("native-v4", "vs-native-v4", trophy_heuristic("native-v4"), anchors),
            ("v11 u50@40902", "vs-retained-v11-u50", frontier.V11_U50_ANCHOR, anchors),
            ("own u50", "vs-own-u50", checkpoint_player(first.ref), anchors),
        ):
            matchups.extend(
                frontier.paired_matchup(
                    f"Scene u400 seed {seed} vs {label}",
                    (candidate, opponent),
                    tag,
                    deals,
                    seeds="one",
                )
            )
    jobs = frontier.evaluation_jobs(
        state.experiment,
        frontier.environment(protocol, state.experiment, "scene-parity-retained-v11"),
        matchups,
    )
    return [job.model_copy(update={"max_usd": Decimal("1.00")}) for job in jobs]


def report() -> Report:
    return Report(
        title="Parity-aligned Scene versus v11 on TLA",
        summary=(
            "Fixing stale printing vectors restored the tested BF16 parity, "
            "but Scene took 1.575–1.981× the matched v11 active time to reach u400."
        ),
        tier="experiment",
        verdict="kept",
        tags=("scene", "tla", "parity", "bf16", "l4"),
        revisit=(
            "Compare strength on deck-disjoint deals with same-host timing and denser checkpoints.",
        ),
        lead=Curve(
            title="Scene versus matched v11 at update 400",
            matches=tuple(
                Matches(tag=f"Scene-u400-seed-{seed}-vs-v11-u400@{control.seed}")
                for seed, control in zip(SEEDS, CONTROLS, strict=True)
            ),
            caption="Scene scored 46.9% and 60.9% in its two matched v11 duels but took longer to reach update 400.",
        ),
        body=markdown_file("reports/tla_scene_parity.md"),
        score=Score(table="games", value="score", reference=0.5, unit="games"),
        clock="updates",
        evals=tuple(
            Curve(
                title=f"Scene {seed} vs {opponent}",
                matches=Matches(
                    tag=f"Scene-u400-seed-{seed}-vs-{opponent.replace(' ', '-')}"
                ),
            )
            for seed, control in zip(SEEDS, CONTROLS, strict=True)
            for opponent in (
                f"v11 u400@{control.seed}",
                "native-v4",
                "v11 u50@40902",
                "own u50",
            )
        ),
        ml=ML,
        perf=PERF,
    )
