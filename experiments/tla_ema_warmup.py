"""Compare warm EMA and raw policies at the same kickstarted TLA+FDN milestone."""

from pathlib import Path

from etude.eval.records import Benchmark, Environment, Seating, checkpoint_player
from etude.jobs import EvalJob, ExperimentState, TrainingJob
from etude.report import Report, Score
from etude.train.tracking import track

from experiments import fdn_vs_fdn_tla as joint, tla_fdn_epoch_bracket as bracket
from manabot.eval.tla_trophy_deals import scoring_sources, trophy_heuristic
from manabot.experiment.setup import machine_setup
from manabot.infra.provenance import source_bundle_sha256
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import MEDIUM
from manabot.training.loops.self_play import CLOCKS, self_play
from manabot.training.panels import ML, PERF
from manabot.training.report import head_to_head
from manabot.training.state.policy_sources import policy_path

JOB = "w384l8"
DEALS = range(128)
COMPARISONS = (("EMA", "raw"), ("raw", "native-v4"), ("EMA", "native-v4"))


def train(config: bracket.Config) -> None:
    base = bracket.settings(config)
    learning = base.learning.model_copy(
        update={"ema_warmup": True, "kickstart": tla_trophy.kickstart(fade_updates=400)}
    )
    with track(clocks=CLOCKS, config=config) as run:
        settings = base.model_copy(
            update={"learning": learning, "teacher": run.input("teacher")}
        )
        self_play(settings, run, updates=config.updates)
        update = int(run.at("updates"))
        run.checkpoint(run.out / policy_path(update, "ema"), role="ema")


def training_jobs(revision: str | None = None) -> list[TrainingJob[bracket.Config]]:
    baseline = {"epochs": 1, "rate_multiplier": 1}
    return [
        tla_trophy.training_job(
            JOB,
            preset=MEDIUM,
            train=train,
            config=tla_trophy.preset_config(MEDIUM, bracket.Config, **baseline),
            smoke=tla_trophy.smoke_config(bracket.Config, **baseline),
            revision=revision,
            inputs=(joint.corpus_input("fdn"), tla_trophy.teacher_input()),
        )
    ]


def seat_name(
    pop: joint.Population, comparison: tuple[str, str], seed: int, index: int
) -> str:
    return (
        f"{pop.upper()} {comparison[0]} vs {comparison[1]} seed {seed} deal {index + 1}"
    )


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    jobs = []
    heuristic = trophy_heuristic("native-v4")
    for run in state.runs:
        if run.launch != JOB or run.seed not in MEDIUM.seeds:
            continue
        endpoint = {c.role: c for c in run.checkpoints.at("updates", MEDIUM.updates)}
        if "policy" not in endpoint or "ema" not in endpoint:
            continue
        players = {
            "raw": checkpoint_player(endpoint["policy"].ref),
            "EMA": checkpoint_player(endpoint["ema"].ref),
            "native-v4": heuristic,
        }
        files = source_bundle_sha256([*scoring_sources(), Path(joint.__file__)])
        for pop in joint.POPULATIONS:
            corpus = joint.corpus_input(pop)
            jobs.append(
                EvalJob(
                    play_batch=joint.play_batch,
                    tournament=Benchmark(
                        name=f"ema-warmup-{pop}-{run.seed}",
                        environment=Environment(
                            name=f"ema-warmup-{pop}",
                            files=files,
                            config={"pools": corpus.sha256, "precision": "bf16"},
                        ),
                        seatings=tuple(
                            Seating(
                                name=seat_name(pop, comparison, run.seed, i),
                                players=(
                                    players[comparison[0]],
                                    players[comparison[1]],
                                ),
                                config=joint.held_out_deal(pop, i, "bf16"),
                                seeds="one",
                                games=1,
                            )
                            for comparison in COMPARISONS
                            for i in DEALS
                        ),
                    ),
                    inputs=(corpus,),
                    extras=("artifacts", "evaluation", "mlx"),
                    setup=machine_setup(
                        " --extra artifacts --extra evaluation --extra mlx"
                    ),
                    max_hours=12,
                    max_attempts=2,
                )
            )
    return jobs


def report() -> Report:
    return Report(
        clock="updates",
        score=Score(
            table="plays", value="score", unit="games", reference=0.5, range=(0, 1)
        ),
        evals=tuple(
            head_to_head(
                f"{pop.upper()} held out, {comparison[0]} vs {comparison[1]}, seed {seed}",
                [seat_name(pop, comparison, seed, i) for i in DEALS],
            )
            for pop in joint.POPULATIONS
            for comparison in COMPARISONS
            for seed in MEDIUM.seeds
        ),
        ml=ML,
        perf=PERF,
    )
