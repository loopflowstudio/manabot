"""Benchmark wider Scene policies on the standing TLA trophy split.

Bench jobs keep the training population, logical minibatch and schedule fixed.
Only the architecture and physical row limits differ. The smoke uses those
same entry points with two streams and scores one held-out crossed deal.
"""

from dataclasses import replace
from decimal import Decimal
from typing import Literal

from etude.eval.records import Benchmark, Seating, checkpoint_player
from etude.jobs import EvalJob, ExperimentState, TrainingJob
from etude.report import Curve, Matches, Report, Score

from manabot.eval.tla_control import training_roots
from manabot.eval.tla_trophy_deals import held_out_deal, play_batch, trophy_environment
from manabot.experiment.setup import machine_setup
from manabot.infra.config import validate_training_model
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import MEDIUM, V2_MEDIUM_40901
from manabot.recipes.tla_trophy_pools import corpus_input
from manabot.scene.config import SceneConfig
from manabot.training.learning import recommended_training_precision
from manabot.training.loops.self_play import SelfPlay
from manabot.training.panels import ML, PERF

BENCH = replace(
    MEDIUM,
    updates=8,
    checkpoint_every=8,
    seeds=(40901,),
    max_hours=0.8,
    max_usd=Decimal("0.375"),
    max_attempts=1,
)


class Config(tla_trophy.Config):
    backend: Literal["torch"] = "torch"
    device: Literal["cpu", "cuda"] = "cuda"
    scene: SceneConfig
    rows: int = 64
    combat_probe_every: Literal[0] = 0


def settings(config: Config) -> SelfPlay:
    base = tla_trophy.settings(config)
    model = validate_training_model(
        base.model.model_copy(
            update={
                "hidden_dim": config.scene.width,
                "num_attention_heads": config.scene.heads,
                "attention_layers": config.scene.depth,
            }
        )
    )
    assert base.game_errors is not None
    return SelfPlay.model_validate(
        {
            **dict(base),
            "model": model,
            "scene": config.scene,
            "precision": recommended_training_precision(config.device, model),
            "checkpoint_learner": False,
            "bucketed_shapes": False,
            "live_tokens": False,
            "collection_rows": config.rows,
            "learner_rows": config.rows,
            "game_errors": base.game_errors.model_copy(
                update={"unreadable_threshold": 0.01}
            ),
        }
    )


def train(config: Config) -> None:
    tla_trophy.train_settings(settings(config), config)


def bench_job(
    scene: SceneConfig, rows: int, revision: str | None
) -> TrainingJob[Config]:
    name = f"bench-w{scene.width}l{scene.depth}-{scene.encoder}-r{rows}-fp32-critic"
    job = tla_trophy.training_job(
        name,
        preset=BENCH,
        train=train,
        config=tla_trophy.preset_config(BENCH, Config, scene=scene, rows=rows),
        smoke=tla_trophy.smoke_config(Config, scene=scene),
        revision=revision,
    )
    # Test this architecture and encoder before entering the update loop.
    setup = (
        (job.setup or "")
        + 'uv run --no-sync python -c "import torch; assert torch.cuda.is_available()"\n'
        + "uv run --no-sync --with pytest==9.0.2 python -m pytest -qs "
        + "tests/training/test_scene_self_play.py "
        + f"-k 'train_mode_collection_and_learner_agree and cuda and w{scene.width}l{scene.depth}-{scene.encoder}'\n"
    )
    return job.model_copy(update={"setup": setup})


def training_jobs(
    revision: str | None = None,
    stage: Literal["bench-a", "bench-b", "bench-encoder-rows"] = "bench-a",
) -> list[TrainingJob[Config]]:
    if stage != "bench-b":
        rows = 64 if stage == "bench-a" else 256
        return [
            bench_job(SceneConfig(160, 5, depth=8, encoder="gru"), rows, revision),
            bench_job(
                SceneConfig(160, 5, depth=8, encoder="transformer"), rows, revision
            ),
        ]
    return [
        bench_job(SceneConfig(160, 5, depth=4), 64, revision),
        bench_job(SceneConfig(256, 4, depth=8), 64, revision),
        bench_job(SceneConfig(384, 6, depth=4), 64, revision),
        bench_job(SceneConfig(384, 6, depth=8), 64, revision),
        bench_job(SceneConfig(384, 6, depth=8, encoder="transformer"), 64, revision),
        bench_job(SceneConfig(384, 6, depth=8), 256, revision),
    ]


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    """Verify that each local smoke produces a playable Scene checkpoint."""
    jobs = []
    for training in training_jobs():
        assert training.smoke is not None
        roots = training_roots(
            state, training.model_copy(update={"config": training.smoke, "smoke": None})
        )
        for run in state.runs:
            if (
                run.seed is None
                or roots.get(run.seed) != {run.line}
                or run.continues is not None
            ):
                continue
            saved = run.checkpoints.at("updates", 1).last
            if run.state != "finished" or saved is None:
                continue
            name = f"{training.name}-smoke-vs-screen-ep2"
            corpus = corpus_input()
            jobs.append(
                EvalJob(
                    play_batch=play_batch,
                    tournament=Benchmark(
                        name=name,
                        environment=trophy_environment(corpus.sha256),
                        seatings=(
                            Seating(
                                name=name,
                                players=(
                                    checkpoint_player(saved.ref),
                                    V2_MEDIUM_40901.player(400),
                                ),
                                config=held_out_deal(0),
                                games=1,
                                seeds="one",
                                tags=("smoke-vs-screen-ep2",),
                            ),
                        ),
                    ),
                    checkpoints=(saved,),
                    inputs=(corpus,),
                    setup=machine_setup(" --extra artifacts --extra evaluation"),
                    extras=("artifacts", "evaluation"),
                    max_hours=0.5,
                    max_attempts=1,
                )
            )
    return jobs


def report() -> Report:
    return Report(
        score=Score(table="plays", value="score", reference=0.5, unit="games"),
        clock="updates",
        evals=(
            Curve(
                title="Smoke replay against screen-ep2",
                matches=Matches(tag="smoke-vs-screen-ep2"),
            ),
        ),
        ml=ML,
        perf=PERF,
    )
