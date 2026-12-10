"""Fast 4-set (FDN/VOW/FRA/TLA) M4 Max MLX eval of completed E3 curriculum_2x2 checkpoints."""

from decimal import Decimal
from pathlib import Path

import managym
from etude.checkpoints import CheckpointRecord
from etude.eval.records import Benchmark, CheckpointSlot, Environment, Seating
from etude.jobs import EvalJob, ExperimentState
from etude.storage import storage_from_uri

from experiments import deck_schedule_eval
from experiments.deck_schedule_eval import Deal, play_batch
from experiments.four_set_curriculum import DEAL_SEEDS, POPULATIONS, corpus_input
from manabot.eval.card_metrics import CARD_ROLLUPS
from manabot.eval.tla_trophy_deals import scoring_sources, trophy_heuristic
from manabot.experiment.setup import machine_setup
from manabot.infra.provenance import source_bundle_sha256
from manabot.sim.heuristic import HEURISTIC_VERSION


def _held_out_deal(population: str, index: int, update: int) -> Deal:
    return Deal(
        population=population,
        first=2 * index,
        second=2 * index + 1,
        seed=DEAL_SEEDS[population] + index,
        precision="float32" if update == 1 else "bf16",
    )

TARGETS: tuple[tuple[str, str, int], ...] = (
    ("flat-all-40901-u400", "flat-all@40901", 400),
    ("flat-all-40901-u600", "flat-all@40901", 600),
    ("expand-set-40902-u400", "expand-set@40902", 400),
    ("expand-set-40902-u600", "expand-set@40902", 600),
    ("expand-archetype-40901-u400", "expand-archetype@40901", 400),
    ("expand-piecewise-40902-u400", "expand-piecewise@40902", 400),
)


def _load_checkpoints() -> dict[str, CheckpointRecord]:
    store = storage_from_uri("r2://manabot/jobs")
    found: dict[str, CheckpointRecord] = {}
    for label, run_name, update in TARGETS:
        folder = f"curriculum_2x2/{run_name}/"
        raw = store.get(f"{folder}checkpoints/updates-{update}.json")
        record = CheckpointRecord.model_validate_json(raw)
        if record.file is None:
            continue
        found[label] = record.model_copy(
            update={
                "folder": folder,
                "artifact": record.artifact.model_copy(
                    update={"uri": store.uri(folder + record.file)}
                ),
            }
        )
    return found


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    del state
    checkpoints = _load_checkpoints()
    if not checkpoints:
        return []
    files = source_bundle_sha256(
        [*scoring_sources(), Path(deck_schedule_eval.__file__).resolve()]
    )
    heuristic = trophy_heuristic(HEURISTIC_VERSION)
    card_digest = managym.world_identity()["card_digest"]
    jobs: list[EvalJob] = []
    for population in POPULATIONS:
        prefix = population.lower()
        environment = Environment(
            name=f"e3-early-{prefix}",
            files=files,
            config={
                "population": population,
                "pools": corpus_input(population).sha256,
                "heuristic_version": HEURISTIC_VERSION,
                "card_digest": card_digest,
            },
        )
        for label, checkpoint in checkpoints.items():
            update = int(checkpoint.at["updates"])
            jobs.append(
                EvalJob(
                    play_batch=play_batch,
                    checkpoints=(checkpoint,),
                    tournament=Benchmark(
                        name=f"{prefix}-{label}-32",
                        environment=environment,
                        seatings=tuple(
                            Seating(
                                name=f"{prefix}-{label} deal {i + 1}",
                                players=(CheckpointSlot(), heuristic),
                                config=_held_out_deal(population, i, update),
                                games=1,
                                tags=(f"{prefix}-native-v4",),
                            )
                            for i in range(32)
                        ),
                        rollups=CARD_ROLLUPS,
                    ),
                    inputs=(corpus_input(population),),
                    setup=machine_setup(" --extra artifacts --extra evaluation"),
                    extras=("artifacts", "evaluation"),
                    workers=1,
                    max_hours=2.0,
                    max_usd=Decimal("0.01"),
                    max_attempts=1,
                )
            )
    return jobs
