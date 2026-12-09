"""Fast M4 Max MLX learning curve (u600..u1300) to check whether swiglu-w256l8-p6 is plateauing at u1400."""

from decimal import Decimal
from pathlib import Path

from etude.checkpoints import CheckpointRecord
from etude.jobs import EvalJob, ExperimentState
from etude.storage import storage_from_uri

from experiments import fdn_vs_fdn_tla as held_out
from experiments.tla_scene_stabilized import NATIVE, against, evaluation, score_panels
from manabot.eval.tla_trophy_deals import scoring_sources
from manabot.infra.provenance import source_bundle_sha256

CURVE_POINTS: tuple[tuple[str, str, str, int], ...] = (
    ("swiglu-p6-u600", "tla_scene_champion_u2000", "swiglu-w256l8-p6@40903", 100),
    ("swiglu-p6-u800", "tla_scene_champion_u2000", "swiglu-w256l8-p6@40903", 300),
    ("swiglu-p6-u1000", "tla_scene_champion_u2000", "swiglu-w256l8-p6@40903", 500),
    ("swiglu-p6-u1200", "tla_scene_champion_u2000", "swiglu-w256l8-p6@40903", 700),
    ("swiglu-p6-u1300", "tla_scene_champion_u2000", "swiglu-w256l8-p6@40903", 800),
    ("swiglu-l12-u800", "tla_scene_champion_u2000", "swiglu-w256l12-p4@40903", 300),
    ("swiglu-l12-u1100", "tla_scene_champion_u2000", "swiglu-w256l12-p4@40903", 600),
    ("relu-w384-u800", "tla_scene_champion_u2000", "relu-w384l8-p4@40903", 300),
    ("relu-w384-u1100", "tla_scene_champion_u2000", "relu-w384l8-p4@40903", 600),
)


def _load_checkpoints() -> dict[str, CheckpointRecord]:
    store = storage_from_uri("r2://manabot/jobs")
    found: dict[str, CheckpointRecord] = {}
    for label, experiment, run_name, update in CURVE_POINTS:
        folder = f"{experiment}/{run_name}/"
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
        [*scoring_sources(), Path(held_out.__file__).resolve()]
    )
    seats = score_panels(
        "tla",
        {"curve": checkpoints},
        against(checkpoints, NATIVE),
        deals=64,
    )
    return [
        evaluation(
            "tla-p6-learning-curve-64",
            "tla",
            seats,
            files,
            max_usd=Decimal("0.01"),
        )
    ]
