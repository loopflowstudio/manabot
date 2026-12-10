"""Local M4 Max MLX evaluation of the compiled u500 Scene matrix and u1400 champions."""

from decimal import Decimal
from pathlib import Path

from etude.checkpoints import CheckpointRecord
from etude.jobs import EvalJob, ExperimentState
from etude.storage import storage_from_uri

from experiments import fdn_vs_fdn_tla as held_out
from experiments.tla_scene_stabilized import NATIVE, against, evaluation, score_panels
from manabot.eval.tla_trophy_deals import scoring_sources
from manabot.infra.provenance import source_bundle_sha256

TARGETS: tuple[tuple[str, str, str, int], ...] = (
    ("relu-w256l8-p2-u500", "tla_scene_compiled_relu", "scene-w256l8-p2@40903", 500),
    ("relu-w256l8-p4-u500", "tla_scene_compiled_relu_v2", "scene-w256l8-p4@40903", 500),
    ("relu-w256l8-p6-u500", "tla_scene_compiled_relu", "scene-w256l8-p6@40903", 500),
    ("relu-w256l12-p4-u500", "tla_scene_compiled_relu", "scene-w256l12-p4@40903", 500),
    ("relu-w384l8-p4-u500", "tla_scene_compiled_relu", "scene-w384l8-p4@40903", 500),
    ("swiglu-w256l8-p2-u500", "tla_scene_compiled_swiglu_v2", "scene-w256l8-p2@40903", 500),
    ("swiglu-w256l8-p4-u425", "tla_scene_compiled_swiglu_v2", "scene-w256l8-p4@40903", 425),
    ("swiglu-w256l8-p6-u500", "tla_scene_compiled_swiglu_v2", "scene-w256l8-p6@40903", 500),
    ("swiglu-w256l12-p4-u500", "tla_scene_compiled_swiglu_v2", "scene-w256l12-p4@40903", 500),
    ("swiglu-w384l8-p4-u500", "tla_scene_compiled_swiglu_v2", "scene-w384l8-p4@40903", 500),
    ("v11-w384l8-u500", "tla_scene_compiled_swiglu", "v11-w384l8-control@40903", 500),
    ("relu-w384l8-p4-u1400", "tla_scene_champion_u2000", "relu-w384l8-p4@40903", 900),
    ("swiglu-w256l8-p6-u1400", "tla_scene_champion_u2000", "swiglu-w256l8-p6@40903", 900),
    ("swiglu-w256l12-p4-u1400", "tla_scene_champion_u2000", "swiglu-w256l12-p4@40903", 900),
)


def _load_checkpoints() -> dict[str, CheckpointRecord]:
    store = storage_from_uri("r2://manabot/jobs")
    found: dict[str, CheckpointRecord] = {}
    for label, experiment, run_name, update in TARGETS:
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
        {"compiled": checkpoints},
        against(checkpoints, NATIVE),
        deals=32,
    )
    return [
        evaluation(
            "tla-compiled-matrix-32",
            "tla",
            seats,
            files,
            max_usd=Decimal("0.01"),
        )
    ]
