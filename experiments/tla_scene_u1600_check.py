"""Fast 64-deal M4 Max MLX check of swiglu-p6@u1600, swiglu-l12@u1600, and swiglu-w384l8-p4@u1000."""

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
    ("swiglu-w256l8-p6-u1600", "tla_scene_next_wave", "swiglu-w256l8-p6-u2400@40903", 200),
    ("swiglu-w256l12-p4-u1600", "tla_scene_next_wave", "swiglu-w256l12-p4-u2400@40903", 200),
    ("swiglu-w384l8-p4-u1000", "tla_scene_next_wave", "swiglu-w384l8-p4-u2000@40903", 300),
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
        {"u1600": checkpoints},
        against(checkpoints, NATIVE),
        deals=64,
    )
    return [
        evaluation(
            "tla-scene-u1600-check-64",
            "tla",
            seats,
            files,
            max_usd=Decimal("0.01"),
        )
    ]
