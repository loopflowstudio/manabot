"""160-deal vs native-v4 + 64-deal direct H2H M4 Max MLX showdown at exact u2000."""

from decimal import Decimal
from pathlib import Path

from etude.checkpoints import CheckpointRecord
from etude.jobs import EvalJob, ExperimentState
from etude.storage import storage_from_uri

from experiments import fdn_vs_fdn_tla as held_out
from experiments.tla_scene_stabilized import NATIVE, against, evaluation, score_panels
from manabot.eval.tla_trophy_deals import scoring_sources
from manabot.infra.provenance import source_bundle_sha256

CHAMPIONS: tuple[tuple[str, str, str, int], ...] = (
    ("swiglu-w256l12-p4-u2000", "tla_scene_next_wave", "swiglu-w256l12-p4-u2400@40903", 600),
    ("swiglu-w256l8-p6-u2000", "tla_scene_next_wave_r2", "swiglu-w256l8-p6-u1600-to-2400@40903", 400),
)


def _load_checkpoints() -> dict[str, CheckpointRecord]:
    store = storage_from_uri("r2://manabot/jobs")
    found: dict[str, CheckpointRecord] = {}
    for label, experiment, run_name, update in CHAMPIONS:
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
    vs_native = score_panels(
        "tla",
        {"u2000": checkpoints},
        against(checkpoints, NATIVE),
        deals=160,
    )
    h2h = score_panels(
        "tla",
        {"u2000-h2h": checkpoints},
        [("swiglu-w256l12-p4-u2000", "swiglu-w256l8-p6-u2000")],
        deals=64,
    )
    return [
        evaluation(
            "tla-u2000-showdown-160",
            "tla",
            (*vs_native, *h2h),
            files,
            max_usd=Decimal("0.01"),
        )
    ]
