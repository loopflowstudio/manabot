"""160-deal M4 Max MLX eval of swiglu-w256l8-p6@u2400 (+ 64-deal H2H vs u2000) & w384l8-p6@u1100."""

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
    ("swiglu-w256l8-p6-u2000", "tla_scene_next_wave_r2", "swiglu-w256l8-p6-u1600-to-2400@40903", 400),
    ("swiglu-w256l8-p6-u2400", "tla_scene_next_wave_r2", "swiglu-w256l8-p6-u1600-to-2400@40903", 800),
    ("swiglu-w384l8-p6-u1100", "tla_scene_next_wave", "swiglu-w384l8-p6@40903", 1100),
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
    c2400 = {"swiglu-w256l8-p6-u2400": checkpoints["swiglu-w256l8-p6-u2400"]}
    c1100 = {"swiglu-w384l8-p6-u1100": checkpoints["swiglu-w384l8-p6-u1100"]}
    vs_native_2400 = score_panels("tla", {"u2400": c2400}, against(c2400, NATIVE), deals=160)
    vs_native_1100 = score_panels("tla", {"w384p6": c1100}, against(c1100, NATIVE), deals=64)
    h2h = score_panels(
        "tla",
        {"u2400-h2h": checkpoints},
        [("swiglu-w256l8-p6-u2400", "swiglu-w256l8-p6-u2000")],
        deals=64,
    )
    return [
        evaluation(
            "tla-scene-u2400-showdown-160",
            "tla",
            (*vs_native_2400, *vs_native_1100, *h2h),
            files,
            max_usd=Decimal("0.01"),
        )
    ]
