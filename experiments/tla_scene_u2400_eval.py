"""160-deal M4 Max MLX eval of swiglu-w256l8-p6@u2400 (+ 64-deal H2H vs u2000) & w384l8-p6@u1100."""

from decimal import Decimal
from pathlib import Path

from etude.checkpoints import CheckpointRecord
from etude.jobs import EvalJob, ExperimentState
from etude.storage import storage_from_uri

from experiments import fdn_vs_fdn_tla as held_out
from experiments.tla_scene_stabilized import NATIVE, against, evaluation, pairs, score_panels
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
    jobs: list[EvalJob] = []
    if "swiglu-w256l8-p6-u2400" in checkpoints:
        c2400 = {"swiglu-w256l8-p6-u2400": checkpoints["swiglu-w256l8-p6-u2400"]}
        jobs.append(
            evaluation(
                "tla-scene-p6-u2400-160",
                "tla",
                score_panels("tla", {"u2400": c2400}, against(c2400, NATIVE), deals=160),
                files,
                max_usd=Decimal("0.01"),
            )
        )
    if "swiglu-w256l8-p6-u2000" in checkpoints and "swiglu-w256l8-p6-u2400" in checkpoints:
        h2h = {
            "swiglu-w256l8-p6-u2400": checkpoints["swiglu-w256l8-p6-u2400"],
            "swiglu-w256l8-p6-u2000": checkpoints["swiglu-w256l8-p6-u2000"],
        }
        jobs.append(
            evaluation(
                "tla-scene-p6-u2400-vs-u2000-64",
                "tla",
                score_panels("tla", {"u2400h2h": h2h}, pairs(h2h), deals=64),
                files,
                max_usd=Decimal("0.01"),
            )
        )
    if "swiglu-w384l8-p6-u1100" in checkpoints:
        c1100 = {"swiglu-w384l8-p6-u1100": checkpoints["swiglu-w384l8-p6-u1100"]}
        jobs.append(
            evaluation(
                "tla-scene-w384p6-u1100-64",
                "tla",
                score_panels("tla", {"w384p6": c1100}, against(c1100, NATIVE), deals=64),
                files,
                max_usd=Decimal("0.01"),
            )
        )
    return jobs
