"""Fast M4 Max MLX check of EMA vs raw checkpoints on SwiGLU Scene champions (u1100/u1200/u1400)."""

from decimal import Decimal
from pathlib import Path

from etude.checkpoints import ArtifactRef, CheckpointRecord
from etude.jobs import EvalJob, ExperimentState
from etude.storage import storage_from_uri

from experiments import fdn_vs_fdn_tla as held_out
from experiments.tla_scene_stabilized import NATIVE, against, evaluation, score_panels
from manabot.eval.tla_trophy_deals import scoring_sources
from manabot.infra.provenance import source_bundle_sha256

EMA_TARGETS: tuple[tuple[str, str, str, int, str, int], ...] = (
    (
        "swiglu-p6-u1200-ema",
        "tla_scene_champion_u2000",
        "swiglu-w256l8-p6@40903",
        700,
        "93174bb19795d3a27f2ed3f08568a3585b0bf5093a222674e8b1df9d508b16f0",
        58179640,
    ),
    (
        "swiglu-p6-u1400-ema",
        "tla_scene_champion_u2000",
        "swiglu-w256l8-p6@40903",
        900,
        "97dac7f8e99afc219942d95210b42def6e7d4ce9af571062d0b281db082ed8e8",
        58179640,
    ),
    (
        "swiglu-l12-u1100-ema",
        "tla_scene_champion_u2000",
        "swiglu-w256l12-p4@40903",
        600,
        "b03583b094d01ad6e39abce803146f75e1303027a1188fb63de7ee592a33a5cc",
        72229144,
    ),
    (
        "swiglu-l12-u1400-ema",
        "tla_scene_champion_u2000",
        "swiglu-w256l12-p4@40903",
        900,
        "159fe0ebd4c7173b0d9b674804736b2388e9b541e645eb531f35e2ca14a52e84",
        72229152,
    ),
)


def _load_checkpoints() -> dict[str, CheckpointRecord]:
    store = storage_from_uri("r2://manabot/jobs")
    found: dict[str, CheckpointRecord] = {}
    for label, experiment, run_name, step, sha256, size_bytes in EMA_TARGETS:
        folder = f"{experiment}/{run_name}/"
        raw = store.get(f"{folder}checkpoints/updates-{step}.json")
        record = CheckpointRecord.model_validate_json(raw)
        ema_file = f"out/policies/{step:08d}-ema.safetensors"
        found[label] = record.model_copy(
            update={
                "role": "ema",
                "file": ema_file,
                "folder": folder,
                "artifact": ArtifactRef(
                    uri=store.uri(folder + ema_file),
                    sha256=sha256,
                    size_bytes=size_bytes,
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
        {"ema": checkpoints},
        against(checkpoints, NATIVE),
        deals=64,
    )
    return [
        evaluation(
            "tla-swiglu-ema-vs-raw-64",
            "tla",
            seats,
            files,
            max_usd=Decimal("0.01"),
        )
    ]
