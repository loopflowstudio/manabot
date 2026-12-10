"""64-deal M4 Max MLX eval of E2 tla_nested_curriculum_v4 (jace-nested-pool vs color-pair-ramp vs flat-full)."""

from decimal import Decimal
from pathlib import Path

from etude.checkpoints import CheckpointRecord
from etude.jobs import EvalJob, ExperimentState
from etude.storage import storage_from_uri

from experiments import fdn_vs_fdn_tla as held_out
from experiments.tla_scene_stabilized import NATIVE, against, evaluation, score_panels
from manabot.eval.tla_trophy_deals import scoring_sources
from manabot.infra.provenance import source_bundle_sha256

TARGETS: tuple[tuple[str, str, int], ...] = (
    ("flat-full-40901-u200", "flat-full@40901", 200),
    ("flat-full-40901-u400", "flat-full@40901", 400),
    ("flat-full-40901-u600", "flat-full@40901", 600),
    ("jace-40901-u200", "jace-nested-pool@40901", 200),
    ("jace-40901-u400", "jace-nested-pool@40901", 400),
    ("jace-40901-u600", "jace-nested-pool@40901", 600),
    ("jace-40902-u500", "jace-nested-pool@40902", 500),
    ("cpr-40901-u200", "color-pair-ramp@40901", 200),
    ("cpr-40901-u400", "color-pair-ramp@40901", 400),
    ("cpr-40901-u600", "color-pair-ramp@40901", 600),
    ("cpr-40902-u600", "color-pair-ramp@40902", 600),
)


def _load_checkpoints() -> dict[str, CheckpointRecord]:
    store = storage_from_uri("r2://manabot/jobs")
    found: dict[str, CheckpointRecord] = {}
    for label, run_name, update in TARGETS:
        folder = f"tla_nested_curriculum_v4/{run_name}/"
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
        {"e2": checkpoints},
        against(checkpoints, NATIVE),
        deals=64,
    )
    return [
        evaluation(
            "tla-e2-jace-64",
            "tla",
            seats,
            files,
            max_usd=Decimal("0.01"),
        )
    ]
