"""Score Scene card frames on TLA deals using the paired arena and Command replay."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache, partial
import os
from pathlib import Path
from typing import Any

from etude.checkpoints import CheckpointRef
from etude.eval.records import Match
from etude.eval.result import Emit
import numpy as np

from manabot.eval.agent_loader import (
    EvalTarget,
    Logits,
    clear_backend_cache,
    load_with_precision,
    torch_model_logits,
    validate_eval_precision,
)
from manabot.eval.agents import (
    PolicyCache,
    UnadmittedPolicyRows,
    read_checkpoint_inputs,
)
from manabot.eval.batch_play import play_deals
from manabot.eval.pairing import PairingSpec
from manabot.eval.tla_trophy_deals import Deal, held_out_pairing
from manabot.policy.checkpoint import read_metadata
from manabot.policy.prepare import Prepared
from manabot.recipes.tla_trophy_pools import corpus_input, corpus_path
from manabot.scene.checkpoint import (
    SceneCheckpoint,
    SceneVocabulary,
    bind_scene_checkpoint,
)
from manabot.scene.evaluation import SceneSpec, read_scene_input
from manabot.scene.input import Vocabulary, Word, prepare_rows, program_vocabulary
from manabot.scene.rows import PackedScenes, SceneRows
from manabot.sim.registration import EvalPrecision
import managym

ARENA = "tla-scene-object-stats"
V1_REVISION = "50dd3c8fa900ed19ac9eb83c36eefa7c19950498"


# compatibility: remove in 0.4.0 (scene-v1-layout)
@cache
def v1_vocabulary() -> tuple[Word, Vocabulary]:
    current = program_vocabulary()
    object_kind = next(
        kind
        for kind, fields in current.column_kinds.items()
        if fields[0].name == "zone"
    )
    return object_kind, replace(
        current,
        column_kinds=current.column_kinds
        | {object_kind: current.column_kinds[object_kind][:20]},
        columns=current.columns | {object_kind: current.columns[object_kind][:20]},
    )


# compatibility: remove in 0.4.0 (scene-v1-layout)
def v1_rows(rows: SceneRows) -> SceneRows:
    """Reconstruct the writer's columns after checking graph membership and joins."""
    kind, vocabulary = v1_vocabulary()
    fields = [column.name for column in vocabulary.column_kinds[kind]]
    current = [column.name for column in program_vocabulary().column_kinds[kind]]
    outside = current.index("outside")
    zone, power, toughness = map(fields.index, ("zone", "power", "toughness"))
    battlefield = int(managym.ZoneEnum.BATTLEFIELD) + 1

    def objects(nodes: np.ndarray) -> np.ndarray:
        return (nodes["kind"] == kind[0]) & (nodes["value"] == kind[1])

    def repack(batch: PackedScenes) -> PackedScenes:
        nodes = batch.nodes.copy()
        cards = objects(nodes)
        source = nodes["value_start"].copy()
        widths = nodes["value_end"] - source
        widths[cards] = len(fields)
        ends = np.cumsum(widths, dtype=np.int32)
        starts = ends - widths
        values = batch.values[
            np.arange(widths.sum()) + np.repeat(source - starts, widths)
        ]
        off_board = starts[cards & (batch.values[source + zone] != battlefield)]
        values[off_board + power] = 0
        values[off_board + toughness] = 0
        nodes["value_start"], nodes["value_end"] = starts, ends
        return replace(batch, nodes=nodes, values=values)

    failed = []
    for index, scene in enumerate(rows.scenes):
        starts = scene.nodes["value_start"][objects(scene.nodes)]
        if (
            scene.bounds["joins_remembered_library"]
            or (scene.batch.values[starts + outside] != 0).any()
        ):
            failed.append(index)
    if failed:
        raise UnadmittedPolicyRows(
            tuple(failed),
            "Scene v1 scoring requires the writer's node membership and joins",
        )

    batches: dict[int, PackedScenes] = {}
    selections = []
    for scene in rows.scenes:
        key = id(scene.batch)
        if key not in batches:
            batches[key] = repack(scene.batch)
        selections.append(replace(scene, batch=batches[key]))
    return SceneRows(tuple(selections), rows.action_capacity)


# compatibility: remove in 0.4.0 (scene-v1-layout)
@dataclass(frozen=True)
class SceneV1Spec(SceneSpec):
    def prepare(self, rows: SceneRows) -> Prepared[np.ndarray]:
        _, vocabulary = v1_vocabulary()
        return prepare_rows(
            v1_rows(rows), vocabulary, encoder=self.model.encoder, prepare_cards=False
        )


# compatibility: remove in 0.4.0 (scene-v1-layout)
def read_scoring_scene(
    path: Path,
    record: Mapping[str, Any],
) -> tuple[SceneCheckpoint, SceneSpec]:
    if (record.get("source") or {}).get("commit") != V1_REVISION:
        return read_scene_input(path, record)
    _, vocabulary = v1_vocabulary()
    checkpoint = bind_scene_checkpoint(
        path, record, SceneVocabulary.from_vocabulary(vocabulary).columns
    )
    return checkpoint, SceneV1Spec(checkpoint.model, checkpoint.space)


# compatibility: remove in 0.4.0 (scene-v1-layout)
def load_scoring_policy(
    ref: CheckpointRef, precision: EvalPrecision, *, device: EvalTarget
) -> Logits:
    record = read_metadata(ref.path)
    if (
        record.get("policy_input") != "scene"
        or (record.get("source") or {}).get("commit") != V1_REVISION
    ):
        return load_with_precision(ref, precision, device=device)
    import torch

    from manabot.backends.torch.checkpoint import restore_scene_policy

    if device == "mlx":
        raise ValueError("Scene checkpoints require Torch and cannot use MLX")
    validate_eval_precision(device, precision)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    checkpoint, _ = read_scoring_scene(ref.path, record)
    _, vocabulary = v1_vocabulary()
    model = restore_scene_policy(checkpoint, vocabulary=vocabulary).to(device)
    logits = torch_model_logits(model, precision, torch.device(device))

    def forward(batch: Prepared[np.ndarray]) -> np.ndarray:
        return np.where(batch.legal, logits(batch), -np.inf)

    return forward


# compatibility: remove in 0.4.0 (scene-v1-layout)
@cache
def scoring_policies(device: EvalTarget) -> PolicyCache:
    return PolicyCache(
        partial(load_scoring_policy, device=device),
        on_evict=partial(clear_backend_cache, device),
        read=partial(read_checkpoint_inputs, read_scene=read_scoring_scene),
    )


def pairing_spec(match: Match[Deal]) -> PairingSpec:
    return held_out_pairing(
        Deal.model_validate(match.config),
        corpus_path(),
        corpus_input().sha256,
        arena=ARENA,
    )


def play_batch(matches: Sequence[Match[Deal]], emit: Emit[Deal]) -> None:
    play_deals(matches, emit, pairing_spec, policies_for=scoring_policies)
