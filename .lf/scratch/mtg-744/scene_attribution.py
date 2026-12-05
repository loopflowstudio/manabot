"""Intervene on aligned node streams and gate the precision change they identify."""

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from typing import NamedTuple
from unittest.mock import patch

import numpy as np
import torch
from torch import Tensor, nn

from manabot.backends.torch import scene_policy
from manabot.backends.torch.arrays import on_device
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.rl import policy_logs
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.scene.input import PreparedScene, SceneGraph, Vocabulary, program_vocabulary
from manabot.scene.rows import PackedScenes, SceneRows
from manabot.training.learning import Precision
from managym import catalog_token_value

PROBE = run_path(str(Path(__file__).with_name("scene_probe.py")))
CAPTURE_SHA = "43b33ec3aab977542a9aa2de6ebbd594c2c175f95055d4c01dcb24396c67ad0c"
GROUPED_STEP_1 = "9211fbbda2082bac3c44cda53a4c3c98514eb7fc95253624307789d4b5fd58ce"
SHORT = np.array([13, 3, 8, 1, 15])
TOLERANCE = 0.002


class Stream(NamedTuple):
    module: nn.Module
    indices: Tensor


def streams(model: ScenePolicy, prepared: PreparedScene[Tensor], row: int) -> dict[str, Stream]:
    graph = prepared.graph
    start = sum(graph.node_lengths[:row])
    end = start + graph.node_lengths[row]
    nodes = torch.arange(start, end, device=graph.node_kind.device)
    value_nodes = torch.cat(graph.value_nodes)
    result = {
        "printed_norm": Stream(model.printed_norm, nodes),
        "text_norm": Stream(model.text_norm, nodes),
        "column_norm": Stream(
            model.column_norm, ((value_nodes >= start) & (value_nodes < end)).nonzero().flatten()
        ),
    }
    for kind, (layer, destinations) in enumerate(zip(model.columns, graph.value_nodes, strict=True)):
        indices = ((destinations >= start) & (destinations < end)).nonzero().flatten()
        result[f"columns.{kind}.first"] = Stream(layer.projection[0], indices)
        result[f"columns.{kind}.second"] = Stream(layer.projection[2], indices)
        result[f"columns.{kind}"] = Stream(layer, indices)
    return result


def error(left: Tensor, right: Tensor) -> float:
    return (left.float() - right.float()).abs().max().item() if left.numel() else 0.0


def trace(
    learner: Learner[ScenePolicy],
    prepared: PreparedScene[Tensor],
    row: int,
    *,
    collect: bool = False,
    substitute: dict[str, Tensor] | None = None,
) -> tuple[dict[str, Tensor], Tensor, Tensor]:
    model = learner.agent
    recorded: dict[str, Tensor] = {}
    stages = streams(model, prepared, row)

    def capture(name: str, indices: Tensor) -> Callable:
        def hook(_module: nn.Module, _args: tuple[Tensor, ...], value: Tensor) -> Tensor | None:
            recorded[name] = value.detach().index_select(0, indices)
            if substitute and name in substitute:
                return value.index_copy(0, indices, substitute[name])
            return None
        return hook

    with ExitStack() as stack, torch.no_grad() if collect else nullcontext(), learner.forward_precision():
        inference = model.scene_inference() if collect else None
        if inference is not None:
            stack.callback(inference.close)
        for stage, (module, indices) in stages.items():
            stack.callback(module.register_forward_hook(capture(stage, indices)).remove)
        logits, values = model.forward_distribution(prepared, inference=inference)
        logs = policy_logs(logits.float(), prepared.legal, check_numerics=True)
    return recorded, logs[row][prepared.legal[row]].detach(), values[row].detach()


def attribute(learner: Learner[ScenePolicy], rows: SceneRows) -> dict[str, object]:
    model = learner.agent
    device = learner.device
    full = on_device(model.prepare(rows, inference=True), device)
    short = on_device(model.prepare_admitted(rows.select(SHORT)), device)
    reference, logs, values = trace(learner, full, 8, collect=True)
    actual, actual_logs, actual_values = trace(learner, short, 2)
    interventions = {}
    for name, tensor in reference.items():
        delta = error(tensor, actual[name])
        _, replay_logs, replay_values = trace(learner, short, 2, substitute={name: tensor})
        interventions[name] = {
            "stream_error": delta,
            "legal_log_error": error(logs, replay_logs),
            "value_error": error(values, replay_values),
        }
    return {
        "decision": 8, "learner_rows": SHORT.tolist(),
        "legal_log_error": error(logs, actual_logs),
        "value_error": error(values, actual_values),
        "collection_value": values.item(), "learner_value": actual_values.item(),
        "interventions": interventions,
    }


@contextmanager
def historical_vocabulary() -> Iterator[None]:
    def vocabulary(card_frames: bool = False) -> Vocabulary:
        current = program_vocabulary(card_frames)
        added = (6, catalog_token_value("finish ability"))
        assert len(current.catalog.words) == 4339 and current.catalog.words[added] == 2532
        words = {word: index for index, word in enumerate(w for w in current.catalog.words if w != added)}
        return replace(current, catalog=replace(current.catalog, words=words))

    with patch.object(scene_policy, "program_vocabulary", vocabulary):
        yield


@contextmanager
def full_precision(operations: frozenset[str]) -> Iterator[None]:
    """Use float32 for only the attributed node streams in a temporary arm."""
    original = ScenePolicy.encode_nodes

    def encode(model: ScenePolicy, scene: SceneGraph[Tensor], programs: Tensor) -> Tensor:
        if programs.device.type != "cuda" or not torch.is_autocast_enabled("cuda"):
            return original(model, scene, programs)

        def apply(operation: nn.Module, values: Tensor, full: bool) -> Tensor:
            if full:
                with torch.autocast("cuda", enabled=False):
                    return operation(values.float())
            return operation(values)

        nodes = model.words(scene.node_kind)
        printed = apply(model.printed_norm, programs[scene.printed_text], "printed_norm" in operations)
        text = nodes.new_zeros(nodes.shape).index_add(0, scene.text_node, programs[scene.node_text])
        columns = torch.cat([
            apply(layer, values, "columns" in operations)
            for layer, values in zip(model.columns, scene.node_values, strict=True)
        ])
        columns = apply(model.column_norm, columns, "column_norm" in operations)
        return (nodes + printed + apply(model.text_norm, text, "text_norm" in operations)).index_add(
            0, torch.cat(scene.value_nodes), columns.to(nodes.dtype)
        )

    with patch.object(ScenePolicy, "encode_nodes", encode):
        yield


def run_attribution(device: str, capture: Path, out: Path) -> None:
    if device == "cuda":
        assert torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] == 12
    mode: Precision = "bf16" if device == "cuda" else "float32"
    assert sha256(capture.read_bytes()).hexdigest() == CAPTURE_SHA
    saved = torch.load(capture, map_location="cpu", weights_only=False)
    assert (saved["cache"], saved["step"], saved["decision"]) == ("cold", 0, 8)
    assert np.array_equal(saved["indexes"], SHORT)
    packed = PackedScenes.from_tables(saved["tables"])
    retained = SceneRows((packed.row(0), packed.row(1)) * 8, 64)
    receipt = {"torch": torch.__version__, "cuda": torch.version.cuda,
               "cudnn": torch.backends.cudnn.version(), "capture": CAPTURE_SHA,
               "gpu": torch.cuda.get_device_name() if device == "cuda" else None}
    out.mkdir(parents=True, exist_ok=True)
    path = out / "scene-attribution.json"

    def write() -> None:
        temp = path.with_suffix(".partial")
        temp.write_text(json.dumps(receipt, indent=2) + "\n")
        temp.replace(path)

    with historical_vocabulary(), PROBE["arm_scope"]("ABC", device, mode):
        inputs = PROBE["decisions"](True)
        assert inputs.tables == saved["tables"], "native decision bytes changed at sync"
        model = ScenePolicy(160, 8, depth=8, card_frames=True)
        model.load_state_dict(saved["weights"])
        learner = Learner(model, device, minibatch_rows=16, execution_rows=16, precision=mode)
        receipt["frontier"] = {"adam_steps": 0, "weights": PROBE["digest"](model)} | attribute(learner, retained)
        write()
        print("frontier attributed", flush=True)
        if device == "cpu":
            return

    with historical_vocabulary():
        grouped, _, _, weights, _ = PROBE["matched_weights"](
            device, mode, 160, 5, 8, 699, True, inputs, (0, 1)
        )
    grouped.agent.load_state_dict(weights[1])
    with PROBE["arm_scope"]("ABC", device, mode):
        digest = PROBE["digest"](grouped.agent)
        receipt["grouped"] = {
            "adam_steps": 1, "weights": digest, "matches_pass_2": digest == GROUPED_STEP_1,
        } | attribute(grouped, retained)
        write()
        print("grouped attributed", flush=True)

    attributable = []
    for result_name in ("frontier", "grouped"):
        result = receipt[result_name]
        attributable.append({
            name.split(".")[0] for name, outcome in result["interventions"].items()
            if outcome["stream_error"] > 0 and outcome["value_error"] <= TOLERANCE
            and result["value_error"] > TOLERANCE
        })
    causal = attributable[0] & attributable[1]
    receipt["common_causal_operations"] = sorted(causal)
    write()
    if not causal:
        return

    probe_globals = PROBE["parity"].__globals__
    original_scope = PROBE["arm_scope"]

    @contextmanager
    def candidate_scope(arm: str, target: str, precision: Precision) -> Iterator[None]:
        with original_scope("ABC" if arm == "candidate" else arm, target, precision):
            with full_precision(operations) if arm == "candidate" else nullcontext():
                yield

    selected = []
    for operations in (frozenset((name,)) for name in sorted(causal)):
        with full_precision(operations), original_scope("ABC", device, mode):
            candidate = {
                "frontier": attribute(learner, retained)["value_error"],
                "grouped": attribute(grouped, retained)["value_error"],
            }
        receipt.setdefault("replayed_candidates", []).append({"operations": sorted(operations)} | candidate)
        write()
        if max(candidate.values()) <= TOLERANCE:
            selected.append(operations)

    for operations in selected:
        cases = []
        production_gate = None
        with patch.dict(probe_globals, {"ARMS": ("candidate",), "arm_scope": candidate_scope}):
            for control in PROBE["CONTROLS"]:
                for frames in (False, True):
                    cases.append(PROBE["parity"](out, device, mode, control, frames))
                    receipt["gate"] = {"operations": sorted(operations), "cases": cases}
                    write()
            if any(
                max(record["legal_log_error"], record["value_error"]) > TOLERANCE
                for case in cases for record in case["records"] if record["mode"] == "cross"
            ):
                continue
            import pytest
            with full_precision(operations):
                production_gate = pytest.main([
                    "-q", "tests/training/test_scene_self_play.py",
                    "-k", "train_mode_collection_and_learner_agree and cuda",
                ])
            receipt["pytest_exit"] = int(production_gate)
            write()
            if production_gate:
                continue

            def compare(target: str, precision: Precision, work: Callable) -> list[dict[str, object]]:
                result = []
                for pair in range(7):
                    order = ("base", "candidate") if pair % 2 == 0 else ("candidate", "base")
                    for arm in order:
                        with candidate_scope(arm, target, precision):
                            result.append({"arm": arm, "pair": pair, "warmup": pair == 0} | work())
                return result

            timings = []
            with patch.dict(probe_globals, {"compare_timing": compare}):
                timings.append(PROBE["timing"](device, mode, *PROBE["CONTROLS"][0], frames=True))
                receipt["timings"] = timings
                write()
                timings.append(PROBE["timing"](device, mode, *PROBE["CONTROLS"][1]))
                write()
                timings.append(PROBE["v11_timing"](device, mode))
                write()
            return
