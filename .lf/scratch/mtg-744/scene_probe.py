"""Run the fixed native decisions through collection, learning and Adam."""

from collections.abc import Callable, Iterator
from contextlib import ExitStack, closing, contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from manabot.backends.torch import precision, scene_policy
from manabot.backends.torch.arrays import on_device
from manabot.backends.torch.checkpoint import BACKEND
from manabot.backends.torch.collection import CollectionSession
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.rl import policy_logs
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.backends.torch.semantic_cards import SemanticCardEncoder
from manabot.infra.profiler import Profiler
from manabot.scene import input as scene_input
from manabot.scene.input import PreparedScene
from manabot.scene.rows import PackedScenes, SceneRows
from manabot.training.learning import Precision
from manabot.training.rollout.numerics import SampledRows
from manabot.verify.scene_modes import choose, pay
from manabot.verify.text_observation import priority_root
from managym._managym import _Scene, _scene
from tests.model.prepared_routes import program_input
from tests.training.test_scene_self_play import parity_errors

ARMS = ("base", "A", "B", "C", "ABC")
CONTROLS = (
    ("frontier", 160, 8, 8, 609),
    ("small", 64, 4, 2, 509),
    ("grouped", 160, 5, 8, 699),
)
BASE_METHODS = Path(__file__).with_name("base_methods.py.txt")


def base_methods() -> tuple[Callable, Callable, Callable]:
    table_source, policy_source = BASE_METHODS.read_text().split(
        "\ndef pool_programs", 1
    )
    table_globals = vars(scene_input).copy()
    policy_globals = vars(scene_policy).copy()
    exec(compile(table_source, str(BASE_METHODS), "exec"), table_globals)
    exec(
        compile("def pool_programs" + policy_source, str(BASE_METHODS), "exec"),
        policy_globals,
    )
    return (
        table_globals["table"],
        policy_globals["pool_programs"],
        policy_globals["readout"],
    )


@contextmanager
def arm_scope(arm: str, device: str, mode: Precision) -> Iterator[None]:
    with BACKEND.runtime.scoped(1, mode, device), ExitStack() as stack:
        table, pool, readout = base_methods()
        if "A" not in arm:
            stack.enter_context(patch.object(scene_input.ProgramRanges, "table", table))
            # Both layouts transport one array at this position in the prepared table.
            stack.enter_context(
                patch.object(
                    scene_input.ProgramTable,
                    "pool_rows",
                    scene_input.ProgramTable.pool_offsets,
                    create=True,
                )
            )
            stack.enter_context(
                patch.object(ScenePolicy, "pool_programs", staticmethod(pool))
            )
        if "B" not in arm and device == "cuda":
            torch.backends.cudnn.allow_tf32 = precision._PROCESS_TF32[1]
        if "C" not in arm:
            stack.enter_context(patch.object(ScenePolicy, "readout", readout))
        yield


@dataclass(frozen=True)
class Decisions:
    warm: SceneRows
    rows: SceneRows
    tables: dict[str, bytes]


def decisions(card_frames: bool) -> Decisions:
    observe = partial(_scene, card_frames=card_frames)
    warm = SceneRows.from_scene(observe(priority_root((), ("Island",))), 64)
    env = priority_root(("Opt", "Unsummon"), ("Island", "Island", "Hill Giant"))
    opening = observe(env)
    choose(env, "(Opt)")
    pay(env)
    tables = _Scene.pack([observe(env), opening])
    packed = PackedScenes.from_tables(tables)
    return Decisions(warm, SceneRows((packed.row(0), packed.row(1)) * 8, 64), tables)


def collection_scores(
    model: ScenePolicy,
    session: CollectionSession,
    cold: CollectionSession,
    inputs: Decisions,
) -> dict[str, SampledRows]:
    profiler = Profiler()
    with session.scope(model) as collection:
        collection.sample(inputs.warm, profiler)
        partial = collection.sample(inputs.rows, profiler)
        warm = collection.sample(inputs.rows, profiler)
    with cold.scope(model) as collection:
        first = collection.sample(inputs.rows, profiler)
    return {"cold": first, "partial": partial, "warm": warm}


def learner_scores(
    learner: Learner, rows: SceneRows
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    model = learner.agent
    assert isinstance(model, ScenePolicy)
    admitted = on_device(model.prepare_admitted(rows), model.words.weight.device)
    with learner.forward_precision():
        logits, values = model.forward_distribution(admitted)
    return (
        policy_logs(logits.float(), admitted.legal, check_numerics=True),
        values[:, 0].float(),
        admitted.legal,
    )


def snapshot(model: ScenePolicy) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone() for name, value in model.state_dict().items()
    }


def digest(model: ScenePolicy) -> str:
    weights = sha256()
    for parameter in model.parameters():
        weights.update(parameter.detach().cpu().numpy().tobytes())
    return weights.hexdigest()


def differences(
    collected: tuple[torch.Tensor, torch.Tensor],
    learned: tuple[torch.Tensor, torch.Tensor],
    legal: torch.Tensor,
    indexes: np.ndarray,
) -> dict[str, object]:
    log_error = (collected[0] - learned[0]).abs().masked_fill(~legal, 0)
    value_error = (collected[1] - learned[1]).abs()
    return {
        "legal_log_error": log_error.max().item(),
        "value_error": value_error.max().item(),
        "detail": parity_errors(collected, learned, legal, indexes),
        "worst_value_decision": int(indexes[int(value_error.argmax())]),
    }


def diagnose(
    learner: Learner,
    inputs: Decisions,
    selected: SceneRows,
    cache: str,
    collection_row: int,
    learner_row: int,
) -> list[dict[str, object]]:
    """Replay a failing pair, successively holding printings and full programs fixed."""
    model = learner.agent
    assert isinstance(model, ScenePolicy)
    device = model.words.weight.device
    table = scene_input.ProgramRanges.table

    def prepare(
        rows: SceneRows, inference: bool
    ) -> tuple[PreparedScene, dict[tuple, int]]:
        keys: dict[tuple, int] = {}

        def record(
            ranges: scene_input.ProgramRanges, *args: object, **kwargs: object
        ) -> object:
            result = table(ranges, *args, **kwargs)
            if ranges.cards:
                programs = tuple(ranges.programs)
                keys.update({(): 0})
                keys.update({("card", card): row for card, row in ranges.cards.items()})
                keys.update(
                    {
                        (programs[program], start, end): row
                        for (program, start, end), row in ranges.ranges.items()
                    }
                )
            return result

        with patch.object(scene_input.ProgramRanges, "table", record):
            prepared = on_device(model.prepare(rows, inference=inference), device)
        assert isinstance(prepared, PreparedScene)
        return prepared, keys

    collected, collected_keys = prepare(inputs.rows, True)
    learned, learned_keys = prepare(selected, False)
    reports = []
    with torch.no_grad(), learner.forward_precision():
        fixed_printings = dict(
            zip(
                collected.programs.card_definitions,
                model.encode_printings(collected.programs.card_definitions),
                strict=True,
            )
        )

    def trace(
        prepared: PreparedScene,
        row: int,
        collect: bool,
        fix_printings: bool,
        programs: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        stages: dict[str, torch.Tensor] = {}
        first = sum(prepared.graph.node_lengths[:row])
        last = first + prepared.graph.node_lengths[row]

        def record_nodes(name: str) -> Callable:
            def hook(_module: object, _args: tuple, value: torch.Tensor) -> None:
                stages[name] = value[first:last].detach().clone()

            return hook

        def critic(_module: object, args: tuple, value: torch.Tensor) -> None:
            stages["critic_input"] = args[0][row].detach().clone()
            stages["value"] = value[row].detach().clone()

        with (
            ExitStack() as stack,
            torch.no_grad() if collect else nullcontext(),
            learner.forward_precision(),
        ):
            inference = (
                stack.enter_context(closing(model.scene_inference()))
                if collect
                else None
            )
            if fix_printings:
                if inference is not None:
                    inference.printings.update(fixed_printings)
                else:
                    stack.enter_context(
                        patch.object(
                            model,
                            "encode_printings",
                            lambda definitions, _batch: torch.stack(
                                [fixed_printings[k] for k in definitions]
                            ),
                        )
                    )
            elif inference is not None and cache != "cold":
                warm, _ = prepare(inputs.warm, True)
                inference.forward_distribution(warm)
                if cache == "warm":
                    inference.forward_distribution(collected)
            for index, block in enumerate(
                (*model.blocks, model.norm, model.value_node)
            ):
                handle = block.register_forward_hook(
                    record_nodes(f"block_or_projection_{index}")
                )
                stack.callback(handle.remove)
            stack.callback(model.value.register_forward_hook(critic).remove)
            if programs is None:
                programs = model.encode_programs(prepared.programs, inference)
            nodes = model.encode_nodes(prepared.graph, programs)
            stages["nodes"] = nodes[first:last].detach().clone()
            model.readout(prepared.graph, model.encode_batch(prepared.graph, programs))
        return stages, programs.detach()

    for treatment in (
        "original",
        "fixed-printings",
        "fixed-programs",
        "identical-input",
    ):
        fixed = treatment != "original"
        same = treatment == "identical-input"
        reference, program_states = trace(collected, collection_row, True, fixed)
        prepared = collected if same else learned
        row = collection_row if same else learner_row
        if treatment == "fixed-programs":
            by_row = sorted(learned_keys, key=learned_keys.__getitem__)
            program_states = program_states[[collected_keys[key] for key in by_row]]
        actual, _ = trace(
            prepared,
            row,
            False,
            fixed,
            program_states
            if treatment in ("fixed-programs", "identical-input")
            else None,
        )
        errors = {
            stage: (reference[stage].float() - actual[stage].float()).abs().max().item()
            for stage in reference
        }
        reports.append(
            {
                "treatment": treatment,
                "errors": errors,
                "first_nonzero": next(
                    (stage for stage, error in errors.items() if error), None
                ),
            }
        )
    return reports


def parity(
    out: Path,
    device: str,
    mode: Precision,
    control: tuple[str, int, int, int, int],
    frames: bool,
) -> dict[str, object]:
    name, width, heads, depth, seed = control
    case = f"{name}-frames-{int(frames)}"
    inputs = decisions(frames)
    rows = inputs.rows
    layouts = {
        "same": np.arange(len(rows)),
        "short": np.array([13, 3, 8, 1, 15]),
        "single": np.array([8]),
    }
    if device == "cpu":
        controls = (0, 1)
    else:
        controls = (0, 1, 3)
    learner, sample, cold, weights, samples = matched_weights(
        device, mode, width, heads, depth, seed, frames, inputs, controls
    )
    model = learner.agent

    records = []
    saved_cases: set[str] = set()
    for arm in ARMS:
        with arm_scope(arm, device, mode):
            for step in controls:
                model.load_state_dict(weights[step])
                label = {"arm": arm, "adam_steps": step, "weights": digest(model)}
                sample.restore_rng(samples[step][0])
                cold.restore_rng(samples[step][1])
                collection = collection_scores(model, sample, cold, inputs)
                collection_repeat = collection_scores(model, sample, cold, inputs)
                for layout, indexes in layouts.items():
                    selected = rows.select(indexes)
                    logs, values, legal = learner_scores(learner, selected)
                    again_logs, again_values, _ = learner_scores(learner, selected)
                    learned = (logs.detach().cpu(), values.detach().cpu())
                    again = (again_logs.detach().cpu(), again_values.detach().cpu())
                    legal = legal.cpu()
                    records.append(
                        label
                        | {"mode": "learner repeat", "layout": layout}
                        | differences(learned, again, legal, indexes)
                    )
                    for cache, draw in collection.items():
                        repeat = collection_repeat[cache]
                        collected = (
                            torch.from_numpy(draw.log_probabilities[indexes]),
                            torch.from_numpy(draw.values[indexes]),
                        )
                        recollected = (
                            torch.from_numpy(repeat.log_probabilities[indexes]),
                            torch.from_numpy(repeat.values[indexes]),
                        )
                        if layout == "same":
                            records.append(
                                label
                                | {"mode": "collection repeat", "cache": cache}
                                | differences(collected, recollected, legal, indexes)
                            )
                        result = (
                            label
                            | {"mode": "cross", "cache": cache, "layout": layout}
                            | differences(collected, learned, legal, indexes)
                        )
                        records.append(result)
                        if (
                            arm in ("base", "ABC")
                            and name == "frontier"
                            and max(result["legal_log_error"], result["value_error"])
                            > 0.002
                            and arm not in saved_cases
                        ):
                            failing = result["worst_value_decision"]
                            torch.save(
                                {
                                    "weights": weights[step],
                                    "tables": inputs.tables,
                                    "warm_tables": _Scene.pack(
                                        [
                                            _scene(
                                                priority_root((), ("Island",)),
                                                card_frames=frames,
                                            )
                                        ]
                                    ),
                                    "indexes": indexes,
                                    "arm": arm,
                                    "step": step,
                                    "seed": seed,
                                    "cache": cache,
                                    "decision": result["worst_value_decision"],
                                    "collected": collected,
                                    "learned": learned,
                                },
                                out / f"{case}-{arm}.pt",
                            )
                            if arm == "ABC":
                                result["replay"] = diagnose(
                                    learner,
                                    inputs,
                                    selected,
                                    cache,
                                    failing,
                                    int(np.flatnonzero(indexes == failing)[0]),
                                )
                            saved_cases.add(arm)
    return {
        "case": case,
        "shape": [width, heads, depth],
        "seed": seed,
        "row_order": ["post-cast", "opening"] * 8,
        "records": records,
    }


def matched_weights(
    device: str,
    mode: Precision,
    width: int,
    heads: int,
    depth: int,
    seed: int,
    frames: bool,
    inputs: Decisions,
    controls: tuple[int, ...],
) -> tuple:
    with arm_scope("base", device, mode):
        torch.manual_seed(seed)
        model = ScenePolicy(
            width, heads, depth=depth, encoder="gru", card_frames=frames
        )
        learner = Learner(
            model, device, minibatch_rows=16, execution_rows=16, precision=mode
        )
        assert device != "cuda" or learner.optimizer.param_groups[0]["fused"]
        sample = CollectionSession(device=device, seed=609, precision=mode)
        cold = CollectionSession(device=device, seed=609, precision=mode)
        weights = {}
        samples = {}
        for step in range(controls[-1] + 1):
            if step in controls:
                weights[step] = snapshot(model)
                samples[step] = (sample.snapshot_rng(), cold.snapshot_rng())
            drawn = collection_scores(model, sample, cold, inputs)
            if step != controls[-1]:
                logs, values, _ = learner_scores(learner, inputs.rows)
                actions = torch.from_numpy(drawn["partial"].actions).to(device)
                learner.step(
                    values.square().mean() - logs.gather(1, actions[:, None]).mean(),
                    1.0,
                )
    return learner, sample, cold, weights, samples


def timed(device: str, work: Callable[[], None]) -> dict[str, float | int | None]:
    cuda = device == "cuda"
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    work()
    if cuda:
        torch.cuda.synchronize()
    return {
        "seconds": perf_counter() - start,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else None,
    }


def compare_timing(
    device: str,
    mode: Precision,
    work: Callable[[], dict[str, object]],
) -> list[dict[str, object]]:
    results = []
    for pair in range(2 if device == "cpu" else 7):
        for arm in ("base", "ABC") if pair % 2 == 0 else ("ABC", "base"):
            with arm_scope(arm, device, mode):
                results.append({"arm": arm, "pair": pair, "warmup": pair == 0} | work())
    return results


def timing(
    device: str,
    mode: Precision,
    name: str,
    width: int,
    heads: int,
    depth: int,
    seed: int,
    frames: bool = False,
) -> dict[str, object]:
    inputs = decisions(frames)
    repetitions = 1 if device == "cpu" else 4
    multiplier = 1 if device == "cpu" else 4
    rows = SceneRows(inputs.rows.scenes * multiplier, 64)
    with arm_scope("ABC", device, mode):
        torch.manual_seed(seed)
        model = ScenePolicy(width, heads, depth=depth, card_frames=frames)
        learner = Learner(
            model,
            device,
            minibatch_rows=len(rows),
            execution_rows=len(rows),
            precision=mode,
        )
        weights = snapshot(model)
        session = CollectionSession(device=device, seed=609, precision=mode)
        actions = torch.zeros(len(rows), 1, dtype=torch.long, device=device)
    profiler = Profiler()

    def collect() -> None:
        with session.scope(model) as collection:
            collection.sample(inputs.warm, profiler)
            for _ in range(repetitions):
                collection.sample(rows, profiler)

    def learn() -> None:
        for _ in range(repetitions):
            logs, values, _ = learner_scores(learner, rows)
            learner.step(values.square().mean() - logs.gather(1, actions).mean(), 1.0)

    def measure() -> dict[str, object]:
        model.load_state_dict(weights)
        learner.optimizer.state.clear()
        model.zero_grad(set_to_none=True)
        return {"collection": timed(device, collect), "learning": timed(device, learn)}

    return {
        "case": name,
        "card_frames": frames,
        "rows": len(rows),
        "nodes": sum(len(row.nodes) for row in rows.scenes),
        "edges": sum(len(row.edges) for row in rows.scenes),
        "collection_rows": repetitions * len(rows) + 1,
        "learning_rows": repetitions * len(rows),
        "adam_steps": repetitions,
        "pairs": compare_timing(device, mode, measure),
    }


def v11_timing(device: str, mode: Precision) -> dict[str, object]:
    torch.manual_seed(26400)
    model = SemanticCardEncoder("ur-lessons-vs-gw-allies", 160).to(device)
    count = min(32 if device == "cpu" else 128, len(model.tokens))
    rows = torch.arange(1, count + 1)
    programs = program_input(model, rows)
    repetitions = 1 if device == "cpu" else 10

    def work() -> None:
        for _ in range(repetitions):
            model.zero_grad(set_to_none=True)
            with precision.forward_precision(mode, torch.device(device)):
                values = model.definitions(programs)
            values.square().mean().backward()

    return {
        "case": "v11-packed-gru",
        "definitions": count,
        "tokens": int(model.lengths[:count].sum().item()),
        "passes": repetitions,
        "pairs": compare_timing(
            device, mode, lambda: {"forward_backward": timed(device, work)}
        ),
    }


def run_probe(device: str, out: Path) -> None:
    mode: Precision = "float32" if device == "cpu" else "bf16"
    if device == "cuda":
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        assert torch.cuda.get_device_capability()[0] == 12
        assert precision._PROCESS_TF32[1], "baseline requires cuDNN TF32 enabled"
    out.mkdir(parents=True, exist_ok=True)
    receipt: dict[str, object] = {
        "device": device,
        "precision": mode,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "process_tf32": precision._PROCESS_TF32,
    }
    cases = []
    timings = []
    receipt.update(parity=cases, timings=timings)
    path = out / "scene-blackwell.json"

    def save() -> None:
        new = path.with_suffix(".partial")
        new.write_text(json.dumps(receipt, indent=2) + "\n")
        new.replace(path)

    for control in CONTROLS if device == "cuda" else CONTROLS[1:2]:
        for frames in (False, True) if device == "cuda" else (False,):
            result = parity(out, device, mode, control, frames)
            cases.append(result)
            print("parity", result["case"], flush=True)
            save()
    for control in CONTROLS[:2] if device == "cuda" else CONTROLS[1:2]:
        timings.append(timing(device, mode, *control))
        print("timing", control[0], flush=True)
        save()
    timings.append(v11_timing(device, mode))
    save()
