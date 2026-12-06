"""Exercise Scene through native self-play, rollout admission and Adam."""

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, fields, is_dataclass, replace
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from typing import Any
from unittest.mock import Mock, patch

from etude.experiment import observe
from etude.train.state import read_state
import numpy as np
from pydantic import ValidationError
import pytest
import torch

from experiments import tla_frontier, tla_scene_scale, tla_scene_timing
from manabot.backends.torch import learner as torch_learner
from manabot.backends.torch.arrays import array_fields, on_device
from manabot.backends.torch.checkpoint import TorchBackend
from manabot.backends.torch.collection import CollectionSession
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.rl import policy_logs
from manabot.backends.torch.rollout import AdmittedRollout
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.env.failures import CaptureScope, RecordedVectorEnv, capture_scope
from manabot.env.match import Match, Reward
from manabot.infra.config import ModelConfig, RewardConfig
from manabot.infra.profiler import Profiler
from manabot.recipes import tla_trophy
from manabot.recipes.builders import gray_ogre_self_play
from manabot.recipes.tla_trophy_pools import POOLS, corpus_input, corpus_path
from manabot.scene import rows as scene_rows
from manabot.scene.config import SceneConfig
from manabot.scene.input import PreparedScene, ProgramRanges, ProgramTable
from manabot.scene.rows import SceneRows, SceneSpace
from manabot.training.learning import DampedPolicyLearning, Precision
from manabot.training.loops.self_play import CLOCKS, SelfPlay, root_match, self_play
from manabot.training.rollout.collection import close_collector, collect, open_collector
from manabot.training.state import game_errors
from manabot.training.state.game_errors import (
    GameAttempt,
    GameErrorLimit,
    GameErrorPolicy,
    append_attempt,
    open_ledger,
)
from manabot.training.state.run_record import resolved_settings
from manabot.training.updates.damped_policy import update_damped_iteration
from manabot.training.updates.targets import compute_batch_targets
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _Scene, _scene
from managym.recording import GameRecord
from tests.fixtures.scene_nodes import reordered_opt_rows
from tests.fixtures.training_records import recording
from tests.training.test_tla_trophy_recipe import fixture_pools
from tests.training.test_two_seat_learning import _agent, _collector

WORD = "(1, 1234567)"
ERROR = f"unadmitted Scene program word {WORD}"


@pytest.mark.parametrize("card_frames", [False, True])
def test_scene_publishes_and_resumes_without_learner_milestones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, card_frames: bool
) -> None:
    base = gray_ogre_self_play(horizon=4)
    assert base.checkpoint_learner is True
    values = base.model_dump(exclude={"checkpoint_learner", "model"}) | {
        "scene": SceneConfig(16, 2, depth=1, card_frames=card_frames),
        "learning": DampedPolicyLearning(gradient="damped_policy", ema=0.999),
        "transitions": 4,
        "checkpoint_every": 1,
    }
    with pytest.raises(ValidationError, match="Scene has no fork reader"):
        SelfPlay.model_validate(values | {"checkpoint_learner": True})
    settings = SelfPlay.model_validate(values)
    dumped = settings.model_dump()
    assert dumped["checkpoint_learner"] is False
    assert dumped["model"] is None
    recorded = resolved_settings(settings)
    assert "model" not in recorded and recorded["scene"] is not None

    out = tmp_path / "out"
    monkeypatch.setenv("ETUDE_OUT", str(out))
    record = partial(
        recording,
        experiment="test",
        run="scene",
        clocks=CLOCKS,
        directory=tmp_path / "track",
    )
    for update in (1, 2):
        with record(resume=update > 1) as run:
            policy = self_play(settings, run, updates=update)
        assert policy.name == f"{update:08d}-ema.safetensors" and policy.is_file()
        raw = policy.with_name(f"{update:08d}-raw.safetensors")
        restored, space = TorchBackend().load_policy(raw)
        assert isinstance(restored, ScenePolicy)
        assert isinstance(space, SceneSpace) and space.card_frames is card_frames
        assert not list(policy.parent.glob("*-learner.safetensors"))
        saved = read_state(out / "state")
        assert saved is not None and saved.record.at["updates"] == update
        assert (saved.path / "learner.safetensors").is_file()


def _parity_rows(*, card_frames: bool = False) -> tuple[SceneRows, SceneRows]:
    warm = SceneRows.from_scene(
        _scene(priority_root((), ("Island",)), card_frames=card_frames), 64
    )
    return warm, reordered_opt_rows(card_frames=card_frames)


def _parity_policy(
    size: tla_frontier.SizeLabel, *, card_frames: bool = False
) -> ScenePolicy:
    torch.manual_seed(609)
    network = tla_frontier.model(size)
    return ScenePolicy(
        network.hidden_dim,
        network.num_attention_heads,
        depth=network.attention_layers,
        card_frames=card_frames,
    )


PARITY_DEVICES = [
    ("cpu", "float32", 1e-6),
    pytest.param(
        "cuda",
        "bf16",
        2e-3,
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
    ),
]


@pytest.mark.parametrize(("device", "precision", "atol"), PARITY_DEVICES)
@pytest.mark.parametrize(
    "scene",
    [
        pytest.param(SceneConfig(64, 4, 2), id="w64l2-gru"),
        pytest.param(SceneConfig(64, 4, 2, card_frames=True), id="w64l2-gru-frames"),
        pytest.param(SceneConfig(160, 5, 8), id="w160l8-gru"),
        pytest.param(SceneConfig(160, 5, 8, "transformer"), id="w160l8-transformer"),
        pytest.param(SceneConfig(160, 5, 4), id="w160l4-gru"),
        pytest.param(SceneConfig(256, 4, 8), id="w256l8-gru"),
        pytest.param(SceneConfig(384, 6, 4), id="w384l4-gru"),
        pytest.param(SceneConfig(384, 6, 8), id="w384l8-gru"),
        pytest.param(SceneConfig(384, 6, 8, "transformer"), id="w384l8-transformer"),
    ],
)
def test_train_mode_collection_and_learner_agree_before_and_after_update(
    device: str,
    precision: Precision,
    atol: float,
    scene: SceneConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if device == "cpu":
        monkeypatch.setattr(torch_learner, "_use_fused_adam", lambda *_: True)
    warm, rows = _parity_rows(card_frames=scene.card_frames)
    with TorchBackend().runtime.scoped(1, precision, device):
        torch.manual_seed(609)
        model = ScenePolicy(
            scene.width,
            scene.heads,
            depth=scene.depth,
            encoder=scene.encoder,
            card_frames=scene.card_frames,
        )
        learner = Learner(
            model, device, minibatch_rows=16, execution_rows=16, precision=precision
        )
        assert learner.optimizer.param_groups[0]["fused"]
        assert model.training
        session = CollectionSession(device=device, seed=609, precision=precision)
        original = model.words.weight.detach().clone()
        checks: list[Callable[[], None]] = []
        for step in range(2):

            def check(
                actual: Any,
                expected: Any,
                *,
                label: str,
                atol: float = 0,
                rtol: float = 0,
            ) -> None:
                checks.append(
                    partial(
                        torch.testing.assert_close,
                        actual,
                        expected,
                        atol=atol,
                        rtol=rtol,
                        msg=lambda message, step=step: (
                            f"Adam step {step}, {label}: {message}"
                        ),
                    )
                )

            admitted = on_device(model.prepare_admitted(rows), device)
            profile = (
                torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU])
                if device == "cuda" and step == 0
                else None
            )
            with profile if profile is not None else nullcontext():
                with (
                    session.scope(model) as collection,
                    scene_forward_trace(model) as cold_trace,
                ):
                    cold = collection.sample(rows, Profiler())
                with session.scope(model) as collection:
                    with scene_forward_trace(model) as warmup_trace:
                        collection.sample(warm, Profiler())
                    with scene_forward_trace(model) as partial_trace:
                        sampled = collection.sample(rows, Profiler())
                    with scene_forward_trace(model) as full_trace:
                        full = collection.sample(rows, Profiler())
                assert len(warmup_trace.printings) == 1
                assert partial_trace.printings
                assert warmup_trace.printings.keys().isdisjoint(partial_trace.printings)
                assert not full_trace.printings
                with (
                    scene_forward_trace(model) as uncached_trace,
                    torch.no_grad(),
                    learner.forward_precision(),
                ):
                    uncached_logits, uncached_values = model.forward_distribution(
                        admitted
                    )
                with (
                    scene_forward_trace(model) as learner_trace,
                    learner.forward_precision(),
                ):
                    logits, values = model.forward_distribution(admitted)
            if profile is not None:
                dispatch = sorted(
                    event.key
                    for event in profile.key_averages()
                    if event.key.startswith("aten::_scaled_dot_product_")
                )
                assert dispatch
                print(
                    f"{torch.cuda.get_device_name()}: SDPA dispatch {', '.join(dispatch)}"
                )
            logs = policy_logs(logits.float(), admitted.legal, check_numerics=True)
            assert values.dtype == uncached_values.dtype == torch.float32
            uncached_logs = policy_logs(
                uncached_logits.float(), admitted.legal, check_numerics=True
            )[admitted.legal].cpu()
            legal = admitted.legal.cpu()
            reference = logs[admitted.legal].detach().cpu(), values[:, 0].detach().cpu()
            results = {
                "no grad, same preparation": (
                    uncached_logs,
                    uncached_values[:, 0].float().cpu(),
                ),
                "collection, cold printings": (
                    torch.from_numpy(cold.log_probabilities)[legal],
                    torch.from_numpy(cold.values),
                ),
                "collection, warm printings": (
                    torch.from_numpy(sampled.log_probabilities)[legal],
                    torch.from_numpy(sampled.values),
                ),
                "collection, full printing cache": (
                    torch.from_numpy(full.log_probabilities)[legal],
                    torch.from_numpy(full.values),
                ),
            }
            for source, (policy, value) in results.items():
                print(
                    f"{scene} {device} {precision}, fused Adam steps {step}, {source}: "
                    f"max legal log-prob error {(policy - reference[0]).abs().max().item():.8g}, "
                    f"max value error {(value - reference[1]).abs().max().item():.8g}"
                )
                check(
                    (policy.detach(), value.detach()),
                    reference,
                    label=source,
                    atol=atol,
                )
            if device == "cuda" or (scene.width, scene.depth) == (160, 8):
                assert isinstance(admitted, PreparedScene)
                print_scene_parity_trace(
                    model,
                    learner,
                    admitted,
                    step,
                    uncached_trace,
                    learner_trace,
                    check,
                    atol,
                )
                print_printing_trace(
                    model,
                    cold_trace,
                    warmup_trace,
                    partial_trace,
                    full_trace,
                    learner_trace,
                    check,
                )
            if (scene.width, scene.depth) == (160, 8):
                assert isinstance(admitted, PreparedScene)
                with learner.forward_precision():
                    check_printing_gradients(
                        model, admitted.programs.card_definitions, check, step
                    )
            if step == 0:
                actions = torch.from_numpy(sampled.actions).to(device)
                loss = (
                    values.square().mean()
                    - logs[torch.arange(len(rows), device=device), actions].mean()
                )
                learner.step(loss, 1.0)
                assert not torch.equal(original, model.words.weight)
        for assertion in checks:
            assertion()


def check_printing_gradients(
    model: ScenePolicy,
    definitions: tuple[int, ...],
    check: Callable[..., None],
    step: int,
) -> None:
    def reference(definition: int) -> torch.Tensor:
        ranges = ProgramRanges(model.config.encoder, model.vocabulary.catalog)
        rows = [
            ranges.reference(program)
            for program in model.vocabulary.catalog.printed[definition]
        ]
        table = ranges.table(partial(torch.as_tensor, device=model.words.weight.device))
        states = model.encode_program_tokens(table)
        return model.pool_programs(table, states)[rows].sum(dim=0)

    result = model.encode_printings(definitions)
    reversed_vectors = model.encode_printings(tuple(reversed(definitions))).flip(0)
    expected = torch.stack([reference(definition) for definition in definitions])
    encoder = model.gru if model.gru is not None else model.transformer
    parameters = (
        *model.words.parameters(),
        *model.number.parameters(),
        *encoder.parameters(),
    )
    weights = torch.linspace(-1, 1, result.numel(), device=result.device).reshape_as(
        result
    )
    gradients = torch.autograd.grad(result, parameters, weights)
    reference_gradients = torch.autograd.grad(expected, parameters, weights)
    comparisons = {
        "printing order": ((result.detach(),), (reversed_vectors.detach(),)),
        "independent printing vectors": ((result.detach(),), (expected.detach(),)),
        "independent printing gradients": (gradients, reference_gradients),
    }
    print(
        f"Scene {model.config.encoder} Adam steps {step}, layout deltas",
        {
            label: max(
                (a.float() - b.float()).abs().max().item()
                for a, b in zip(actual, target, strict=True)
            )
            for label, (actual, target) in comparisons.items()
        },
    )
    for label, (actual, target) in comparisons.items():
        check(
            actual,
            target,
            label=label,
            atol=2e-6 if label.endswith("gradients") else 0,
            rtol=1e-4 if label.endswith("gradients") else 0,
        )


@pytest.mark.experiment_data(POOLS)
@pytest.mark.parametrize(
    "device",
    (
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ),
)
@pytest.mark.parametrize("encoder", ("gru", "transformer"))
def test_scene_printing_layout_cost(device: str, encoder: str) -> None:
    from manabot.eval.tla_trophy_deals import held_out_deal, held_out_pairing

    pairing = held_out_pairing(held_out_deal(0), corpus_path(), corpus_input().sha256)
    left, right = pairing.matchup.lists
    catalog = {
        card["name"]: index
        for index, card in enumerate(json.loads(managym.card_definitions_json()))
    }
    definitions = tuple(sorted({catalog[name] for name in left.main | right.main}))
    runtime = TorchBackend().runtime
    precision = "bf16" if device == "cuda" else "float32"
    with runtime.scoped(1, precision, device), torch.no_grad():
        torch.manual_seed(609)
        model = ScenePolicy(160, 5, depth=8, encoder=encoder).to(device)
        ranges = ProgramRanges(model.config.encoder, model.vocabulary.catalog)
        card_rows = []
        program_rows = []
        for index, definition in enumerate(definitions):
            for program in model.vocabulary.catalog.card_bank[definition]:
                card_rows.append(index)
                program_rows.append(ranges.expanded_reference(program, 0, len(program)))
        array = partial(torch.as_tensor, device=device)
        table = ranges.table(array)
        card = array(card_rows)
        program = array(program_rows)

        def grouped() -> torch.Tensor:
            vectors = model.pool_programs(table, model.encode_program_tokens(table))
            return vectors.new_zeros((len(definitions), model.config.width)).index_add(
                0, card, vectors[program]
            )

        modes = {
            "grouped": grouped,
            "per_printing": partial(model.encode_printings, definitions),
        }
        samples: dict[str, list[float]] = {name: [] for name in modes}
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            for forward in modes.values():
                forward()
            for order in (tuple(modes), tuple(reversed(modes))) * 3:
                for name in order:
                    runtime.synchronize(device)
                    start = perf_counter()
                    output = modes[name]()
                    runtime.synchronize(device)
                    samples[name].append((perf_counter() - start) * 1000)
                    assert torch.isfinite(output).all()
        print(
            "Scene printing layout cost "
            + json.dumps(
                {
                    "encoder": encoder,
                    "device": torch.cuda.get_device_name()
                    if device == "cuda"
                    else device,
                    "precision": precision,
                    "definitions": len(definitions),
                    "program_references": len(program_rows),
                    "prepared_sha256": parity_digest(definitions),
                    "weights_sha256": parity_digest(tuple(model.state_dict().items())),
                    "samples_ms": samples,
                    "medians_ms": {
                        name: median(times) for name, times in samples.items()
                    },
                }
            ),
            flush=True,
        )


@dataclass
class SceneTrace:
    stages: dict[str, torch.Tensor]
    printings: dict[int, dict[str, torch.Tensor]]


@contextmanager
def scene_forward_trace(
    model: ScenePolicy, fixed_programs: torch.Tensor | None = None
) -> Iterator[SceneTrace]:
    """Capture the actual forward without copying tensors or dispatching kernels."""
    trace = SceneTrace({}, {})
    outputs = trace.stages

    def keep(stage: str, output: torch.Tensor) -> None:
        outputs[stage] = output.detach()

    def tap[**P](
        stage: str, operation: Callable[P, torch.Tensor]
    ) -> Callable[P, torch.Tensor]:
        def forward(*args: P.args, **kwargs: P.kwargs) -> torch.Tensor:
            output = operation(*args, **kwargs)
            keep(stage, output)
            return output

        return forward

    def record(
        stage: str,
    ) -> Callable[[torch.nn.Module, tuple[object, ...], torch.Tensor], None]:
        def save(
            _module: torch.nn.Module, _inputs: tuple[object, ...], output: torch.Tensor
        ) -> None:
            keep(stage, output)

        return save

    def pooled(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        (value_input,) = inputs
        keep("value_input", value_input)

    def printing(definition: int) -> torch.Tensor:
        nonlocal outputs
        outputs = trace.printings.setdefault(definition, {})
        try:
            result = encode_printing(definition)
            keep("printing sum", result)
            return result
        finally:
            outputs = trace.stages

    encode_printing = model.encode_printing
    with ExitStack() as hooks:
        hooks.enter_context(patch.object(model, "encode_printing", printing))
        if fixed_programs is not None:
            hooks.enter_context(
                patch.object(model, "encode_programs", return_value=fixed_programs)
            )
        for method in (
            "encode_program_tokens",
            "pool_programs",
            "encode_programs",
            "encode_nodes",
        ):
            hooks.enter_context(
                patch.object(model, method, tap(method, getattr(model, method)))
            )
        hooks.callback(
            model.edge_norm.register_forward_hook(record("edge_norm")).remove
        )
        for stage, block in enumerate(model.blocks):
            for name in ("qkv", "output", "mlp"):
                hooks.callback(
                    getattr(block, name)
                    .register_forward_hook(record(f"block {stage + 1} {name}"))
                    .remove
                )
            hooks.callback(
                block.register_forward_hook(record(f"block {stage + 1}")).remove
            )
        hooks.callback(model.norm.register_forward_hook(record("trunk")).remove)
        hooks.callback(
            model.value_node.register_forward_hook(record("value_node")).remove
        )
        hooks.callback(model.value.register_forward_pre_hook(pooled).remove)
        hooks.callback(model.value.register_forward_hook(record("value")).remove)
        yield trace


def parity_digest(value: object) -> str:
    digest = sha256()

    def add(item: object) -> None:
        if isinstance(item, torch.Tensor):
            digest.update(repr((item.dtype, tuple(item.shape))).encode())
            digest.update(item.detach().cpu().numpy().tobytes())
        elif is_dataclass(item) and not isinstance(item, type):
            add(
                tuple((field.name, getattr(item, field.name)) for field in fields(item))
            )
        elif isinstance(item, tuple):
            digest.update(f"({len(item)})".encode())
            for part in item:
                add(part)
        else:
            digest.update(repr(item).encode() + b"\0")

    add(value)
    return digest.hexdigest()


def trace_deltas(
    first: dict[str, torch.Tensor], second: dict[str, torch.Tensor]
) -> dict[str, float]:
    assert first.keys() == second.keys()
    return {
        stage: (value.float() - second[stage].float()).abs().max().item()
        if value.numel()
        else 0.0
        for stage, value in first.items()
    }


def print_printing_trace(
    model: ScenePolicy,
    cold: SceneTrace,
    warmup: SceneTrace,
    partial: SceneTrace,
    full: SceneTrace,
    learned: SceneTrace,
    check: Callable[..., None],
) -> None:
    stages = (
        "encode_programs",
        "encode_nodes",
        "trunk",
        "value_node",
        "value_input",
        "value",
    )
    comparisons = {}
    warm = warmup.printings | partial.printings
    assert cold.printings.keys() == warm.keys() == learned.printings.keys()
    for source, trace, printings in (
        ("partial", partial, warm),
        ("full", full, {}),
        ("learner", learned, learned.printings),
    ):
        comparisons[source] = {
            "printing_deltas": {
                definition: trace_deltas(cold.printings[definition], printing)
                for definition, printing in printings.items()
            },
            "forward_deltas": trace_deltas(
                {stage: cold.stages[stage] for stage in stages},
                {stage: trace.stages[stage] for stage in stages},
            ),
            "worst_row": int(
                (cold.stages["value"] - trace.stages["value"]).abs().argmax()
            ),
        }
    print(f"Scene {model.config.encoder} printing trace " + json.dumps(comparisons))
    for definition, printing in warm.items():
        check(
            printing, cold.printings[definition], label=f"cached printing {definition}"
        )


def print_scene_parity_trace(
    model: ScenePolicy,
    learner: Learner,
    admitted: PreparedScene[torch.Tensor],
    step: int,
    uncached: SceneTrace,
    learned: SceneTrace,
    check: Callable[..., None],
    atol: float,
) -> None:
    def capture(
        grad: bool, programs: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        with (
            scene_forward_trace(model, programs) as trace,
            torch.set_grad_enabled(grad),
            learner.forward_precision(),
        ):
            model.forward_distribution(admitted)
        return trace.stages

    uncached, learned = uncached.stages, learned.stages
    outcomes = {}
    for mode, grad, original in (("no_grad", False, uncached), ("grad", True, learned)):
        repeats = [capture(grad) for _ in range(2)]
        pairs = [(original, repeat) for repeat in repeats] + [tuple(repeats)]
        repeat_deltas = [trace_deltas(*pair) for pair in pairs]
        outcomes[mode] = {
            stage: max(delta[stage] for delta in repeat_deltas) for stage in original
        }
    programs = learned["encode_programs"]
    differences = trace_deltas(uncached, learned)
    row = int((uncached["value"] - learned["value"]).abs().argmax().item())
    fixed_no_grad, fixed_grad = capture(False, programs), capture(True, programs)
    print(
        "Scene forward trace "
        + json.dumps(
            {
                "encoder": model.config.encoder,
                "adam_steps": step,
                "weights_sha256": parity_digest(tuple(model.state_dict().items())),
                "prepared_sha256": parity_digest(admitted),
                "worst_row": row,
                "worst_row_values": [
                    trace["value"][row].item() for trace in (uncached, learned)
                ],
                "first_difference": next(
                    (stage for stage, delta in differences.items() if delta), None
                ),
                "between_modes": differences,
                "within_mode": outcomes,
                "same_programs_between_modes": trace_deltas(fixed_no_grad, fixed_grad),
            }
        )
    )
    if differences["encode_program_tokens"] == 0:
        check(uncached["pool_programs"], learned["pool_programs"], label="runtime pool")
    check(
        fixed_no_grad["value"],
        fixed_grad["value"],
        label="fixed program critic",
        atol=atol,
    )


def test_tla_scene_scale_bench_declarations() -> None:
    stage_a = tla_scene_scale.training_jobs(stage="bench-a")
    stage_b = tla_scene_scale.training_jobs(stage="bench-b")
    encoder_rows = tla_scene_scale.training_jobs(stage="bench-encoder-rows")
    assert {job.config.scene.encoder for job in stage_a} == {"gru", "transformer"}
    assert [job.config for job in encoder_rows] == [
        job.config.model_copy(update={"rows": 256}) for job in stage_a
    ]
    assert sum(job.max_usd for job in encoder_rows if job.max_usd is not None) == 0.75
    arms = stage_a + stage_b + encoder_rows
    assert len({job.name for job in arms}) == 10
    assert {job.max_hours for job in arms} == {0.8}
    assert sum(job.max_usd for job in stage_a + stage_b if job.max_usd is not None) == 3
    assert {(job.config.streams, job.config.updates) for job in arms} == {(256, 8)}
    wide = SceneConfig(384, 6, 8)
    assert {job.config.rows for job in arms if job.config.scene == wide} == {64, 256}
    score = tla_scene_scale.report().score
    assert score is not None and score.table == "plays"


def test_tla_scene_scale_pace_uses_endpoint_recipe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tla_trophy, "playable", fixture_pools)
    pace = tla_scene_scale.training_jobs(stage="encoder-pace")
    endpoints = tla_scene_scale.training_jobs()
    for probe, endpoint in zip(pace, endpoints, strict=True):
        assert probe.name != endpoint.name
        assert probe.seeds == endpoint.seeds == (40901, 40902)
        assert (endpoint.config.updates, endpoint.config.checkpoint_every) == (300, 50)
        learning = tla_scene_scale.settings(endpoint.config).learning
        assert isinstance(learning, DampedPolicyLearning)
        schedule = learning.iteration_schedule
        assert schedule is not None
        assert (schedule.steps, schedule.reference_steps) == (2000, 10_000)
        assert probe.config == endpoint.config.model_copy(
            update={"updates": 4, "checkpoint_every": 4}
        )
        assert probe.train == endpoint.train
        assert probe.setup == endpoint.setup


def test_scene_scale_rendezvous_waits_for_all_four_writers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ETUDE_TRACK_DIR", str(tmp_path / "track"))
    monkeypatch.setenv("ETUDE_EXPERIMENT", "tla_scene_scale")
    monkeypatch.setenv("ETUDE_ATTEMPT", "fixture-attempt")
    monkeypatch.setenv("ETUDE_COMMIT", "same-commit")
    shared = tmp_path / "scene-encoders" / "tla_scene_scale"
    pace, *_ = tla_scene_scale.training_jobs(stage="encoder-pace")
    endpoint, *_ = tla_scene_scale.training_jobs()
    first = "gru@40901"
    pace_peers = shared / tla_scene_scale.PACE_COHORT / "same-commit"
    pace_peers.mkdir(parents=True)
    for label in tla_scene_scale.ENCODER_COHORT:
        (pace_peers / label).touch()
    monkeypatch.setenv("ETUDE_JOB_NAME", pace.name)
    assert tla_scene_scale.wait_for_encoder_writers(pace.config, 40901) == pace_peers

    peers = shared / tla_scene_scale.ENDPOINT_COHORT / "same-commit"
    outstanding = ["transformer@40901", "gru@40902", "transformer@40902"]
    expected = {first}

    def start_peer(seconds: float) -> None:
        assert seconds > 0
        assert {path.name for path in peers.iterdir()} == expected
        label = outstanding.pop(0)
        (peers / label).touch()
        expected.add(label)

    monkeypatch.setattr(tla_scene_scale, "sleep", start_peer)
    monkeypatch.setenv("ETUDE_JOB_NAME", endpoint.name)
    assert tla_scene_scale.wait_for_encoder_writers(endpoint.config, 40901) == peers
    assert not outstanding

    with pytest.raises(TimeoutError, match="Scene writers did not start: gru@40902"):
        tla_scene_scale.wait_for_encoders(tmp_path / "another-commit", first, timeout=0)


def test_shared_pace_excludes_warmup_and_updates_straddling_the_window() -> None:
    pace = tla_scene_scale.PaceUpdate
    writers = [
        [
            pace(
                label,
                update,
                start + (update - 1) * step,
                start + update * step,
                16,
                0.6,
                0.4,
            )
            for update in range(1, 5)
        ]
        for label, start, step in (
            ("gru@40901", 0, 10),
            ("gru@40902", 5, 10),
            ("transformer@40901", 15, 20),
            ("transformer@40902", 16, 18),
        )
    ]
    qualifying = tla_scene_scale.shared_pace_updates([0, 5, 15, 16], writers)
    assert [(row.writer, row.update) for row in qualifying] == [
        ("gru@40901", 3),
        ("gru@40901", 4),
        ("gru@40902", 3),
    ]
    assert not tla_scene_scale.shared_pace_updates([0, 5, 15, 16], writers[:3])


@pytest.mark.parametrize(
    ("stage", "name"),
    [
        *[("encoders", job.name) for job in tla_scene_scale.training_jobs()],
        ("bench-b", "bench-w384l8-gru-r256-fp32-critic"),
    ],
)
def test_tla_scene_scale_cpu_smoke(
    stage: tla_scene_scale.Stage,
    name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not corpus_path().is_file():
        pytest.skip("fetch the pinned TLA trophy corpus to run the CPU smoke")
    (job,) = [
        job for job in tla_scene_scale.training_jobs(stage=stage) if job.name == name
    ]
    smoke = job.smoke
    assert smoke is not None
    monkeypatch.setenv("ETUDE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ETUDE_TRACK_DIR", str(tmp_path / "track"))
    monkeypatch.setenv("ETUDE_OUT", str(tmp_path / "out"))
    monkeypatch.setenv("ETUDE_EXPERIMENT", "tla_scene_scale")
    monkeypatch.setenv("ETUDE_RUN", f"{job.name}@40901")
    monkeypatch.setenv("ETUDE_JOB_NAME", job.name)
    monkeypatch.setenv("ETUDE_SEED", "40901")

    def reject_v11_model(*args: object, **kwargs: object) -> None:
        raise AssertionError("Scene constructed a v11 ModelConfig")

    with monkeypatch.context() as scoped:
        scoped.setattr(ModelConfig, "__init__", reject_v11_model)
        job.train(smoke)
        original = tla_scene_scale.settings(smoke)
        policy = tmp_path / "out" / "policies" / "00000001-raw.safetensors"
        loaded, _ = TorchBackend().load_policy(policy)
        (record,) = (tmp_path / "out").glob("runs/**/_training/config.json")
        recorded = json.loads(record.read_bytes())["settings"]
        reconstructed = SelfPlay.model_validate(
            {**recorded, "deck_source": original.deck_source}
        )
    assert isinstance(loaded, ScenePolicy)
    assert loaded.config == job.config.scene
    assert (
        loaded.blocks[0].mlp[0].out_features
        == loaded.config.width * loaded.config.heads
    )
    assert loaded.parameter_count == sum(p.numel() for p in loaded.parameters())
    assert recorded["scene"] == smoke.model_dump(mode="json")["scene"]
    assert "model" not in recorded
    assert reconstructed == original and reconstructed.model is None
    with pytest.raises(ValueError, match="complete world policy vocabulary"):
        SelfPlay.model_validate(
            {**recorded, "deck_source": original.deck_source, "scene": None}
        )
    saved = read_state(tmp_path / "out" / "state")
    assert saved is not None and saved.record.at["updates"] == 1
    (evaluation,) = tla_scene_scale.eval_jobs(
        observe(tmp_path / "track", "tla_scene_scale")
    )
    assert len(evaluation.tournament.seatings) == 1
    assert evaluation.tournament.name == f"{name}-smoke-vs-screen-ep2"
    assert evaluation.checkpoints[0].at["updates"] == 1
    assert evaluation.checkpoints[0].line == f"{name}@40901"


@contextmanager
def _deterministic_algorithms(enabled: bool) -> Iterator[None]:
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(enabled)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


@contextmanager
def _scene_block_trace(
    model: ScenePolicy,
) -> Iterator[dict[str, torch.Tensor]]:
    trace: dict[str, torch.Tensor] = {}

    def capture(
        name: str,
        _module: torch.nn.Module,
        args: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        trace[f"{name}:input"] = args[0].detach()
        trace[f"{name}:output"] = output.detach()

    def pool(table: ProgramTable[torch.Tensor], states: torch.Tensor) -> torch.Tensor:
        pooled = ScenePolicy.pool_programs(table, states)
        trace["program_pool:input"] = states.detach()
        trace["program_pool:output"] = pooled.detach()
        return pooled

    with ExitStack() as stack:
        stack.enter_context(patch.object(model, "pool_programs", side_effect=pool))
        for name, module in model.named_modules():
            if isinstance(module, (torch.nn.Linear, torch.nn.LayerNorm)):
                hook = module.register_forward_hook(partial(capture, name))
                stack.callback(hook.remove)
        yield trace


def _max_error(left: torch.Tensor, right: torch.Tensor) -> float:
    return (left.float() - right.float()).abs().max().item() if left.numel() else 0.0


@pytest.mark.parametrize(("device", "precision", "atol"), PARITY_DEVICES)
def test_scene_block_attribution(
    device: str,
    precision: Precision,
    atol: float,
) -> None:
    warm, rows = _parity_rows()
    with TorchBackend().runtime.scoped(1, precision, device):
        model = _parity_policy(tla_frontier.LARGE).to(device).train()
        learner = Learner(
            model, device, minibatch_rows=16, execution_rows=16, precision=precision
        )
        host = model.prepare_admitted(rows)
        digest = sha256()
        for inputs in (model.prepare_admitted(warm), host):
            for name, array in array_fields(inputs, np.ndarray).items():
                digest.update(f"{name} {array.shape} {array.dtype}\0".encode())
                digest.update(array.tobytes())
        print(
            f"w{model.config.width}l{model.config.depth}, {device} {precision}, "
            f"inputs {digest.hexdigest()}, weights {tla_scene_timing.weight_digest(model)}"
        )
        admitted = on_device(host, device)
        assert isinstance(admitted, PreparedScene)
        table = admitted.programs
        with torch.no_grad(), learner.forward_precision():
            previous_tf32 = torch.backends.cudnn.allow_tf32
            torch.backends.cudnn.allow_tf32 = False
            try:
                printings = model.encode_printings(table.card_definitions)
            finally:
                torch.backends.cudnn.allow_tf32 = previous_tf32

        with patch.object(model, "encode_printings", return_value=printings) as encode:
            for deterministic in (False, True):
                with _deterministic_algorithms(deterministic):
                    _compare_block_forwards(model, learner, admitted, atol)
        assert encode.call_args_list
        assert all(
            call.args == (table.card_definitions,) for call in encode.call_args_list
        )


def _compare_block_forwards(
    model: ScenePolicy,
    learner: Learner,
    admitted: PreparedScene[torch.Tensor],
    atol: float,
) -> None:
    runs: list[dict[str, torch.Tensor]] = []
    for grad in (True, True, False, False):
        with (
            torch.set_grad_enabled(grad),
            learner.forward_precision(),
            _scene_block_trace(model) as trace,
        ):
            logits, values = model.forward_distribution(admitted)
            assert values.requires_grad == grad
        logs = policy_logs(logits.detach().float(), admitted.legal, check_numerics=True)
        trace["legal_logs"] = logs[admitted.legal]
        trace["values"] = values.detach().flatten()
        runs.append(trace)
    print("deterministic algorithms", torch.are_deterministic_algorithms_enabled())
    modules = dict(model.named_modules())
    for label, left, right in (
        ("grad repeat", runs[0], runs[1]),
        ("no-grad repeat", runs[2], runs[3]),
        ("grad vs no-grad (first)", runs[0], runs[2]),
        ("grad vs no-grad (second)", runs[1], runs[3]),
    ):
        assert list(left) == list(right)
        errors = {key: _max_error(left[key], right[key]) for key in left}
        assert all(torch.isfinite(values).all() for values in right.values())
        print(
            label,
            "score max errors",
            {key: errors[key] for key in ("legal_logs", "values")},
        )
        print(
            label,
            "first stage differences",
            [(key, error) for key, error in errors.items() if error][:10],
        )
        print(
            label,
            "block-0 MLP errors",
            {
                key: error
                for key, error in errors.items()
                if key.startswith("blocks.0.mlp")
            },
        )
        print(
            label,
            "per-position [left value, right value, max legal log error]",
            [
                (a, b, diff.max().item())
                for a, b, diff in zip(
                    left["values"].tolist(),
                    right["values"].tolist(),
                    (left["legal_logs"] - right["legal_logs"])
                    .abs()
                    .split(admitted.legal.sum(dim=1).tolist()),
                    strict=True,
                )
            ],
        )
        suspect = next((name for name in modules if errors.get(f"{name}:output")), None)
        for name in dict.fromkeys(("blocks.0.mlp.0", "blocks.0.mlp.2", suspect)):
            if name is None:
                continue
            inputs = left[f"{name}:input"]
            repeated = []
            for grad in (True, True, False, False):
                with torch.set_grad_enabled(grad), learner.forward_precision():
                    repeated.append(modules[name](inputs).detach())
            print(
                label,
                name,
                "identical-input errors [grad repeat, no-grad repeat, cross-mode]",
                [
                    _max_error(repeated[0], repeated[1]),
                    _max_error(repeated[2], repeated[3]),
                    _max_error(repeated[0], repeated[2]),
                ],
            )
        if admitted.legal.device.type == "cpu":
            assert errors["legal_logs"] <= atol and errors["values"] <= atol


def test_learner_trace_uses_first_execution_chunk_after_filtering(
    tmp_path: Path,
) -> None:
    config = tla_scene_timing.reading(
        tla_scene_timing.TimingConfig(device="cpu"),
        tla_scene_timing.Arm("v11", 1, 4),
    ).model_copy(update={"trace_out": tmp_path})
    learning = DampedPolicyLearning(
        gradient="damped_policy", filter_scope="actor_critic"
    )
    with TorchBackend().runtime.scoped(1, "float32", "cpu"):
        agent = _agent()
        collector = _collector(agent)
        try:
            batch = collect(collector, agent, 1)
        finally:
            close_collector(collector)
        learner = Learner(agent, "cpu", minibatch_rows=4, execution_rows=4)
        targets = compute_batch_targets(
            learner, AdmittedRollout(agent, batch), learning
        )
        # Admission sees [1, 4, 7] together. The original window ends before 4.
        targets = replace(targets, retained=np.array([1, 4, 7], dtype=np.int64))
        with (
            patch.object(tla_scene_timing, "trace_minibatch") as trace,
            tla_scene_timing.trace_learner(config),
        ):
            result = update_damped_iteration(
                learner,
                batch,
                learning,
                1,
                targets=targets,
            )
        assert result["numerical"]["optimizer_steps"] == 2
        trace.assert_called_once()
        np.testing.assert_array_equal(trace.call_args.args[3], [1])


def test_scene_trains_on_complete_tla_games(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = tla_frontier.settings(
        tla_frontier.FrontierConfig(
            size=tla_frontier.SMALL,
            device="cpu",
            streams=2,
            workers=2,
            updates=1,
            policy_input="scene",
        )
    )
    scene = settings.scene
    assert scene is not None and settings.model is None
    with TorchBackend().runtime.scoped(1, settings.precision, "cpu"):
        torch.manual_seed(40902)
        agent = ScenePolicy(
            scene.width,
            scene.heads,
            depth=scene.depth,
        )
        learner = Learner(agent, "cpu", minibatch_rows=32, execution_rows=16)
        numerics = CollectionSession(device="cpu", seed=50902)
        errors = GameErrorPolicy(unreadable_threshold=0.01, recover_capacity=True)
        ledger, _ = open_ledger(tmp_path / "attempts.jsonl", errors)
        collector = open_collector(
            SceneSpace.from_config(settings.observation),
            Match(root_match(settings)),
            Reward(RewardConfig()),
            num_envs=settings.streams,
            execution_rows=1,
            seed=50902,
            opponent_mode="self",
            deck_source=settings.deck_source,
            workers=settings.workers,
            numerics=numerics,
            game_errors=errors,
            record_attempt=partial(append_attempt, ledger, context={}),
        )
        unreadable_slots(collector._env, monkeypatch, {2: 1})
        try:
            batch = collect(collector, agent, settings.transitions)
            assert collector.stats.games >= settings.streams
        finally:
            close_collector(collector)
        rows = batch.observation_selection
        assert isinstance(rows, SceneRows)
        assert batch.trajectories is not None
        assert {span.seat for span in batch.trajectories} == {0, 1}
        assert not len(batch.next_done)
        for span in batch.trajectories:
            assert batch.dones[span.stop - 1, 0]
            assert all(
                scene.viewer == span.seat
                for scene in rows.scenes[span.start : span.stop]
            )
        np.testing.assert_array_equal(batch.rewards[~batch.dones], 0)
        np.testing.assert_array_equal(
            rows.action_counts, batch.action_data.legal_counts
        )
        assert all(
            np.count_nonzero(scene.edges["offered"] == action) == 1
            for scene, action in zip(rows.scenes, batch.actions.ravel(), strict=True)
        )
        critic = learner.agent.value_node.weight
        before = critic.detach().clone()
        result = update_damped_iteration(
            learner, batch, tla_frontier.learning(tla_frontier.SMALL), 1
        )
        assert result["numerical"]["optimizer_steps"] > 0
        assert result["numerical"]["nonfinite_count"] == 0
        assert critic.isfinite().all()
        assert not torch.equal(critic, before)
        attempts = [
            GameAttempt.model_validate(json.loads(line)["attempt"])
            for line in ledger.path.read_text().splitlines()
        ]
        assert attempts[0].outcome == "unreadable"
        assert attempts[0].stream == 1
        assert attempts[0].seed == 50903
        assert len(attempts[0].actions) == 1
        assert attempts[0].discarded_samples == 1
        assert attempts[0].unreadable_site == WORD
        assert attempts[0].error == ERROR
        assert attempts[0].frame_json
        assert {a.seed for a in attempts[1:] if a.outcome == "completed"} >= {
            50902,
            50905,
        }
        assert collector.game_error_state.unreadable_counts == {WORD: 1}


def unreadable_slots(
    env: RecordedVectorEnv,
    monkeypatch: pytest.MonkeyPatch,
    reads: dict[int, int],
    *,
    required_card_frames: bool = False,
) -> None:
    """Substitute one native result in chosen calls, keeping healthy rows native."""
    native = env.native
    calls = 0

    class FailingProjection:
        def __getattr__(self, name: str) -> Any:
            return getattr(native, name)

        def _scene_rows(
            self, mask: list[bool], capacity: int, overflow: str, card_frames: bool
        ) -> tuple[dict[str, bytes], list[tuple[int, str, str]]]:
            nonlocal calls
            calls += 1
            slot = reads.get(calls)
            if slot is None or card_frames != required_card_frames:
                return native._scene_rows(mask, capacity, overflow, card_frames)
            assert mask[slot]
            readable = mask.copy()
            readable[slot] = False
            tables, failures = native._scene_rows(
                readable, capacity, overflow, card_frames
            )
            return tables, [*failures, (slot, WORD, ERROR)]

    monkeypatch.setattr(env, "native", FailingProjection())


def test_scene_replays_unreadable_decision_with_captured_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    space = SceneSpace(card_frames=True)
    errors = GameErrorPolicy()
    ledger, _ = open_ledger(tmp_path / "attempts.jsonl", errors)
    record = Mock(wraps=partial(append_attempt, ledger, context={}))
    with TorchBackend().runtime.scoped(1, "float32", "cpu"):
        agent = ScenePolicy(16, 2, depth=1, space=space, card_frames=True)
        collector = open_collector(
            space,
            Match(),
            Reward(RewardConfig()),
            num_envs=1,
            seed=609,
            opponent_mode="self",
            numerics=CollectionSession(device="cpu", seed=609),
            game_errors=errors,
            record_attempt=record,
        )
        try:
            unreadable_slots(
                collector._env, monkeypatch, {2: 0}, required_card_frames=True
            )
            with pytest.raises(GameErrorLimit, match="unreadable_game_rate_exceeded"):
                collect(collector, agent, 2)
        finally:
            close_collector(collector)

    entry = json.loads(ledger.path.read_bytes())
    attempt = GameAttempt.model_validate(entry["attempt"])
    assert len(attempt.actions) == 1
    assert attempt.outcome == "unreadable"

    projected_layouts: list[bool] = []

    def reject_word(env: managym.Env, count: int, *, card_frames: bool) -> _Scene:
        projected_layouts.append(card_frames)
        if card_frames:
            raise managym.AgentError(ERROR)
        return _scene(env, count, card_frames=card_frames)

    monkeypatch.setattr(scene_rows, "_scene", reject_word)
    _, captured = record.call_args.args
    assert game_errors.replay_attempt(captured)["matches_error"]
    monkeypatch.setattr(
        sys, "argv", ["game_errors", str(ledger.path), "--attempt", "1", "--worker"]
    )
    game_errors.main()
    replay = json.loads(capsys.readouterr().out)
    assert projected_layouts == [True, True]
    assert replay["status"] == "failed"
    assert replay["matches_runtime"]
    assert replay["at_retained_failure"]
    assert replay["matches_binding"]
    assert replay["matches_error"]
    assert replay["error"] == ERROR

    legacy = tmp_path / "legacy.jsonl"
    legacy.write_text(json.dumps({**entry, "context": {}}) + "\n")
    monkeypatch.setattr(
        sys, "argv", ["game_errors", str(legacy), "--attempt", "1", "--worker"]
    )
    game_errors.main()
    replay = json.loads(capsys.readouterr().out)
    assert projected_layouts == [True, True, False]
    assert replay["status"] == "advanced"
    assert replay["matches_binding"]


@pytest.mark.parametrize(("threshold", "failures"), [(0, 1), (0.01, 2)])
def test_scene_stops_past_unreadable_bound_and_reopens_receipts(
    threshold: float, failures: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    space = SceneSpace()
    agent = ScenePolicy(16, 2, depth=1, space=space)
    errors = GameErrorPolicy(unreadable_threshold=threshold)
    ledger, _ = open_ledger(tmp_path / "first.jsonl", errors)
    collector = open_collector(
        space,
        Match(),
        Reward(RewardConfig()),
        num_envs=1,
        seed=609,
        opponent_mode="self",
        numerics=CollectionSession(device="cpu", seed=609),
        game_errors=errors,
        record_attempt=partial(append_attempt, ledger, context={}),
    )
    unreadable_slots(
        collector._env, monkeypatch, dict.fromkeys(range(1, failures + 1), 0)
    )
    try:
        with pytest.raises(
            GameErrorLimit, match=rf"unreadable_game_rate_exceeded.*{WORD[1:-1]}"
        ):
            collect(collector, agent, 2)
        assert collector.game_error_state.unreadable_counts == {WORD: failures}
    finally:
        close_collector(collector)
    _, reopened = open_ledger(
        tmp_path / "second.jsonl", errors, parents=[str(ledger.path)]
    )
    assert reopened == collector.game_error_state
    assert reopened.attempted == failures
    assert reopened.discarded_samples == 0


def test_scene_projection_error_aborts_update_with_current_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scope = CaptureScope(tmp_path)
    space = SceneSpace()
    agent = ScenePolicy(16, 2, depth=1, space=space)
    numerics = CollectionSession(device="cpu", seed=609)
    with capture_scope(scope):
        collector = open_collector(
            space,
            Match(),
            Reward(RewardConfig()),
            num_envs=1,
            seed=609,
            opponent_mode="self",
            numerics=numerics,
        )
        env = collector._env
        unreadable_slots(env, monkeypatch, {2: 0})
        try:
            with pytest.raises(
                managym.AgentError, match="unadmitted Scene program word"
            ):
                collect(collector, agent, 2)
            (receipt,) = scope.paths
            (game,) = GameRecord.model_validate_json(receipt.read_bytes()).games
            assert game.seed == 609
            assert len(game.actions) == 1
            assert game.frame == env.native.semantic_decision_frames_json([True])[0]
        finally:
            close_collector(collector)
