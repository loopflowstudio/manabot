"""Reduced native Scene rows and a collection/learner gate for training shapes."""

from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from manabot.backends.torch import learner as torch_learner
from manabot.backends.torch.arrays import on_device
from manabot.backends.torch.checkpoint import TorchBackend
from manabot.backends.torch.collection import CollectionSession
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.rl import policy_logs
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.infra.identity import file_sha256
from manabot.infra.profiler import Profiler
from manabot.scene.input import JaggedPrograms, PreparedScene
from manabot.scene.rows import SceneRows
from manabot.training.learning import Precision
from manabot.verify.text_observation import priority_root
from managym._managym import _scene
from managym.decision import DecisionFrame


def reordered_opt_rows(*, card_frames: bool = False) -> SceneRows:
    """Alternate two native buffers in post-cast, opening order."""
    env = priority_root(("Opt", "Unsummon"), ("Island", "Island", "Hill Giant"))
    opening = SceneRows.from_scene(_scene(env, card_frames=card_frames), 64)
    opening_offers = DecisionFrame.from_json(env.semantic_decision_frame_json()).offers
    opt = next(
        offer["id"]
        for offer in opening_offers
        if offer.get("public_commitment") == {"kind": "cast", "card": "Opt"}
    )
    env.step(opt)
    for offer in DecisionFrame.from_json(env.semantic_decision_frame_json()).offers:
        if offer["verb"] == "pay_cost":
            env.step(offer["id"])
            break
    after_cast = SceneRows.from_scene(_scene(env, card_frames=card_frames), 64)
    retained = SceneRows.concatenate((opening, after_cast))
    return retained.select(np.tile([1, 0], 8))


def parity_rows(*, card_frames: bool = False) -> tuple[SceneRows, SceneRows]:
    warm = SceneRows.from_scene(
        _scene(priority_root((), ("Island",)), card_frames=card_frames), 64
    )
    return warm, reordered_opt_rows(card_frames=card_frames)


def describe_regrouping(
    model: ScenePolicy,
    learner: Learner,
    full: PreparedScene[torch.Tensor],
    subset: PreparedScene[torch.Tensor],
    indices: tuple[int, ...],
) -> None:
    """Locate critic drift without changing which forwards pass the gate."""

    def readouts(rows: PreparedScene[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        inputs = []

        def capture(_module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
            inputs.append(args[0].detach())

        handles = [
            layer.register_forward_pre_hook(capture)
            for layer in (model.value[0], model.value[2])
        ]
        try:
            with learner.forward_precision():
                _, values = model.forward_distribution(rows)
        finally:
            for handle in handles:
                handle.remove()
        return (*inputs, values.detach())

    def compare(label: str) -> float:
        left, right = readouts(full), readouts(subset)
        errors = [
            (a[list(indices)].float() - b.float()).abs().max().item()
            for a, b in zip(left, right, strict=True)
        ]
        with torch.no_grad(), torch.autocast(full.legal.device.type, enabled=False):
            activation = left[1]
            final = model.value[2]
            linear = torch.nn.functional.linear
            gemm_error = (
                (
                    linear(activation, final.weight, final.bias)[list(indices)]
                    - linear(activation[list(indices)], final.weight, final.bias)
                )
                .abs()
                .max()
                .item()
            )
        print(
            f"{label}: critic input={errors[0]:.8g} projection input={errors[1]:.8g} "
            f"value={errors[2]:.8g} fixed-input scalar GEMM={gemm_error:.8g}",
            flush=True,
        )
        return errors[0]

    if compare("grad-enabled full vs regrouped"):
        table = full.programs
        with torch.no_grad(), learner.forward_precision():
            vectors = model.encode_printings(table.card_definitions)
        by_definition = dict(zip(table.card_definitions, vectors, strict=True))

        def fixed_printings(definitions: tuple[int, ...]) -> torch.Tensor:
            return torch.stack(
                [by_definition[definition] for definition in definitions]
            )

        with patch.object(model, "encode_printings", side_effect=fixed_printings):
            compare("grad-enabled full vs regrouped, fixed printings")


def assert_scene_parity(
    model: ScenePolicy,
    device: str,
    precision: Precision,
    atol: float,
    tmp_path: Path,
    *,
    regroup: tuple[int, ...] = (),
    check_printings: Callable[[ScenePolicy, tuple[int, ...], int], None] | None = None,
) -> None:
    backend = TorchBackend()
    encoder = model.config.encoder
    card_frames = model.config.card_frames
    warm, rows = parity_rows(card_frames=card_frames)
    shape = f"w{model.config.width}l{model.config.depth}"
    # Exercise fused Adam on CPU too, independently of its runtime default.
    adam = (
        patch.object(torch_learner, "_use_fused_adam", return_value=True)
        if device == "cpu"
        else nullcontext()
    )
    with adam:
        learner = Learner(
            model, device, minibatch_rows=16, execution_rows=16, precision=precision
        )
    assert learner.optimizer.param_groups[0]["fused"]
    session = CollectionSession(device=device, seed=609, precision=precision)
    original = model.words.weight.detach().clone()
    regrouped = (
        on_device(model.prepare_admitted(rows.select(np.asarray(regroup))), device)
        if regroup
        else None
    )
    for step in range(2):
        collected = {}
        if regrouped is not None:
            with session.scope(model) as collection:
                collected["cold"] = collection.sample(rows, Profiler())
        with (
            session.scope(model) as collection,
            patch.object(
                model, "encode_printing", wraps=model.encode_printing
            ) as encode,
        ):
            collection.sample(warm, Profiler())
            (warm_printing,) = [call.args[0] for call in encode.call_args_list]
            encode.reset_mock()
            sampled = collection.sample(rows, Profiler())
            collected["partial"] = sampled
            missing = [call.args[0] for call in encode.call_args_list]
            assert missing and warm_printing not in missing
            encode.reset_mock()
            collected["warm"] = collection.sample(rows, Profiler())
            encode.assert_not_called()
        admitted = on_device(model.prepare_admitted(rows), device)
        assert isinstance(admitted, PreparedScene)
        if encoder == "transformer":
            schedule = admitted.programs.schedule
            assert isinstance(schedule, JaggedPrograms)
            assert len(set(schedule.lengths)) > 1
        with learner.forward_precision():
            logits, values = model.forward_distribution(admitted)
        logs = policy_logs(logits.float(), admitted.legal, check_numerics=True)
        values = values.float()
        comparisons = [(list(range(len(rows))), admitted.legal, logs, values)]
        if regrouped is not None:
            with learner.forward_precision():
                regrouped_logits, regrouped_values = model.forward_distribution(
                    regrouped
                )
            regrouped_logs = policy_logs(
                regrouped_logits.float(), regrouped.legal, check_numerics=True
            )
            comparisons.append(
                (list(regroup), regrouped.legal, regrouped_logs, regrouped_values)
            )
        for indices, legal, learned_logs, learned_values in comparisons:
            legal_host = legal.cpu()
            learner_logs = learned_logs[legal].detach().cpu()
            learner_values = learned_values[:, 0].detach().float().cpu()
            for cache, response in collected.items():
                sampled_logs = torch.from_numpy(response.log_probabilities)[indices][
                    legal_host
                ]
                sampled_values = torch.from_numpy(response.values)[indices]
                print(
                    f"{shape} {encoder} card_frames={card_frames} {device} {precision} "
                    f"fused Adam steps={step} cache={cache} learner_rows={len(indices)} "
                    f"log-prob error={(sampled_logs - learner_logs).abs().max().item():.8g} "
                    f"value error={(sampled_values - learner_values).abs().max().item():.8g}"
                )
                torch.testing.assert_close(
                    sampled_logs, learner_logs, atol=atol, rtol=0
                )
                try:
                    torch.testing.assert_close(
                        sampled_values, learner_values, atol=atol, rtol=0
                    )
                except AssertionError:
                    if regrouped is not None:
                        assert isinstance(regrouped, PreparedScene)
                        describe_regrouping(
                            model, learner, admitted, regrouped, regroup
                        )
                    raise
        if check_printings is not None:
            with learner.forward_precision():
                check_printings(model, admitted.programs.card_definitions, step)
        if step == 0:
            actions = torch.from_numpy(sampled.actions).to(device)
            loss = (
                values.square().mean()
                - logs[torch.arange(len(rows), device=device), actions].mean()
            )
            assert learner.step(loss, 1.0).isfinite()
            layers = [model.blocks[index].qkv.weight for index in (0, -1)]
            if model.gru is None:
                layers.extend(model.transformer[index].qkv.weight for index in (0, -1))
            else:
                layers.append(model.gru.weight_ih_l0)
            for weight in layers:
                gradient = weight.grad
                assert gradient is not None
                assert gradient.isfinite().all() and gradient.count_nonzero()
            assert not torch.equal(original, model.words.weight)
    path = tmp_path / "updated.safetensors"
    backend.save_policy(model, model.observation_space, path, player_configs=None)
    restored, _ = backend.load_policy(path)
    assert isinstance(restored, ScenePolicy)
    restored.to(device).train()
    with torch.no_grad(), learner.forward_precision():
        reopened_logits, reopened_values = restored.forward_distribution(admitted)
    torch.testing.assert_close(reopened_logits, logits.detach(), atol=atol, rtol=0)
    torch.testing.assert_close(
        reopened_values.float(), values.detach(), atol=atol, rtol=0
    )
    print(f"reopened {path.name} sha256={file_sha256(path)}", flush=True)
