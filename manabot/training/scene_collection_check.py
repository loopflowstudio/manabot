"""Reduced native Scene rows and a collection/learner gate for training shapes."""

from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from manabot.backends.torch import learner as torch_learner
from manabot.backends.torch.arrays import on_device
from manabot.backends.torch.checkpoint import TorchBackend
from manabot.backends.torch.collection import CollectionSession
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.rl import policy_logs
from manabot.backends.torch.scene_policy import SceneInference, ScenePolicy
from manabot.infra.identity import file_sha256
from manabot.infra.profiler import Profiler
from manabot.scene.input import JaggedPrograms, PreparedScene
from manabot.scene.rows import SceneRows
from manabot.training.learning import Precision
from manabot.training.rollout.numerics import SampledRows
from manabot.verify.text_observation import priority_root
from managym._managym import _scene
from managym.decision import DecisionFrame

PARITY_REGROUP = (13, 3, 8, 1, 15)
BF16_KERNEL_VALUE_ATOL = 1e-2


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


def assert_grouping_parity(
    sampled: SampledRows,
    logs: torch.Tensor,
    values: torch.Tensor,
    legal: torch.Tensor,
    *,
    label: str,
    atol: float,
    precision: Precision,
    regroup: tuple[int, ...] = (),
    cache_split: bool = False,
    different_kernel: bool = False,
) -> None:
    """Compare corresponding legal offers and scalar values in learner row order."""
    collector_logs = torch.from_numpy(sampled.log_probabilities)
    collector_values = torch.from_numpy(sampled.values)
    if regroup:
        collector_logs = collector_logs[list(regroup)]
        collector_values = collector_values[list(regroup)]
    collector_logs = collector_logs[legal.cpu()]
    learner_logs = logs[legal].detach().cpu()
    learner_values = values.detach().float().flatten().cpu()
    print(
        f"{label} learner_rows={len(values)} "
        f"log-prob error={(collector_logs - learner_logs).abs().max().item():.8g} "
        f"value error={(collector_values - learner_values).abs().max().item():.8g}",
        flush=True,
    )
    torch.testing.assert_close(collector_logs, learner_logs, atol=atol, rtol=0)
    # BF16 changes rounding when retained rows or incremental card-cache misses
    # run a different GEMM batch shape than the learner's full minibatch.
    # Compiled collection also changes kernels even when the batch is identical.
    value_atol = (
        BF16_KERNEL_VALUE_ATOL
        if precision == "bf16" and (regroup or cache_split or different_kernel)
        else atol
    )
    torch.testing.assert_close(
        collector_values, learner_values, atol=value_atol, rtol=0
    )


def report_critic_roundoff[T](
    forward: Callable[[T], tuple[torch.Tensor, torch.Tensor]],
    full: T,
    subset: T,
    full_values: torch.Tensor,
    subset_values: torch.Tensor,
    *,
    label: str,
    comparison: tuple[str, str] = ("full", "regrouped"),
) -> None:
    """Report BF16 drift when a float32 reference is available."""
    # CUDA FlashAttention is BF16 here. Use math SDPA for the float32 reference.
    matmul_precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        with (
            torch.no_grad(),
            torch.autocast(full_values.device.type, enabled=False),
            sdpa_kernel(SDPBackend.MATH),
        ):
            _, full_reference = forward(full)
            subset_reference = full_reference if subset is full else forward(subset)[1]
        full_error = (full_values.detach().float() - full_reference).abs().max().item()
        subset_error = (
            (subset_values.detach().float() - subset_reference).abs().max().item()
        )
    except Exception as error:
        # The reference is diagnostic. The BF16 parity assertions still decide the gate.
        print(
            f"{label} critic float32 reference unavailable: {type(error).__name__}: {error}",
            flush=True,
        )
        return
    finally:
        torch.set_float32_matmul_precision(matmul_precision)
    print(
        f"{label} critic vs float32: {comparison[0]}={full_error:.8g} "
        f"{comparison[1]}={subset_error:.8g}",
        flush=True,
    )


@torch.no_grad()
def _assert_compiled_board(
    inference: SceneInference,
    obs: PreparedScene[torch.Tensor],
    *,
    label: str,
    atol: float,
    precision: Precision,
) -> None:
    """Change only the board scorer, feeding the very same cache and graph tensors."""
    model = inference.policy
    programs = model.encode_programs(obs.programs, inference, obs.program_spans)
    max_nodes = max(obs.graph.node_lengths)
    eager_logits, eager_values = model._score_board(obs.graph, programs, max_nodes)
    compiled_logits, compiled_values = inference.score_board(
        obs.graph, programs, max_nodes
    )

    def legal_logs(logits: torch.Tensor) -> torch.Tensor:
        dense = (
            logits.float()
            .new_zeros(obs.legal.numel())
            .index_copy(0, obs.offer_slots, logits.float())
        )
        return policy_logs(dense.view_as(obs.legal), obs.legal, check_numerics=True)[
            obs.legal
        ]

    eager_logs, compiled_logs = map(legal_logs, (eager_logits, compiled_logits))
    print(
        f"{label} same-input rows={len(obs.legal)} "
        f"log-prob error={(eager_logs - compiled_logs).abs().max().item():.8g} "
        f"value error={(eager_values - compiled_values).abs().max().item():.8g}",
        flush=True,
    )
    if precision == "bf16":
        # Re-encode in float32 without the BF16 printing cache. Both BF16
        # scorers used the exact same graph and programs above.
        report_critic_roundoff(
            model.forward_distribution,
            obs,
            obs,
            eager_values[:, None],
            compiled_values[:, None],
            label=label,
            comparison=("eager", "compiled"),
        )
    torch.testing.assert_close(compiled_logs, eager_logs, atol=atol, rtol=0)
    torch.testing.assert_close(
        compiled_values,
        eager_values,
        atol=BF16_KERNEL_VALUE_ATOL if precision == "bf16" else atol,
        rtol=0,
    )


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
        compiled = False
        if regrouped is not None:
            with session.scope(model) as collection:
                collected["cold"] = collection.sample(rows, Profiler())
                inference = collection.inference
                assert isinstance(inference, SceneInference)
                compiled = inference._compiled_board is not None
                if compiled:
                    with learner.forward_precision():
                        # Reuse the prepared collection route, not learner-only
                        # card program schedules or tensors with attached gradients.
                        for subset, grouping in (
                            (rows, "cold"),
                            (rows.select(np.asarray(regroup)), "regrouped"),
                        ):
                            prepared = collection._prepare(subset)
                            assert isinstance(prepared, PreparedScene)
                            _assert_compiled_board(
                                inference,
                                prepared,
                                label=f"{shape} Adam={step} {grouping}",
                                atol=atol,
                                precision=precision,
                            )
        with (
            session.scope(model) as collection,
            patch.object(
                model, "encode_printings", wraps=model.encode_printings
            ) as encode,
        ):
            collection.sample(warm, Profiler())
            assert len(encode.call_args_list) == 1
            (warm_printing,) = encode.call_args_list[0].args[0]
            encode.reset_mock()
            sampled = collection.sample(rows, Profiler())
            collected["partial"] = sampled
            assert len(encode.call_args_list) == 1
            missing = encode.call_args_list[0].args[0]
            assert missing and warm_printing not in missing
            encode.reset_mock()
            collected["warm"] = collection.sample(rows, Profiler())
            encode.assert_not_called()
            inference = collection.inference
            assert isinstance(inference, SceneInference)
            compiled = inference._compiled_board is not None
            if compiled:
                with learner.forward_precision():
                    prepared = collection._prepare(rows)
                    assert isinstance(prepared, PreparedScene)
                    _assert_compiled_board(
                        inference,
                        prepared,
                        label=f"{shape} Adam={step} warm",
                        atol=atol,
                        precision=precision,
                    )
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
        label = (
            f"{shape} {encoder} card_frames={card_frames} {device} {precision} "
            f"fused Adam steps={step}"
        )
        for cache, response in collected.items():
            assert_grouping_parity(
                response,
                logs,
                values,
                admitted.legal,
                label=f"{label} cache={cache} full",
                atol=atol,
                precision=precision,
                cache_split=cache != "cold",
                different_kernel=compiled,
            )
        if regrouped is not None:
            with learner.forward_precision():
                regrouped_logits, regrouped_values = model.forward_distribution(
                    regrouped
                )
            regrouped_logs = policy_logs(
                regrouped_logits.float(), regrouped.legal, check_numerics=True
            )
            if precision == "bf16":
                report_critic_roundoff(
                    model.forward_distribution,
                    admitted,
                    regrouped,
                    values,
                    regrouped_values,
                    label=label,
                )
            for cache, response in collected.items():
                assert_grouping_parity(
                    response,
                    regrouped_logs,
                    regrouped_values,
                    regrouped.legal,
                    label=f"{label} cache={cache} regrouped",
                    atol=atol,
                    precision=precision,
                    regroup=regroup,
                )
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
