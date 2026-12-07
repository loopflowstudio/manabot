"""Evaluation workers own verified checkpoints and synchronous policy logits."""

from pathlib import Path

from etude.checkpoints import CheckpointRef
from etude.records import ArtifactRef
import numpy as np
import pytest
import torch

from manabot.backends import inference
from manabot.backends.torch.checkpoint import save_checkpoint
from manabot.backends.torch.policy import ActorCritic
from manabot.env.env import Env
from manabot.env.match import Match, Reward
from manabot.env.observation import ObservationSpace, encode_policy_batch
from manabot.eval import agent_loader
from manabot.eval.agent_loader import EvalTarget, load_with_precision, select_device
from manabot.infra.config import ModelConfig, ObservationConfig, RewardConfig
from manabot.infra.identity import file_sha256
from manabot.policy.batching import concatenate
from manabot.policy.decision_memory import MemoryFold
from manabot.policy.inference import InferenceLayout
from manabot.policy.prepare import Prepared, V11Prepared
from manabot.sim.registration import (
    ETUDE_COMPUTE_CLASS,
    EvalPrecision,
    etude_compute_class,
)
import managym


def test_loader_batches_prepared_rows_without_sampling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(71)
    space = ObservationSpace()
    model = ActorCritic(space, ModelConfig(hidden_dim=8, num_attention_heads=2))
    match = Match()
    monkeypatch.setattr(
        "manabot.policy.checkpoint.checkpoint_source",
        lambda: {"commit": "a" * 40},
    )
    path = tmp_path / "policy.safetensors"
    save_checkpoint(model, space, path, player_configs=match.to_rust())
    ref = CheckpointRef(
        address="fixture/policy",
        artifact=ArtifactRef(
            uri=path.as_uri(), sha256=file_sha256(path), size_bytes=path.stat().st_size
        ),
    )
    forward = load_with_precision(ref, "float32")
    env = Env(match, space, Reward(RewardConfig()), seed=71)
    try:
        obs, _ = env.reset()
        row = forward.prepare(encode_policy_batch(space, [obs]))
        single = forward(row)
        assert single.shape == row.legal.shape and single.dtype == np.float32
        assert np.isneginf(single[~row.legal]).all()
        batched = forward.prepare(encode_policy_batch(space, [obs, obs]))
        combined = forward(batched)
        assert combined.shape == batched.legal.shape and combined.dtype == np.float32
        for index in range(2):
            np.testing.assert_allclose(
                combined[index : index + 1], single, atol=1e-6, rtol=1e-5
            )
    finally:
        env.close()


@pytest.mark.parametrize(
    ("device", "rows", "expected"),
    (
        ("cuda", 1, InferenceLayout(True, "live_tokens", "padded")),
        ("cuda", 256, InferenceLayout(True, "live_tokens", "padded")),
        ("cpu", 1, InferenceLayout(False, "used_columns", "used_columns")),
        ("cpu", 256, InferenceLayout(True, "used_columns", "padded")),
        ("mlx", 1, InferenceLayout(False, "used_columns", "used_columns")),
        ("mlx", 256, InferenceLayout(True, "used_columns", "padded")),
        ("mps", 1, InferenceLayout(False, "bucketed_columns", "bucketed_live_rows")),
        ("mps", 256, InferenceLayout(True, "bucketed_columns", "bucketed_live_rows")),
    ),
)
def test_layout_table(device: EvalTarget, rows: int, expected: InferenceLayout) -> None:
    assert InferenceLayout.fastest(device, attention_on=True, rows=rows) == expected


def test_evaluator_projects_layout_and_clips_signed_critic(
    tmp_path: Path,
) -> None:
    space = ObservationSpace()
    match = Match()
    model = ActorCritic(space, ModelConfig(hidden_dim=8, num_attention_heads=2))
    model.value_semantic = "signed_outcome"
    with torch.no_grad():
        model.value_head[-1].weight.zero_()
        model.value_head[-1].bias.fill_(2.0)

    checkpoint = tmp_path / "policy.safetensors"
    save_checkpoint(
        model,
        space,
        checkpoint,
        player_configs=match.to_rust(),
        extra={"value_semantic": "signed_outcome"},
    )
    fast = inference.load_evaluator(checkpoint, "float32", device="cpu")
    reference = inference.load_evaluator(
        checkpoint, "float32", device="cpu", layout=InferenceLayout.PADDED
    )
    # Torch can exercise CUDA's host layout and jagged dispatch on CPU.
    compact = inference.load_evaluator(
        checkpoint,
        "float32",
        device="cpu",
        layout=InferenceLayout.fastest("cuda", attention_on=True, rows=1),
    )
    env = Env(match, space, Reward(RewardConfig()), seed=71)
    try:
        obs, _ = env.reset()
        batch = encode_policy_batch(space, [obs])
        fast_rows = fast.prepare(batch)
        full_rows = reference.prepare(batch)
        compact_rows = compact.prepare(batch)
        assert isinstance(compact_rows, V11Prepared)
        assert (
            compact_rows.live_index is not None
            and compact_rows.bucket_needs is not None
        )
        assert fast.execution.layout == InferenceLayout.fastest(
            "cpu", attention_on=True, rows=1
        )
        assert reference.execution.layout == InferenceLayout.PADDED
        assert isinstance(fast_rows, V11Prepared) and isinstance(full_rows, V11Prepared)
        assert fast_rows.attention_columns is not None
        assert full_rows.attention_columns is None
        logits, values = fast.forward(fast_rows)
        np.testing.assert_allclose(logits, reference(full_rows), atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(compact(compact_rows), logits, atol=1e-6, rtol=1e-5)
        np.testing.assert_array_equal(values, [1.0])
    finally:
        env.close()


def test_loader_keeps_effect_and_program_routes_across_distinct_rows(
    tmp_path: Path,
) -> None:
    import managym
    from tests.fixtures.representation import kellan_upgrade_root, shared_effect_root

    torch.set_num_threads(1)
    torch.manual_seed(72)
    space = ObservationSpace()
    model = ActorCritic(
        space,
        ModelConfig(hidden_dim=8, num_attention_heads=2, world=managym.WORLD_SETUP),
    )
    path = tmp_path / "effects.safetensors"
    save_checkpoint(model, space, path, player_configs=None)
    ref = CheckpointRef(
        address="fixture/effects",
        artifact=ArtifactRef(
            uri=path.as_uri(), sha256=file_sha256(path), size_bytes=path.stat().st_size
        ),
    )
    forward = load_with_precision(ref, "float32", layout=InferenceLayout.PADDED)
    rows = []
    for env in (shared_effect_root(1), kellan_upgrade_root()):
        batch = encode_policy_batch(
            space, [env.observation_for_player(env.current_agent_index())]
        )
        rows.append(forward.prepare(batch))
    expected = [forward(row) for row in rows]
    actual = np.split(forward(concatenate(rows)), len(rows))
    for single, joined in zip(expected, actual, strict=True):
        assert joined.shape == single.shape
        np.testing.assert_allclose(joined, single, atol=1e-6, rtol=1e-5)


def test_select_device_order_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MANABOT_EVAL_DEVICE", raising=False)
    monkeypatch.delenv("ETUDE_EVAL_DEVICE", raising=False)
    monkeypatch.setattr(inference.platform, "system", lambda: "Linux")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(inference, "mlx_available", lambda: True)
    assert select_device() == "cuda"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert select_device() == "mlx"

    monkeypatch.setattr(inference, "mlx_available", lambda: False)
    assert select_device() == "mps"

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert select_device() == "cpu"

    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert select_device() == "cpu"

    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "mlx")
    monkeypatch.setattr(inference, "mlx_available", lambda: True)
    assert select_device() == "mlx"
    monkeypatch.setattr(inference, "mlx_available", lambda: False)
    with pytest.raises(ValueError, match=r"MLX is unavailable.*uv sync --extra mlx"):
        select_device()

    monkeypatch.setattr(inference, "mlx_available", lambda: True)
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "mps")
    assert select_device() == "mps"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(ValueError, match="MPS is unavailable"):
        select_device()

    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA is unavailable"):
        select_device()

    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "tpu")
    assert select_device("cpu") == "cpu"
    with pytest.raises(ValueError, match=r"--device.*CUDA is unavailable"):
        select_device("cuda")
    with pytest.raises(ValueError, match=r"cuda, mlx, mps, cpu"):
        select_device()


def test_apple_mlx_selection_does_not_import_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from builtins import __import__ as real_import

    def import_module(name: str, *args: object, **kwargs: object) -> object:
        assert name != "torch"
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.delenv("MANABOT_EVAL_DEVICE", raising=False)
    monkeypatch.setattr(inference.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(inference, "mlx_available", lambda: True)
    monkeypatch.setenv("ETUDE_EVAL_DEVICE", "metal")
    monkeypatch.setattr("builtins.__import__", import_module)
    assert select_device() == "mlx"


def test_scene_and_v11_select_mlx(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("MANABOT_EVAL_DEVICE", raising=False)
    monkeypatch.delenv("ETUDE_EVAL_DEVICE", raising=False)
    available = {"cpu": True, "mps": True, "mlx": True, "cuda": False}
    monkeypatch.setattr(inference, "device_available", available.__getitem__)
    monkeypatch.setattr(
        inference,
        "read_metadata",
        lambda path: {
            **({"policy_input": "scene"} if path.stem == "scene" else {}),
            "hypers": {"agent_hypers": {}, "observation_hypers": {}},
        },
    )
    checkpoints = (tmp_path / "scene.safetensors", tmp_path / "v11.safetensors")
    assert select_device(checkpoints=checkpoints) == "mlx"
    assert select_device(etude_device="metal", checkpoints=checkpoints) == "mlx"
    assert select_device("mlx", checkpoints=checkpoints) == "mlx"
    assert select_device("cpu", checkpoints=checkpoints) == "cpu"
    available["mlx"] = False
    assert select_device(etude_device="metal", checkpoints=checkpoints) == "mps"
    available["mps"] = False
    assert select_device(checkpoints=checkpoints) == "cpu"
    with pytest.raises(ValueError, match="uv sync --extra mlx"):
        select_device("mlx", checkpoints=checkpoints)


def test_each_model_field_has_an_mlx_support_decision() -> None:
    torch_only_fields: set[str] = set()
    classified = inference.MLX_MODEL_FIELDS | torch_only_fields
    unclassified = ModelConfig.model_fields.keys() - classified
    assert not unclassified, (
        f"Classify {sorted(unclassified)}: add supported fields to MLX_MODEL_FIELDS "
        "(implemented in mlx/policy.py) or list them as Torch-only here."
    )
    assert classified <= ModelConfig.model_fields.keys()
    assert not inference.MLX_MODEL_FIELDS & torch_only_fields


def test_mlx_selects_torch_for_a_nondefault_unsupported_field(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class ExtendedModelConfig(ModelConfig):
        torch_only_feature: bool = False

    path = tmp_path / "policy.safetensors"
    payload: dict[str, bool] = {}
    monkeypatch.setattr(inference, "ModelConfig", ExtendedModelConfig)
    monkeypatch.setattr(
        inference, "read_metadata", lambda _: {"hypers": {"agent_hypers": payload}}
    )
    monkeypatch.delenv("MANABOT_EVAL_DEVICE", raising=False)
    monkeypatch.delenv("ETUDE_EVAL_DEVICE", raising=False)
    available = {"cpu": True, "mps": True, "mlx": True, "cuda": False}
    monkeypatch.setattr(inference, "device_available", available.__getitem__)
    assert select_device(checkpoints=(path,)) == "mlx"
    payload["torch_only_feature"] = False
    assert select_device(checkpoints=(path,)) == "mlx"

    payload["torch_only_feature"] = True
    checkpoints = (path,)
    assert select_device(checkpoints=checkpoints) == "mps"
    assert select_device(etude_device="metal", checkpoints=checkpoints) == "mps"
    with pytest.raises(ValueError, match="torch_only_feature"):
        select_device("mlx", checkpoints=checkpoints)
    with pytest.raises(ValueError, match="torch_only_feature"):
        inference.load_evaluator(path, "float32", device="mlx")


def test_missing_mlx_extra_falls_back_to_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing_extra(name: str) -> None:
        assert name == "mlx"
        raise ImportError("mlx extra is unavailable")

    monkeypatch.delenv("MANABOT_EVAL_DEVICE", raising=False)
    monkeypatch.setattr(inference.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(inference.platform, "machine", lambda: "arm64")
    monkeypatch.setenv("ETUDE_EVAL_DEVICE", "metal")
    monkeypatch.setattr(inference, "resolve", missing_extra)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert select_device() == "mps"


@pytest.mark.parametrize("target", ["cpu", "cuda"])
def test_etude_device_is_overridden_only_by_manabot_or_explicit_device(
    monkeypatch: pytest.MonkeyPatch, target: EvalTarget
) -> None:
    monkeypatch.delenv("MANABOT_EVAL_DEVICE", raising=False)
    monkeypatch.setattr(inference, "device_available", lambda _: True)
    monkeypatch.setenv("ETUDE_EVAL_DEVICE", target)
    assert select_device() == target
    monkeypatch.setenv("ETUDE_EVAL_DEVICE", "tpu")
    with pytest.raises(ValueError, match="unknown ETUDE_EVAL_DEVICE"):
        select_device()
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "mps")
    assert select_device() == "mps"
    assert select_device("mlx") == "mlx"


@pytest.mark.parametrize(
    ("device", "width", "heads", "attention", "expected"),
    [
        ("cuda", 152, 19, True, "float32"),
        ("cuda", 160, 8, True, "float32"),
        ("cuda", 160, 4, True, "bf16"),
        ("cuda", 288, 8, True, "float32"),
        ("cuda", 384, 8, True, "bf16"),
        ("cuda", 384, 8, False, "float32"),
        ("mlx", 152, 19, True, "float32"),
        ("mlx", 160, 8, True, "bf16"),
        ("mlx", 384, 8, True, "bf16"),
        ("mps", 384, 8, True, "float32"),
        ("cpu", 384, 8, True, "float32"),
    ],
)
def test_recommended_evaluation_precision(
    device: agent_loader.EvalTarget,
    width: int,
    heads: int,
    attention: bool,
    expected: EvalPrecision,
) -> None:
    model = ModelConfig(
        hidden_dim=width, num_attention_heads=heads, attention_on=attention
    )
    assert agent_loader.recommended_eval_precision(device, model) == expected


@pytest.mark.parametrize(
    ("device", "width", "expected"),
    [("mlx", 152, "float32"), ("mlx", 160, "bf16"), ("cuda", 160, "float32")],
)
def test_recommended_scene_precision(
    device: EvalTarget, width: int, expected: EvalPrecision
) -> None:
    from manabot.scene.config import SceneConfig

    assert (
        agent_loader.recommended_eval_precision(
            device, SceneConfig(width, heads=4, depth=1)
        )
        == expected
    )


@pytest.mark.parametrize("device", ["cuda", "mlx"])
def test_auto_evaluation_precision_requires_bf16_support(
    monkeypatch: pytest.MonkeyPatch, device: agent_loader.EvalTarget
) -> None:
    model = ModelConfig(hidden_dim=384, num_attention_heads=8)
    monkeypatch.setattr(inference, "bf16_supported", lambda _: False)
    assert agent_loader.resolve_eval_precision(device, model) == "float32"
    monkeypatch.setattr(inference, "bf16_supported", lambda _: True)
    assert agent_loader.resolve_eval_precision(device, model) == "bf16"


def test_mlx_rejects_unknown_precision_before_loading(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsupported eval precision 'fp16'"):
        inference.load_evaluator(
            tmp_path / "missing.safetensors",
            "fp16",  # type: ignore[arg-type]
            device="mlx",
            layout=InferenceLayout.PADDED,
        )


def test_mps_bf16_checks_availability_before_macos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def check_macos(major: int, minor: int) -> bool:
        assert torch.backends.mps.is_available()
        assert (major, minor) == (14, 0)
        return False

    monkeypatch.setattr(torch.backends.mps, "is_macos_or_newer", check_macos)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(ValueError, match="requires an available MPS device"):
        agent_loader.validate_eval_precision("mps", "bf16")

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    with pytest.raises(ValueError, match="requires macOS 14.0 or newer"):
        agent_loader.validate_eval_precision("mps", "bf16")


def test_declared_precision_compute_classes_and_loader_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert etude_compute_class() == ETUDE_COMPUTE_CLASS == "etude-policy-f32-auto-v1"
    assert etude_compute_class("tf32") == "etude-policy-tf32-auto-v1"
    assert etude_compute_class("bf16") == "etude-policy-bf16-auto-v1"
    with pytest.raises(ValueError, match="unsupported eval precision"):
        etude_compute_class("fp16")  # type: ignore[arg-type]

    space = ObservationSpace()
    model = ActorCritic(space, ModelConfig(hidden_dim=8, num_attention_heads=2))
    match = Match()
    path = tmp_path / "precision.safetensors"
    save_checkpoint(model, space, path, player_configs=match.to_rust())
    ref = CheckpointRef(
        address="fixture/precision",
        artifact=ArtifactRef(
            uri=path.as_uri(), sha256=file_sha256(path), size_bytes=path.stat().st_size
        ),
    )
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cpu")
    with pytest.raises(ValueError, match="precision tf32 requires CUDA"):
        load_with_precision(ref, "tf32")
    with pytest.raises(ValueError, match="precision bf16 requires CUDA, MLX, or MPS"):
        load_with_precision(ref, "bf16")

    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "tpu")
    assert callable(load_with_precision(ref, "float32", device="cpu"))


@pytest.mark.parametrize("encoder", ["gru", "transformer"])
def test_concatenate_joins_decision_memory_rows_and_rejects_folds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    encoder: str,
) -> None:
    from dataclasses import replace

    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cpu")
    torch.set_num_threads(1)
    torch.manual_seed(73)
    space = ObservationSpace(
        ObservationConfig(
            max_decision_records=64,
            max_decision_reference_details=2048,
            max_decision_references=64,
            max_decision_members=512,
        )
    )
    model = ActorCritic(
        space,
        ModelConfig(
            world=managym.WORLD_SETUP,
            hidden_dim=8,
            num_attention_heads=2,
            attention_on=True,
            attention_layers=1,
            policy_film=True,
            value_aggregation="masked_mean",
            decision_memory=encoder,  # type: ignore[arg-type]
            decision_memory_summaries=4,
        ),
    )
    match = Match()
    path = tmp_path / f"memory-{encoder}.safetensors"
    save_checkpoint(model, space, path, player_configs=match.to_rust())
    ref = CheckpointRef(
        address=f"fixture/memory-{encoder}",
        artifact=ArtifactRef(
            uri=path.as_uri(), sha256=file_sha256(path), size_bytes=path.stat().st_size
        ),
    )
    forward = load_with_precision(ref, "float32", layout=InferenceLayout.PADDED)

    # Collect one empty-memory turn-0 row and two distinct nonempty histories.
    rows: list[Prepared[np.ndarray]] = []
    env = Env(match, space, Reward(RewardConfig()), seed=73)
    try:
        obs, _ = env.reset(seed=73)
        raw_obs = [obs]
        for step_idx in range(18):
            obs, _, terminated, truncated, _ = env.step(0)
            if terminated or truncated:
                break
            if step_idx in (6, 14):
                raw_obs.append(obs)
    finally:
        env.close()
    assert len(raw_obs) == 3

    for obs in raw_obs:
        batch = encode_policy_batch(space, [obs])
        rows.append(forward.prepare(batch))
    lengths = [row.memory.lengths[0] for row in rows if row.memory is not None]
    assert lengths[0] == 0 and lengths[1] > 0 and lengths[2] > lengths[1]

    expected = [forward(row) for row in rows]
    two_rows = concatenate(rows[:2])
    assert two_rows.memory is not None
    np.testing.assert_array_equal(
        two_rows.memory.lengths, np.array(lengths[:2], np.int64), strict=True
    )
    joined = forward(concatenate([two_rows, rows[2]]))
    for single, batched in zip(expected, np.split(joined, len(rows)), strict=True):
        assert batched.shape == single.shape and batched.dtype == np.float32
        np.testing.assert_allclose(batched, single, atol=1e-5, rtol=1e-5)

    # Folded decision memory and mixed memory/non-memory layouts are refused.
    assert rows[1].memory is not None
    folded = replace(
        rows[1],
        memory=replace(
            rows[1].memory,
            fold=MemoryFold(levels=(), tails=np.zeros(1, np.int64), node_count=0),
        ),
    )
    with pytest.raises(ValueError, match="folded decision memory"):
        concatenate([rows[0], folded])
    with pytest.raises(ValueError, match="optional layouts differ"):
        concatenate([rows[0], replace(rows[1], memory=None)])


@pytest.mark.parametrize("device", ["mps", "mlx"])
@pytest.mark.parametrize("memory", ["none", "gru"])
def test_loader_apple_gpu_matches_cpu_logits_and_supports_bf16(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    memory: str,
    device: str,
) -> None:
    if device == "mlx" and not agent_loader.mlx_available():
        pytest.skip("requires Apple Silicon and the MLX extra")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("requires Apple MPS")
    torch.set_num_threads(1)
    torch.manual_seed(74)
    space = ObservationSpace(
        ObservationConfig(
            max_decision_records=64,
            max_decision_reference_details=2048,
            max_decision_references=64,
            max_decision_members=512,
        )
        if memory != "none"
        else ObservationConfig()
    )
    model = ActorCritic(
        space,
        ModelConfig(
            world=managym.WORLD_SETUP,
            hidden_dim=16,
            num_attention_heads=2,
            attention_on=True,
            attention_layers=1,
            policy_film=True,
            value_aggregation="masked_mean",
            decision_memory=memory,  # type: ignore[arg-type]
        ),
    )
    match = Match()
    path = tmp_path / f"mps-{memory}.safetensors"
    save_checkpoint(model, space, path, player_configs=match.to_rust())
    ref = CheckpointRef(
        address=f"fixture/mps-{memory}",
        artifact=ArtifactRef(
            uri=path.as_uri(), sha256=file_sha256(path), size_bytes=path.stat().st_size
        ),
    )
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cpu")
    cpu_forward = load_with_precision(
        ref, "float32", device="cpu", layout=InferenceLayout.PADDED
    )

    env = Env(match, space, Reward(RewardConfig()), seed=74)
    rows: list[Prepared[np.ndarray]] = []
    try:
        obs, _ = env.reset(seed=74)
        for step_idx in range(10):
            if step_idx in (0, 8):
                rows.append(cpu_forward.prepare(encode_policy_batch(space, [obs])))
            obs, _, terminated, truncated, _ = env.step(0)
            if terminated or truncated:
                break
    finally:
        env.close()
    assert len(rows) == 2

    combined = concatenate(rows)
    cpu_logits = cpu_forward(combined)

    monkeypatch.setenv("MANABOT_EVAL_DEVICE", device)
    forward = load_with_precision(ref, "float32")
    logits = forward(combined)
    assert logits.shape == combined.legal.shape and logits.dtype == np.float32
    assert np.isneginf(logits[~combined.legal]).all()
    np.testing.assert_allclose(
        logits[combined.legal], cpu_logits[combined.legal], atol=1e-4, rtol=1e-4
    )

    with pytest.raises(ValueError, match="precision tf32 requires CUDA"):
        load_with_precision(ref, "tf32")

    if device == "mlx" or torch.backends.mps.is_macos_or_newer(14, 0):
        bf16_forward = load_with_precision(ref, "bf16")
        bf16_logits = bf16_forward(combined)
        assert (
            bf16_logits.shape == combined.legal.shape
            and bf16_logits.dtype == np.float32
        )
        assert np.isfinite(bf16_logits[combined.legal]).all()
        assert np.isneginf(bf16_logits[~combined.legal]).all()
