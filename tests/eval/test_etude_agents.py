"""Evaluation workers own verified checkpoints and synchronous policy logits."""

from pathlib import Path

from etude.checkpoints import CheckpointRef
from etude.eval.records import Code, Match as EtudeMatch, checkpoint_player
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
from manabot.eval.admission import register_anchor
from manabot.eval.agent_loader import EvalTarget, load_with_precision, select_device
from manabot.eval.agents import (
    PolicyCache,
    Sampler,
    code_seat,
    etude_registration,
    registration,
    scalar_players,
)
import manabot.eval.game as game
from manabot.eval.match import play_cell
from manabot.infra.config import ModelConfig, ObservationConfig, RewardConfig
from manabot.infra.identity import file_sha256
from manabot.policy.batching import concatenate
from manabot.policy.decision_memory import MemoryFold
from manabot.policy.inference import InferenceLayout
from manabot.policy.prepare import Prepared, V11Prepared
from manabot.sim.card_evidence import EvidenceRef
from manabot.sim.heuristic import HEURISTIC_VERSION
from manabot.sim.matchup import DeckMatchup
from manabot.sim.registration import (
    ETUDE_COMPUTE_CLASS,
    EvalPrecision,
    PlayerRegistration,
    etude_compute_class,
)
from manabot.sim.replay import replay_games
import managym
from managym.recording import read_records
from managym.replay import walk
from managym.statistics import Reduction
from tests.eval.arena_fixture import arena_fixture
from tests.fixtures.evaluation_callbacks import PanicException


@pytest.mark.parametrize(
    "error_type",
    [managym.AgentError, PanicException, RuntimeError, ValueError, KeyError],
)
def test_replay_only_retains_native_failures(
    monkeypatch: pytest.MonkeyPatch, error_type: type[BaseException]
) -> None:
    def failed_replay(
        trace: dict[str, object],
        directory: Path | None,
        reduction: Reduction | None = None,
    ) -> tuple[dict[str, object], EvidenceRef | None]:
        raise error_type("controlled replay failure")

    monkeypatch.setattr(game, "verify_game", failed_replay)
    if error_type in (managym.AgentError, PanicException):
        outcome = game.replay_in_process([{}], None)
        assert outcome.error == f"{error_type.__name__}: controlled replay failure"
        assert outcome.receipts is not None
        assert outcome.receipts[0]["passed"] is False
    else:
        with pytest.raises(error_type, match="controlled replay failure"):
            game.replay_in_process([{}], None)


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
    participant = registration(
        checkpoint_player(ref),
        name="test-policy",
        match=match.config,
        content_suite="fixture",
        role="challenger",
    )
    assert participant.writer_revision == "a" * 40
    assert participant.stored_programs == 0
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
        player = checkpoint_player(ref)
        managed_match = EtudeMatch(players=(player, player))
        policies = PolicyCache(lambda ref, precision: forward)
        a, b = scalar_players(managed_match, policies=policies)
        assert isinstance(a, Sampler) and isinstance(b, Sampler)
        assert a.checkpoint_key == ref.key
        assert a.policy is b.policy and policies.loads == 1
        assert a.choose(env, obs, 123) == b.choose(env, obs, 123)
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


@pytest.mark.parametrize("case", ["agent", "panic", "timeout", "commands", "retry"])
def test_native_failures_remain_rows_across_etudes_game_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    from etude.eval.query import statsdb
    from etude.eval.records import Benchmark, Environment, Seating
    from etude.eval.tournament import evaluating

    from manabot.eval.card_evaluation import verification_spec
    from tests.fixtures.evaluation_callbacks import play_native_case

    spec = verification_spec(8)
    tournament = Benchmark(
        name=f"native-{case}-agents-v1",
        environment=Environment(name="native-fixture", files="a" * 64),
        seatings=(
            Seating(
                name="one-group",
                players=tuple(
                    Code(
                        name=p.player_id,
                        config={"registration": p.model_dump(mode="json")},
                    )
                    for p in spec.players
                ),
                config={"case": case},
                games=1,
            ),
        ),
    )
    (tmp_path / "evidence").mkdir()
    monkeypatch.setenv("ETUDE_OUTPUT_DIR", str(tmp_path / "evidence"))
    with evaluating(
        tournament, experiment="native-agents", directory=tmp_path / "track"
    ) as run:
        if case == "retry":
            from etude.errors import RetryRequested

            with pytest.raises(
                RetryRequested, match="controlled agent transport failure"
            ):
                run.play(play_native_case)
            assert list((tmp_path / "evidence").rglob("failures/*.jsonl"))
            return
        result = run.play(play_native_case)
    assert result.played == 1
    with statsdb("native-agents", tmp_path / "track") as db:
        columns = {r[0] for r in db.execute("describe scores").fetchall()}
        # Etude omits a scalar column when every value is null; missing score
        # remains unavailable, never zero credit for an invalid game.
        score = "score" if "score" in columns else "NULL as score"
        rows = db.execute(
            f"select game, {score}, failure, termination from scores order by game"
        ).fetchall()
    assert len(rows) == 8
    if case in {"agent", "panic"}:
        assert rows[0][1] is None
        assert ("AgentError" if case == "agent" else "PanicException") in rows[0][2]
        assert all(row[2] is None for row in rows[1:])
        assert list((tmp_path / "evidence").rglob("failures/*.jsonl"))
    else:
        assert {row[3] for row in rows} == {
            "timeout" if case == "timeout" else "command_cap"
        }
        assert all(row[1] is None for row in rows)


def test_loader_keeps_effect_and_program_routes_across_distinct_rows(
    tmp_path: Path,
) -> None:
    from manabot.verify.representation import kellan_upgrade_root, shared_effect_root
    import managym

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


@pytest.mark.parametrize("mps", [True, False])
def test_scene_selects_a_common_torch_device(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mps: bool
) -> None:
    monkeypatch.delenv("MANABOT_EVAL_DEVICE", raising=False)
    monkeypatch.delenv("ETUDE_EVAL_DEVICE", raising=False)
    available = {"cpu": True, "mps": mps, "mlx": True, "cuda": False}
    monkeypatch.setattr(inference, "device_available", available.__getitem__)
    monkeypatch.setattr(
        inference,
        "read_metadata",
        lambda _: {"policy_input": "scene", "hypers": {"observation_hypers": {}}},
    )
    checkpoints = (tmp_path / "scene.safetensors",)
    assert select_device() == "mlx"
    assert select_device(etude_device="metal") == "mlx"
    assert select_device(checkpoints=checkpoints) == ("mps" if mps else "cpu")
    assert select_device(etude_device="metal", checkpoints=checkpoints) == (
        "mps" if mps else "cpu"
    )
    assert select_device("cpu", checkpoints=checkpoints) == "cpu"
    with pytest.raises(ValueError, match="Scene.*MLX"):
        select_device("mlx", checkpoints=checkpoints)
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "mlx")
    with pytest.raises(ValueError, match="Scene.*MLX"):
        select_device(checkpoints=checkpoints)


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
    for precision in ("float32", "tf32", "bf16"):
        reg = registration(
            checkpoint_player(ref),
            name="cand",
            match=match.config,
            content_suite="fixture",
            role="challenger",
            precision=precision,
        )
        assert reg.compute_class_id == etude_compute_class(precision)
        copied = etude_registration(reg, precision=precision)
        assert copied.compute_class_id == etude_compute_class(precision)
    with pytest.raises(ValueError, match="explicit sampling contract"):
        PlayerRegistration.model_validate(
            {**reg.model_dump(), "compute_class_id": "etude-policy-fp8-auto-v1"}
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


@pytest.mark.parametrize("mode", ["all", "usable"])
def test_checkpoint_priority_taps_follow_seats_through_replay(
    tmp_path: Path, mode: managym.ManaFloats
) -> None:
    torch.manual_seed(385)
    matchup = DeckMatchup(
        population_sha256="a" * 64,
        entries=("forest", "mountain"),
        lists=(managym.Deck({"Forest": 12}), managym.Deck({"Mountain": 12})),
    )
    key = arena_fixture().key.model_copy(
        update={
            "world": "w17",
            "content_suite": matchup.content_suite,
            "viewer_boundary": "acting-viewer",
        }
    )
    registrations = {}
    agents = {}
    for name, taps in (("tap-on", mode), ("tap-off", "off")):
        space = ObservationSpace(
            ObservationConfig(
                mana_floats=taps, mana_payment="auto" if name == "tap-on" else "manual"
            )
        )
        model = ActorCritic(
            space, ModelConfig(world="world", hidden_dim=8, num_attention_heads=2)
        )
        path = tmp_path / f"{name}.safetensors"
        save_checkpoint(model, space, path, player_configs=None)
        ref = CheckpointRef(
            address=f"fixture/{name}",
            artifact=ArtifactRef(
                uri=path.as_uri(),
                sha256=file_sha256(path),
                size_bytes=path.stat().st_size,
            ),
        )
        player = checkpoint_player(ref)
        registrations[name] = registration(
            player,
            name=name,
            match=matchup.match(),
            content_suite=matchup.content_suite,
            role="challenger",
        )
        [agents[name]] = scalar_players(EtudeMatch(players=(player,)))
    registrations["heuristic"] = register_anchor(
        registrations["tap-on"], "heuristic", player_id="heuristic"
    )
    agents["heuristic"] = code_seat(
        Code(name="heuristic", config={"version": HEURISTIC_VERSION})
    )
    for opponent in ("tap-off", "heuristic"):
        rows, trace, receipt = play_cell(
            key=key,
            player_a=registrations["tap-on"],
            player_b=registrations[opponent],
            authored_matchup=matchup,
            deal_seeds=(385,),
            legs=(0, 1),
            agents=agents,
            out_dir=tmp_path / opponent,
            card_evidence_dir=tmp_path / opponent / "cards",
        )
        assert receipt["passed"] and len(rows) == 2
        for record in read_records(Path(trace["path"])):
            metadata = record.context["evaluation"]
            seat = metadata["seat_players"].index("tap-on")
            pair = (mode if seat == 0 else "off", mode if seat == 1 else "off")
            assert tuple(metadata["match_hypers"]["mana_floats"]) == pair
            assert record.games[0].setup().mana_floats == pair
            assert record.games[0].setup().mana_payment[seat] == "auto"
            assert record.games[0].setup().mana_payment[1 - seat] == "manual"
            replay = walk(record)
            offered = {
                choice.observation.agent.player_index
                for choice in replay
                if any(
                    action.action_type == managym.ActionEnum.TAP_FOR_COST
                    for action in choice.observation.action_space.actions
                )
            }
            # Basic-land decks have no payments; every offered tap is at priority.
            assert offered == ({seat} if mode == "all" else set())
            assert replay.stop is not None and replay.stop.status == "complete"

            # The native commitments still replay if only the outer match metadata
            # is changed. Verification must catch the conflicting seat assignment.
            metadata["match_hypers"]["mana_floats"] = list(reversed(pair))
            assert not replay_games(
                [record.model_dump(mode="json", by_alias=True)]
            ).passed
