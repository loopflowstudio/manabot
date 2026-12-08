"""Two-tier portable Inductor cache: invalidation contract, local persistence, and R2 sync."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

from etude.checkpoints import CheckpointRef
from etude.records import ArtifactRef
import pytest
import torch

from manabot.backends.inference import load_evaluator
from manabot.backends.torch import compile_cache
from manabot.backends.torch.checkpoint import save_checkpoint
from manabot.backends.torch.policy import ActorCritic
from manabot.env.match import Match
from manabot.env.observation import ObservationSpace
from manabot.eval.agent_loader import load_with_precision
from manabot.infra.identity import file_sha256
from manabot.policy.inference import InferenceLayout, PolicyEvaluator
import managym
from tests.model.policy_fixture import recipe
from tests.model.prepared_routes import device_input


@dataclass
class FakeCacheInfo:
    artifacts: dict[str, list[str]]


class FakeRemoteStorage:
    """In-memory stand-in for R2 `etude.storage.Storage`."""

    def __init__(self, *, fail_get: bool = False, fail_put: bool = False) -> None:
        self.objects: dict[str, bytes] = {}
        self.gets: list[str] = []
        self.puts: list[str] = []
        self.fail_get = fail_get
        self.fail_put = fail_put

    def get(self, key: str) -> bytes:
        self.gets.append(key)
        if self.fail_get:
            raise RuntimeError("simulated remote read failure")
        if key not in self.objects:
            raise FileNotFoundError(key)
        return self.objects[key]

    def put(self, key: str, data: bytes) -> None:
        self.puts.append(key)
        if self.fail_put:
            raise RuntimeError("simulated remote write failure")
        self.objects[key] = data


def _policy(
    *,
    hidden_dim: int = 8,
    seed: int = 1,
) -> tuple[ActorCritic, ObservationSpace, Match]:
    torch.manual_seed(seed)
    cfg = recipe()
    cfg.agent.hidden_dim = hidden_dim
    cfg.agent.value_aggregation = "masked_mean"
    space = ObservationSpace(cfg.observation)
    return ActorCritic(space, cfg.agent), space, Match(cfg.match)


def test_cache_key_stable_across_weights_and_invalidates_on_every_axis(
    tmp_path: Path,
) -> None:
    cpu = torch.device("cpu")
    a1, _, match = _policy(seed=1)
    a2, _, _ = _policy(seed=2)

    # Different checkpoint weights / seeds share one cache key.
    k1 = compile_cache.cache_key(
        a1, cpu, grad_enabled=False, gpu_identity=([8, 9], "NVIDIA L40S")
    )
    k2 = compile_cache.cache_key(
        a2, cpu, grad_enabled=False, gpu_identity=([8, 9], "NVIDIA L40S")
    )
    assert k1.digest == k2.digest

    # Mode (eval vs inference vs train) invalidates.
    k_train = compile_cache.cache_key(
        a1, cpu, grad_enabled=True, gpu_identity=([8, 9], "NVIDIA L40S")
    )
    k_infer = compile_cache.cache_key(
        a1,
        cpu,
        grad_enabled=False,
        inference_mode=True,
        gpu_identity=([8, 9], "NVIDIA L40S"),
    )
    assert len({k1.digest, k_train.digest, k_infer.digest}) == 3

    # GPU SKU / architecture (L4 vs L40S vs Blackwell) invalidates.
    k_l4 = compile_cache.cache_key(
        a1, cpu, grad_enabled=False, gpu_identity=([8, 9], "NVIDIA L4")
    )
    k_blackwell = compile_cache.cache_key(
        a1, cpu, grad_enabled=False, gpu_identity=([12, 0], "NVIDIA RTX PRO 6000")
    )
    assert len({k1.digest, k_l4.digest, k_blackwell.digest}) == 3

    # Model architecture and execution layout invalidate.
    wider, _, _ = _policy(hidden_dim=16)
    assert (
        compile_cache.cache_key(
            wider, cpu, grad_enabled=False, gpu_identity=([8, 9], "NVIDIA L40S")
        ).digest
        != k1.digest
    )
    env = managym.Env(seed=111)
    env.reset(match.to_rust())
    raw = env.observation_for_player(env.current_agent_index())
    layouts = (
        InferenceLayout.PADDED,
        InferenceLayout(True, "padded", "padded"),
        InferenceLayout.fastest("cuda", attention_on=True, rows=1),
    )
    keys = [
        compile_cache.cache_key(
            a1,
            cpu,
            grad_enabled=False,
            obs=device_input(a1, raw, layout),
            gpu_identity=([8, 9], "NVIDIA L40S"),
        )
        for layout in layouts
    ]
    assert keys[0].digest == k1.digest
    assert len({key.digest for key in keys}) == len(layouts)

    # Forward source code edits invalidate automatically.
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    for name in compile_cache.FORWARD_SOURCE_FILES:
        (src_dir / name).write_text(f"# {name}\n")
    d_before = compile_cache.forward_source_sha256(src_dir)
    (src_dir / "policy.py").write_text("# policy.py edited\n")
    d_after = compile_cache.forward_source_sha256(src_dir)
    assert d_before != d_after
    k_src1 = compile_cache.cache_key(
        a1,
        cpu,
        grad_enabled=False,
        source_digest=d_before,
        gpu_identity=([8, 9], "NVIDIA L40S"),
    )
    k_src2 = compile_cache.cache_key(
        a1,
        cpu,
        grad_enabled=False,
        source_digest=d_after,
        gpu_identity=([8, 9], "NVIDIA L40S"),
    )
    assert k_src1.digest != k_src2.digest


def test_envelope_verifies_integrity_and_rejects_corruption() -> None:
    agent, _, _ = _policy()
    key = compile_cache.cache_key(
        agent, torch.device("cpu"), grad_enabled=False, gpu_identity=([8, 9], "L4")
    )
    payload = b"inductor-megacache-payload-bytes"
    packed = compile_cache.pack_envelope(key, payload, artifact_count=3)

    header, got = compile_cache.unpack_envelope(packed, key.digest)
    assert got == payload
    assert header["artifact_count"] == 3

    with pytest.raises(ValueError, match="magic"):
        compile_cache.unpack_envelope(b"BADMAGIC" + packed[8:], key.digest)
    with pytest.raises(ValueError, match="key mismatch"):
        compile_cache.unpack_envelope(packed, "0" * 64)
    corrupted = packed[:-1] + bytes([packed[-1] ^ 0xFF])
    with pytest.raises(ValueError, match="sha256 mismatch"):
        compile_cache.unpack_envelope(corrupted, key.digest)


def test_two_tier_r2_to_local_and_cross_process_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """First machine compiles & uploads to R2; fresh machine pulls from R2 and caches locally;
    subsequent process on that machine hits local disk even with R2 disabled."""
    compile_cache.reset_cache_state()
    remote = FakeRemoteStorage()
    agent, _, _ = _policy()
    key = compile_cache.cache_key(
        agent, torch.device("cpu"), grad_enabled=False, gpu_identity=([8, 9], "L40S")
    )
    machine_a_dir = tmp_path / "machine_a"
    machine_b_dir = tmp_path / "machine_b"

    # Machine A: cold miss -> compile -> persist locally + publish to R2.
    monkeypatch.setenv("MANABOT_COMPILE_CACHE", "1")
    monkeypatch.setenv("MANABOT_COMPILE_CACHE_DIR", str(machine_a_dir))
    monkeypatch.setenv("MANABOT_COMPILE_CACHE_URI", "r2://manabot/cache/torch-compile")
    monkeypatch.setenv("MANABOT_COMPILE_CACHE_REMOTE", "1")

    with (
        patch.object(compile_cache, "_remote_storage", return_value=remote),
        patch.object(
            torch.compiler,
            "save_cache_artifacts",
            return_value=(b"megacache-v1", FakeCacheInfo({"inductor": ["a", "b"]})),
        ),
    ):
        assert compile_cache.load_cache(key) == 0
        assert remote.gets == [key.filename]
        assert compile_cache.persist_cache(key) is True
        assert (machine_a_dir / key.filename).is_file()
        assert remote.puts == [key.filename]

    # Machine B (fresh local dir): pulls from R2, writes locally, hot-loads into Torch.
    compile_cache.reset_cache_state()
    monkeypatch.setenv("MANABOT_COMPILE_CACHE_DIR", str(machine_b_dir))
    loaded_blobs: list[bytes] = []

    def fake_load(blob: bytes) -> FakeCacheInfo:
        loaded_blobs.append(blob)
        return FakeCacheInfo({"inductor": ["a", "b"]})

    with (
        patch.object(compile_cache, "_remote_storage", return_value=remote),
        patch.object(torch.compiler, "load_cache_artifacts", side_effect=fake_load),
    ):
        assert compile_cache.load_cache(key) == 2
        assert loaded_blobs == [b"megacache-v1"]
        assert (machine_b_dir / key.filename).is_file()

    # Machine B, second process (different entry point, R2 offline): instant local hit!
    compile_cache.reset_cache_state()
    loaded_blobs.clear()
    remote_gets_before = len(remote.gets)
    monkeypatch.setenv("MANABOT_COMPILE_CACHE_REMOTE", "0")

    with (
        patch.object(compile_cache, "_remote_storage", return_value=remote),
        patch.object(torch.compiler, "load_cache_artifacts", side_effect=fake_load),
    ):
        assert compile_cache.load_cache(key) == 2
        assert loaded_blobs == [b"megacache-v1"]
        assert len(remote.gets) == remote_gets_before

    # Monotonic guard: a smaller compile (1 artifact) does NOT clobber the 2-artifact file,
    # while a richer compile (4 artifacts) updates local + R2.
    monkeypatch.setenv("MANABOT_COMPILE_CACHE_REMOTE", "1")
    with (
        patch.object(compile_cache, "_remote_storage", return_value=remote),
        patch.object(
            torch.compiler,
            "save_cache_artifacts",
            return_value=(b"smaller", FakeCacheInfo({"inductor": ["a"]})),
        ),
    ):
        assert compile_cache.persist_cache(key) is False

    with (
        patch.object(compile_cache, "_remote_storage", return_value=remote),
        patch.object(
            torch.compiler,
            "save_cache_artifacts",
            return_value=(
                b"richer-v2",
                FakeCacheInfo({"inductor": ["a", "b", "c"], "aot_autograd": ["d"]}),
            ),
        ),
    ):
        assert compile_cache.persist_cache(key) is True
        header, payload = compile_cache.unpack_envelope(
            (machine_b_dir / key.filename).read_bytes(), key.digest
        )
        assert payload == b"richer-v2"
        assert header["artifact_count"] == 4
        assert len(remote.puts) == 2


def test_corrupt_local_file_self_heals_and_remote_errors_are_nonfatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    compile_cache.reset_cache_state()
    agent, _, _ = _policy()
    key = compile_cache.cache_key(
        agent, torch.device("cpu"), grad_enabled=False, gpu_identity=([8, 9], "L4")
    )
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    bad_file = cache_dir / key.filename
    bad_file.write_bytes(b"corrupt-partial-bytes")

    monkeypatch.setenv("MANABOT_COMPILE_CACHE", "1")
    monkeypatch.setenv("MANABOT_COMPILE_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("MANABOT_COMPILE_CACHE_URI", "r2://manabot/cache/torch-compile")
    failing_remote = FakeRemoteStorage(fail_get=True, fail_put=True)

    with (
        patch.object(compile_cache, "_remote_storage", return_value=failing_remote),
        patch.object(
            torch.compiler,
            "save_cache_artifacts",
            return_value=(
                b"fresh-blob",
                FakeCacheInfo(defaultdict(list, inductor=["x"])),
            ),
        ),
    ):
        # Bad local file is evicted; remote read failure degrades cleanly to miss.
        assert compile_cache.load_cache(key) == 0
        assert not bad_file.exists()
        # Local save still succeeds even when remote upload fails.
        assert compile_cache.persist_cache(key) is True
        assert bad_file.is_file()


def test_cache_env_disables_local_and_remote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    compile_cache.reset_cache_state()
    monkeypatch.setenv("MANABOT_COMPILE_CACHE", "0")
    monkeypatch.setenv("MANABOT_COMPILE_CACHE_DIR", str(tmp_path))
    agent, _, _ = _policy()
    key = compile_cache.cache_key(
        agent, torch.device("cpu"), grad_enabled=False, gpu_identity=([8, 9], "L4")
    )
    assert compile_cache.load_cache(key) == 0
    assert compile_cache.persist_cache(key) is False
    assert list(tmp_path.iterdir()) == []


def test_registered_evaluation_enables_compile_only_on_cuda(tmp_path: Path) -> None:
    agent, space, match = _policy()
    ckpt = tmp_path / "eval_policy.safetensors"
    save_checkpoint(agent, space, ckpt, player_configs=match.to_rust())
    ref = CheckpointRef(
        address="fixture/policy",
        artifact=ArtifactRef(
            uri=ckpt.as_uri(), sha256=file_sha256(ckpt), size_bytes=ckpt.stat().st_size
        ),
    )

    cpu = load_with_precision(ref, "float32", device="cpu")
    assert isinstance(cpu, PolicyEvaluator)
    cpu_model = cpu.policy
    assert isinstance(cpu_model, ActorCritic)
    assert cpu_model._compile_forward is False
    assert cpu.execution.compiled is False

    # Simulate CUDA placement without needing a GPU on the test host.
    with (
        patch("manabot.backends.inference.device_available", return_value=True),
        patch.object(ActorCritic, "to", return_value=cpu_model),
        patch("manabot.backends.torch.placement.torch_forward_context"),
        patch.object(ActorCritic, "cache_programs"),
    ):
        eager = load_evaluator(ckpt, "float32", device="cuda", compiled=False)
        assert isinstance(eager.policy, ActorCritic)
        assert eager.policy._compile_forward is False
        assert eager.execution.compiled is False
        cuda = load_with_precision(ref, "float32", device="cuda")
        assert isinstance(cuda, PolicyEvaluator)
        assert isinstance(cuda.policy, ActorCritic)
        assert cuda.policy._compile_forward is True
        assert cuda.execution.compiled is True
        with patch.dict("os.environ", {"MANABOT_TORCH_COMPILE": "0"}):
            off = load_with_precision(ref, "float32", device="cuda")
        assert off.execution.compiled is False


def test_flush_persists_board_and_program_scene_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scene keys carry no `mode`, so one exit flush refreshes board and program caches."""
    from manabot.backends.torch.compile_cache import scene_cache_key
    from manabot.backends.torch.scene_policy import ScenePolicy

    compile_cache.reset_cache_state()
    monkeypatch.setenv("MANABOT_COMPILE_CACHE", "1")
    monkeypatch.setenv("MANABOT_COMPILE_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("MANABOT_COMPILE_CACHE_REMOTE", "0")
    policy = ScenePolicy(16, 2, depth=1)
    device = torch.device("cpu")
    keys = [
        scene_cache_key(policy, device, body=body, grad_enabled=grad)
        for body, grad in (
            ("scene._score_board", False),
            ("scene._encode_jagged_program_tokens", False),
            ("scene._encode_jagged_program_tokens", True),
        )
    ]
    assert len({key.digest for key in keys}) == 3
    persisted: list[str] = []
    with (
        patch.object(compile_cache, "_remote_storage", return_value=None),
        patch.object(compile_cache, "load_cache", return_value=0),
        patch.object(
            compile_cache,
            "persist_cache",
            side_effect=lambda key: persisted.append(key.digest) or True,
        ),
    ):
        for key in keys:
            compile_cache._ACTIVE_KEYS[key.digest] = (key, 0)
        compile_cache.flush_compile_caches()
    assert sorted(persisted) == sorted(key.digest for key in keys)
    compile_cache.reset_cache_state()
