"""Two-tier portable Inductor cache (machine-wide local disk + R2).

Torch's MegaCache (`torch.compiler.save_cache_artifacts` /
`load_cache_artifacts`) serializes compiled Inductor FX graphs, AOTAutograd
graphs, and Triton cubins independently of checkpoint weights or seeds.

Lookup order on a compiled CUDA forward:
  1. Local machine-wide disk cache (`~/.cache/manabot/torch-compile/` by
     default, or `MANABOT_COMPILE_CACHE_DIR`), shared across processes, exits,
     and entry points (training and evaluation).
  2. Remote object store (`r2://manabot/cache/torch-compile` when R2
     credentials are present, or `MANABOT_COMPILE_CACHE_URI`). A remote hit is
     verified and persisted atomically to the local disk cache before loading.
  3. On a miss, Inductor compiles normally and the resulting MegaCache blob is
     written atomically to local disk and best-effort uploaded to R2 (and
     refreshed at process exit if later dynamic branches compiled additional
     artifacts).

Cache invalidation is automatic: every key hashes the schema version, Python /
Torch / CUDA / Triton versions, GPU capability and SKU name, precision and TF32
state, autograd/inference mode, model & observation configs, prepared row and
kernel layouts, catalog/reading dimensions, and the SHA-256
of all Torch forward source files on disk. Any mismatch produces a new key;
corrupt artifacts fail SHA-256 verification and fall back cleanly to fresh
compilation.
"""

from __future__ import annotations

import atexit
from dataclasses import dataclass
from functools import cache
import hashlib
import json
import logging
import os
from pathlib import Path
import struct
import sys
import tempfile
from typing import TYPE_CHECKING, Any

import torch

from manabot.infra.identity import canonical_sha256

if TYPE_CHECKING:
    from manabot.backends.torch.policy import ActorCritic
    from manabot.backends.torch.scene_policy import ScenePolicy
    from manabot.policy.prepare import V11Prepared

logger = logging.getLogger(__name__)

CACHE_SCHEMA = "v1"
ENVELOPE_MAGIC = b"MNBTCC1\n"
_HEADER_LEN = struct.Struct(">I")
DEFAULT_REMOTE_URI = "r2://manabot/cache/torch-compile"
_R2_ENV_VARS = ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")

# Every Torch module that participates in ActorCritic._forward_distribution_body.
# Hashing their source bytes invalidates cached artifacts automatically on any
# forward code edit without manual version bumps.
FORWARD_SOURCE_FILES: tuple[str, ...] = (
    "compile.py",
    "compile_cache.py",
    "continuation.py",
    "decision_memory.py",
    "facts.py",
    "live_tokens.py",
    "name_candidates.py",
    "numerics.py",
    "object_attention.py",
    "packed_gru.py",
    "policy.py",
    "recent_events.py",
    "records.py",
    "semantic_cards.py",
    "shared_effects.py",
)

_LOADED_KEYS: set[str] = set()
_ACTIVE_KEYS: dict[str, tuple[CacheKey, int]] = {}
_ATEXIT_REGISTERED = False


@dataclass(frozen=True)
class CacheKey:
    """Content-addressed cache key plus its human-readable invalidation metadata."""

    digest: str
    meta: dict[str, Any]

    @property
    def filename(self) -> str:
        return f"{CACHE_SCHEMA}-{self.digest}.megacache"


def cache_enabled() -> bool:
    """Whether portable local/remote compile caching is enabled."""
    value = os.environ.get("MANABOT_COMPILE_CACHE", "1").strip().lower()
    return value not in {"0", "false", "no", "off"}


def remote_cache_enabled() -> bool:
    """Whether R2/S3 remote compile cache lookup/upload is enabled."""
    value = os.environ.get("MANABOT_COMPILE_CACHE_REMOTE", "1").strip().lower()
    return cache_enabled() and value not in {"0", "false", "no", "off"}


def local_cache_dir() -> Path:
    """Machine-wide local cache directory shared across processes and entry points."""
    if override := os.environ.get("MANABOT_COMPILE_CACHE_DIR", "").strip():
        return Path(override).expanduser()
    if xdg := os.environ.get("XDG_CACHE_HOME", "").strip():
        return Path(xdg).expanduser() / "manabot" / "torch-compile"
    return Path.home() / ".cache" / "manabot" / "torch-compile"


def remote_cache_uri() -> str | None:
    """Configured remote cache bucket prefix, or None when disabled/unconfigured."""
    if not remote_cache_enabled():
        return None
    if "MANABOT_COMPILE_CACHE_URI" in os.environ:
        value = os.environ["MANABOT_COMPILE_CACHE_URI"].strip()
        return value.rstrip("/") or None
    if all(os.environ.get(name, "").strip() for name in _R2_ENV_VARS):
        return DEFAULT_REMOTE_URI
    return None


def forward_source_sha256(
    directory: Path = Path(__file__).parent,
    files: tuple[str, ...] = FORWARD_SOURCE_FILES,
) -> str:
    """Hash source names and contents so any forward edit invalidates the artifacts."""
    hasher = hashlib.sha256()
    for name in sorted(files):
        path = directory / name
        data = path.read_bytes()
        hasher.update(name.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(str(len(data)).encode("ascii"))
        hasher.update(b"\0")
        hasher.update(data)
    return hasher.hexdigest()


@cache
def _installed_source_sha256(*extra: str) -> str:
    return forward_source_sha256(files=FORWARD_SOURCE_FILES + extra)


def _triton_version() -> str:
    try:
        import triton

        return str(getattr(triton, "__version__", "unknown"))
    except Exception:
        return "none"


def _gpu_identity(device: torch.device) -> tuple[list[int], str]:
    if device.type != "cuda" or not torch.cuda.is_available():
        return [0, 0], device.type
    index = 0 if device.index is None else device.index
    cap = torch.cuda.get_device_capability(index)
    name = " ".join(torch.cuda.get_device_name(index).split())
    return [int(cap[0]), int(cap[1])], name


def _active_precision(device: torch.device) -> dict[str, Any]:
    autocast_enabled = (
        torch.is_autocast_enabled("cuda") if device.type == "cuda" else False
    )
    autocast_dtype = (
        str(torch.get_autocast_dtype("cuda")) if autocast_enabled else "float32"
    )
    return {
        "autocast": autocast_enabled,
        "dtype": autocast_dtype,
        "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
    }


def _catalog_identity(agent: ActorCritic) -> dict[str, Any]:
    if agent.semantic_cards is not None:
        return {
            "kind": "semantic_cards",
            "token_rows": int(agent.semantic_cards.token_embedding.num_embeddings),
            "program_shape": [int(x) for x in agent.semantic_cards.tokens.shape],
            "records": bool(agent.semantic_cards.records),
        }
    if agent.card_definitions is not None:
        return {
            "kind": "card_definitions",
            "rows": int(agent.card_definitions.num_embeddings),
        }
    return {"kind": "none"}


def _runtime_metadata(
    device: torch.device, gpu_identity: tuple[list[int], str] | None = None
) -> dict[str, Any]:
    capability, gpu_name = (
        _gpu_identity(device) if gpu_identity is None else gpu_identity
    )
    return {
        "schema": CACHE_SCHEMA,
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": _triton_version(),
        "gpu_capability": capability,
        "gpu_name": gpu_name,
        "precision": _active_precision(device),
    }


def scene_cache_key(
    policy: ScenePolicy, device: torch.device, *, body: str, grad_enabled: bool
) -> CacheKey:
    """Key one compiled Scene body; no `mode`, so exit flush refreshes every Scene key."""
    from manabot.scene.checkpoint import training_input

    meta = {
        **_runtime_metadata(device),
        "body": body,
        "grad_enabled": grad_enabled,
        "inference_mode": torch.is_inference_mode_enabled(),
        "forward_source_sha256": _installed_source_sha256("scene_policy.py"),
        "training_input": training_input(policy.config, policy.vocabulary),
        "param_dtype": str(policy.words.weight.dtype),
    }
    return CacheKey(canonical_sha256(meta), meta)


def cache_key(
    agent: ActorCritic,
    device: torch.device,
    *,
    grad_enabled: bool,
    obs: V11Prepared[torch.Tensor] | None = None,
    inference_mode: bool | None = None,
    source_digest: str | None = None,
    gpu_identity: tuple[list[int], str] | None = None,
) -> CacheKey:
    """Compute the content-addressed invalidation key for one compiled forward."""
    in_inference = (
        torch.is_inference_mode_enabled() if inference_mode is None else inference_mode
    )
    mode = "train" if grad_enabled else ("inference" if in_inference else "eval")
    first_param = next(agent.parameters(), None)
    meta = {
        **_runtime_metadata(device, gpu_identity),
        "mode": mode,
        "forward_source_sha256": (
            _installed_source_sha256() if source_digest is None else source_digest
        ),
        "model": agent.config.model_dump(mode="json"),
        "observation": agent.observation_space.config.model_dump(mode="json"),
        "bucketed_shapes": obs is not None and obs.bucketed,
        "live_tokens": obs is not None and obs.live_index is not None,
        "attention_columns": obs is not None and obs.attention_columns is not None,
        "compact_facts": obs is not None and obs.facts.compact,
        "object_encoder": bool(agent._object_encoder),
        "belief_binding": (
            None
            if agent.belief_binding is None
            else agent.belief_binding.model_dump(mode="json")
        ),
        "catalog": _catalog_identity(agent),
        "fact_kinds": int(agent.facts.kind.num_embeddings),
        "readings": {
            k: [str(item) for item in v] for k, v in sorted(agent.readings.items())
        },
        "param_dtype": str(first_param.dtype) if first_param is not None else "none",
    }
    return CacheKey(canonical_sha256(meta), meta)


def pack_envelope(key: CacheKey, payload: bytes, *, artifact_count: int) -> bytes:
    """Wrap raw MegaCache bytes in a self-verifying envelope."""
    header = {
        "schema": CACHE_SCHEMA,
        "key": key.digest,
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "payload_bytes": len(payload),
        "artifact_count": int(artifact_count),
        "meta": key.meta,
    }
    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return ENVELOPE_MAGIC + _HEADER_LEN.pack(len(header_bytes)) + header_bytes + payload


def unpack_envelope(data: bytes, expected_key: str) -> tuple[dict[str, Any], bytes]:
    """Verify envelope magic, key match, byte length, and payload SHA-256."""
    prefix = len(ENVELOPE_MAGIC) + _HEADER_LEN.size
    if len(data) < prefix or data[: len(ENVELOPE_MAGIC)] != ENVELOPE_MAGIC:
        raise ValueError("invalid compile cache envelope magic")
    (header_len,) = _HEADER_LEN.unpack(data[len(ENVELOPE_MAGIC) : prefix])
    header_end = prefix + header_len
    if header_end > len(data):
        raise ValueError("truncated compile cache envelope header")
    header = json.loads(data[prefix:header_end].decode("utf-8"))
    if header.get("schema") != CACHE_SCHEMA:
        raise ValueError(f"unsupported compile cache schema: {header.get('schema')!r}")
    if header.get("key") != expected_key:
        raise ValueError("compile cache envelope key mismatch")
    payload = data[header_end:]
    if len(payload) != header.get("payload_bytes"):
        raise ValueError("compile cache payload length mismatch")
    actual_sha = hashlib.sha256(payload).hexdigest()
    if actual_sha != header.get("payload_sha256"):
        raise ValueError("compile cache payload sha256 mismatch")
    return header, payload


def _read_header_artifact_count(path: Path, expected_key: str) -> int:
    """Inspect an existing local cache file's artifact count (0 if unreadable)."""
    try:
        raw = path.read_bytes()
        header, _ = unpack_envelope(raw, expected_key)
        return int(header.get("artifact_count", 0))
    except Exception:
        return 0


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _remote_storage(uri: str) -> Any | None:
    try:
        from etude.storage import storage_from_uri

        return storage_from_uri(uri)
    except Exception as exc:
        logger.debug("compile cache remote storage unavailable (%s): %s", uri, exc)
        return None


def _artifact_count(info: Any) -> int:
    artifacts = getattr(info, "artifacts", None)
    if isinstance(artifacts, dict):
        return sum(len(items) for items in artifacts.values())
    return 0


def _ensure_atexit() -> None:
    global _ATEXIT_REGISTERED
    if not _ATEXIT_REGISTERED:
        atexit.register(flush_compile_caches)
        _ATEXIT_REGISTERED = True


def load_cache(key: CacheKey) -> int:
    """Warm Inductor's cache from local disk, else R2 (caching locally on R2 hit).

    Returns the loaded artifact count (0 on miss or if caching is disabled).
    Never raises on corrupt files or remote storage errors.
    """
    if not cache_enabled():
        return 0
    if key.digest in _LOADED_KEYS:
        _, count = _ACTIVE_KEYS.get(key.digest, (key, 0))
        return count

    local_path = local_cache_dir() / key.filename
    raw: bytes | None = None
    from_remote = False

    if local_path.is_file():
        try:
            raw = local_path.read_bytes()
            header, payload = unpack_envelope(raw, key.digest)
        except Exception as exc:
            logger.warning(
                "discarding invalid local compile cache %s: %s", local_path, exc
            )
            local_path.unlink(missing_ok=True)
            raw = None
        else:
            return _install_payload(key, header, payload, source="local")

    if raw is None and (uri := remote_cache_uri()) is not None:
        storage = _remote_storage(uri)
        if storage is not None:
            try:
                raw = storage.get(key.filename)
                header, payload = unpack_envelope(raw, key.digest)
                from_remote = True
            except Exception as exc:
                logger.debug(
                    "remote compile cache miss for %s/%s: %s", uri, key.filename, exc
                )
                raw = None

    if raw is not None and from_remote:
        try:
            _atomic_write(local_path, raw)
        except OSError as exc:
            logger.warning(
                "failed to persist remote compile cache locally (%s): %s",
                local_path,
                exc,
            )
        return _install_payload(key, header, payload, source="remote")

    _LOADED_KEYS.add(key.digest)
    _ACTIVE_KEYS[key.digest] = (key, 0)
    _ensure_atexit()
    return 0


def _install_payload(
    key: CacheKey, header: dict[str, Any], payload: bytes, *, source: str
) -> int:
    count = int(header.get("artifact_count", 0))
    try:
        info = torch.compiler.load_cache_artifacts(payload)
        loaded_count = _artifact_count(info) if info is not None else count
        effective = max(count, loaded_count)
        _LOADED_KEYS.add(key.digest)
        _ACTIVE_KEYS[key.digest] = (key, effective)
        _ensure_atexit()
        logger.info(
            "loaded %d compile cache artifacts from %s (%s)",
            effective,
            source,
            key.filename,
        )
        return effective
    except Exception as exc:
        logger.warning(
            "failed to load compile cache %s from %s: %s", key.filename, source, exc
        )
        if source == "local":
            (local_cache_dir() / key.filename).unlink(missing_ok=True)
        _LOADED_KEYS.add(key.digest)
        _ACTIVE_KEYS[key.digest] = (key, 0)
        _ensure_atexit()
        return 0


def persist_cache(key: CacheKey) -> bool:
    """Export current MegaCache artifacts to local disk and R2 if strictly richer.

    Returns True when a new local cache file was written. Never raises on I/O
    or remote storage failures.
    """
    if not cache_enabled():
        return False
    try:
        saved = torch.compiler.save_cache_artifacts()
    except Exception as exc:
        logger.debug("save_cache_artifacts unavailable for %s: %s", key.filename, exc)
        return False
    if saved is None:
        return False
    payload, info = saved
    count = _artifact_count(info)
    if not payload or count <= 0:
        return False

    _, prev_count = _ACTIVE_KEYS.get(key.digest, (key, 0))
    local_path = local_cache_dir() / key.filename
    existing_count = max(
        prev_count, _read_header_artifact_count(local_path, key.digest)
    )
    if count <= existing_count:
        _ACTIVE_KEYS[key.digest] = (key, existing_count)
        return False

    envelope = pack_envelope(key, payload, artifact_count=count)
    try:
        _atomic_write(local_path, envelope)
    except OSError as exc:
        logger.warning("failed to write local compile cache %s: %s", local_path, exc)
        return False

    _ACTIVE_KEYS[key.digest] = (key, count)
    logger.info(
        "saved %d compile cache artifacts locally (%s, %.1f MiB)",
        count,
        key.filename,
        len(envelope) / (1 << 20),
    )

    if (uri := remote_cache_uri()) is not None:
        storage = _remote_storage(uri)
        if storage is not None:
            try:
                storage.put(key.filename, envelope)
                logger.info("published compile cache to %s/%s", uri, key.filename)
            except Exception as exc:
                logger.warning(
                    "failed to publish compile cache to %s/%s: %s",
                    uri,
                    key.filename,
                    exc,
                )
    return True


def flush_compile_caches() -> None:
    """Persist any newly compiled artifacts accumulated during the process.

    `save_cache_artifacts()` exports the whole process cache. When a process
    ran both inference and training, skip re-writing inference-only keys at
    exit so standalone evaluation keys stay free of backward-pass artifacts.
    """
    has_train = any(key.meta.get("mode") == "train" for key, _ in _ACTIVE_KEYS.values())
    for key, _ in list(_ACTIVE_KEYS.values()):
        if has_train and key.meta.get("mode") != "train":
            continue
        persist_cache(key)


def reset_cache_state() -> None:
    """Clear in-process cache tracking state (for tests)."""
    _installed_source_sha256.cache_clear()
    _LOADED_KEYS.clear()
    _ACTIVE_KEYS.clear()
