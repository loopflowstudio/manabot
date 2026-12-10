"""Run `experiments/gpu_packing_bench.py` across Modal GPUs in parallel.

Builds one cached Debian + Rust 1.98.1 + `uv sync --locked` image from this
checkout and the digest-verified TLA trophy corpus, then fans out packing or
single-run scaling suites across L4, L40S, A100-40GB, and A100-80GB containers.

Usage:
    # Multi-slot packing sweep across all 4 GPU tiers:
    uv run --no-project --with modal modal run scripts/modal_gpu_bench.py --mode pack

    # Single-run batch/stream scaling sweep (streams=256/512, mb=256/512):
    uv run --no-project --with modal modal run scripts/modal_gpu_bench.py --mode scale

    # Subset of targets into a custom directory:
    uv run --no-project --with modal modal run scripts/modal_gpu_bench.py \
        --mode pack --only l4_c4,l40s_c8 --out-dir /tmp/modal-bench
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import modal

REPO_DIR = Path(__file__).resolve().parents[1]
CORPUS_REL = "experiments/data/mtg409/pools-v2/corpus.json"
RUST_TOOLCHAIN = "1.98.1"


def _resolve_corpus_path() -> Path:
    """Locate the digest-verified TLA trophy corpus locally or in Etude's cache."""
    if override := os.environ.get("MANABOT_TLA_CORPUS"):
        path = Path(override).expanduser()
        if path.is_file():
            return path
        raise FileNotFoundError(f"MANABOT_TLA_CORPUS not found: {path}")
    local = REPO_DIR / CORPUS_REL
    if local.is_file():
        return local
    manifest_path = REPO_DIR / "experiments/data.manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        entry = manifest.get("files", {}).get(CORPUS_REL)
        if entry:
            cached = (
                Path.home() / ".etude" / "cache" / f"{entry['sha256']}-{entry['bytes']}"
            )
            if cached.is_file():
                return cached
    raise FileNotFoundError(
        f"TLA trophy corpus not found at {local} or ~/.etude/cache; "
        "set MANABOT_TLA_CORPUS to its local path."
    )


def _build_image() -> modal.Image:
    base = (
        modal.Image.debian_slim(python_version="3.13")
        .apt_install(
            "curl",
            "ca-certificates",
            "git",
            "build-essential",
            "pkg-config",
            "libssl-dev",
        )
        .pip_install("uv")
        .run_commands(
            f"curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | "
            f"sh -s -- -y --profile minimal --default-toolchain {RUST_TOOLCHAIN}",
            f'export PATH="$HOME/.cargo/bin:$PATH" && '
            f"rustup toolchain install {RUST_TOOLCHAIN} --profile minimal",
        )
        .add_local_dir(
            str(REPO_DIR),
            remote_path="/app",
            copy=True,
            ignore=[
                ".git",
                ".venv",
                ".lf",
                "**/target",
                "**/__pycache__",
                "academy",
                "website",
                "paper",
                "experiments/reports",
                "experiments/protocols",
                "experiments/data",
                "*.pyc",
                "*.so",
            ],
        )
    )
    if modal.is_local():
        corpus = _resolve_corpus_path()
        base = base.add_local_file(
            str(corpus),
            remote_path=f"/app/{CORPUS_REL}",
            copy=True,
        )
    return base.run_commands(
        'cd /app && export PATH="$HOME/.cargo/bin:$PATH" '
        f"RUSTUP_TOOLCHAIN={RUST_TOOLCHAIN} && "
        "uv sync --locked --python 3.13"
    )


image = _build_image()
app = modal.App("manabot-gpu-packing-bench")


def _run_suite_in_container(
    suite: str, label: str, gpu_spec: str, cpu_cores: float, memory_mib: int
) -> dict:
    out_file = Path(f"/tmp/{label}.json")
    cmd = [
        "/app/.venv/bin/python",
        "-m",
        "experiments.gpu_packing_bench",
        "--suite",
        suite,
        "--provider",
        "modal",
        "--label",
        label,
        "--device",
        "cuda",
        "--out",
        str(out_file),
    ]
    proc = subprocess.run(cmd, cwd="/app", check=False)
    data = (
        json.loads(out_file.read_text())
        if out_file.exists()
        else {"status": "failed", "returncode": proc.returncode, "arms": []}
    )
    data["modal_spec"] = {
        "gpu": gpu_spec,
        "cpu_cores": cpu_cores,
        "memory_mib": memory_mib,
        "returncode": proc.returncode,
    }
    return data


# -- Multi-slot packing containers --------------------------------------------


@app.function(image=image, gpu="L4", cpu=4.0, memory=32768, timeout=3600)
def pack_l4_c4() -> dict:
    return _run_suite_in_container("l4", "modal-l4-c4", "L4", 4.0, 32768)


@app.function(image=image, gpu="L4", cpu=8.0, memory=49152, timeout=3600)
def pack_l4_c8() -> dict:
    return _run_suite_in_container("l4_highcpu", "modal-l4-c8", "L4", 8.0, 49152)


@app.function(image=image, gpu="L40S", cpu=8.0, memory=65536, timeout=3600)
def pack_l40s_c8() -> dict:
    return _run_suite_in_container("l40s", "modal-l40s-c8", "L40S", 8.0, 65536)


@app.function(image=image, gpu="L40S", cpu=16.0, memory=98304, timeout=3600)
def pack_l40s_c16() -> dict:
    return _run_suite_in_container(
        "l40s_highcpu", "modal-l40s-c16", "L40S", 16.0, 98304
    )


@app.function(image=image, gpu="A100-40GB", cpu=16.0, memory=98304, timeout=3600)
def pack_a100_40() -> dict:
    return _run_suite_in_container(
        "a100", "modal-a100-40gb-c16", "A100-40GB", 16.0, 98304
    )


@app.function(image=image, gpu="A100-80GB", cpu=16.0, memory=98304, timeout=3600)
def pack_a100_80() -> dict:
    return _run_suite_in_container(
        "a100", "modal-a100-80gb-c16", "A100-80GB", 16.0, 98304
    )


@app.function(image=image, gpu="RTX-PRO-6000", cpu=16.0, memory=131072, timeout=3600)
def pack_pro6000() -> dict:
    return _run_suite_in_container(
        "pro6000", "modal-pro6000-c16", "RTX-PRO-6000", 16.0, 131072
    )


# -- Single-run scaling containers --------------------------------------------


@app.function(image=image, gpu="L4", cpu=4.0, memory=32768, timeout=1800)
def scale_l4() -> dict:
    return _run_suite_in_container("scale_l4", "modal-scale-l4", "L4", 4.0, 32768)


@app.function(image=image, gpu="L40S", cpu=8.0, memory=49152, timeout=1800)
def scale_l40s() -> dict:
    return _run_suite_in_container("scale", "modal-scale-l40s", "L40S", 8.0, 49152)


@app.function(image=image, gpu="A100-40GB", cpu=8.0, memory=49152, timeout=1800)
def scale_a100_40() -> dict:
    return _run_suite_in_container(
        "scale", "modal-scale-a100-40gb", "A100-40GB", 8.0, 49152
    )


@app.function(image=image, gpu="A100-80GB", cpu=8.0, memory=49152, timeout=1800)
def scale_a100_80() -> dict:
    return _run_suite_in_container(
        "scale", "modal-scale-a100-80gb", "A100-80GB", 8.0, 49152
    )


MODES = {
    "pack": {
        "l4_c4": pack_l4_c4,
        "l4_c8": pack_l4_c8,
        "l40s_c8": pack_l40s_c8,
        "l40s_c16": pack_l40s_c16,
        "a100_40": pack_a100_40,
        "a100_80": pack_a100_80,
        "pro6000": pack_pro6000,
    },
    "scale": {
        "l4": scale_l4,
        "l40s": scale_l40s,
        "a100_40": scale_a100_40,
        "a100_80": scale_a100_80,
    },
}


@app.local_entrypoint()
def main(
    mode: str = "pack", only: str = "", out_dir: str = "out/modal_gpu_bench"
) -> None:
    if mode not in MODES:
        raise ValueError(f"unknown --mode {mode!r}; choose from {sorted(MODES)}")
    targets = MODES[mode]
    selected = (
        [k.strip() for k in only.split(",") if k.strip()] if only else list(targets)
    )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    handles = {name: targets[name].spawn() for name in selected}
    print(
        f"[modal] spawned {len(handles)} ({mode}) containers: {', '.join(handles)}",
        flush=True,
    )
    pending = dict(handles)
    while pending:
        finished = []
        for name, call in pending.items():
            try:
                res = call.get(timeout=15)
            except TimeoutError:
                continue
            except Exception as exc:
                res = {"status": "exception", "error": f"{type(exc).__name__}: {exc}"}
            dest = out / f"{mode}_{name}.json"
            dest.write_text(json.dumps(res, indent=2))
            print(f"[modal] saved {dest}", flush=True)
            finished.append(name)
        for name in finished:
            del pending[name]
    print("[modal] done.", flush=True)
