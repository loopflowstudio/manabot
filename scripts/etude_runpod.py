"""Run Etude CLI commands against mini-heart with RunPod and R2 credentials.

``RUNPOD_API_KEY`` lives in Doppler ``etude/prd`` while ``R2_*`` live in
``manabot/prd``, and Etude's SSH transport to ``mini-heart.local`` strips local
environment variables. This wrapper injects both Doppler configs if needed,
unsets ``ETUDE_SERVER_URL``/``ETUDE_SERVER_KEY`` so ``mini-heart.local`` stays
the controller, and forwards only the allowlisted credentials over stdin to
``mini-heart`` ``--server-request`` SSH calls.

Usage:
    uv run --no-sync --with 'etude-sdk[eval,s3]==0.5.3' \\
        python scripts/etude_runpod.py launch experiments/<file>.py --quote
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
CREDENTIAL_KEYS = (
    "RUNPOD_API_KEY",
    "R2_ACCOUNT_ID",
    "R2_ACCESS_KEY_ID",
    "R2_SECRET_ACCESS_KEY",
)
UNSET_SERVER_KEYS = ("ETUDE_SERVER_URL", "ETUDE_SERVER_KEY")
CONTROLLER_HOSTS = frozenset({"mini-heart", "mini-heart.local"})
_DOPPLER_GUARD = "_MANABOT_ETUDE_RUNPOD_DOPPLER"

REMOTE_EXEC = (
    "import json,os,subprocess,sys; "
    "os.environ.update(json.loads(sys.stdin.buffer.readline())); "
    "rest = sys.stdin.buffer.read(); "
    "sys.exit(subprocess.run(sys.argv[1], shell=True, input=rest).returncode)"
)


def missing_credentials(environ: Mapping[str, str]) -> tuple[str, ...]:
    return tuple(key for key in CREDENTIAL_KEYS if not environ.get(key))


def doppler_argv(executable: str, script_path: str, argv: Sequence[str]) -> list[str]:
    return [
        "doppler",
        "run",
        "-p",
        "manabot",
        "-c",
        "prd",
        "--",
        "doppler",
        "run",
        "-p",
        "etude",
        "-c",
        "prd",
        "--preserve-env=R2_ACCOUNT_ID,R2_ACCESS_KEY_ID,R2_SECRET_ACCESS_KEY",
        "--",
        executable,
        script_path,
        *argv,
    ]


def is_controller_ssh_request(command: object, input_data: object) -> bool:
    if not isinstance(command, (list, tuple)) or len(command) < 3:
        return False
    if Path(str(command[0])).name != "ssh":
        return False
    host = str(command[-2]).rpartition("@")[2]
    if host not in CONTROLLER_HOSTS:
        return False
    if "--server-request" not in str(command[-1]):
        return False
    return isinstance(input_data, (bytes, str))


def wrap_controller_command(
    command: Sequence[object],
    input_data: bytes | str,
    environ: Mapping[str, str],
) -> tuple[list[str], bytes | str]:
    missing = missing_credentials(environ)
    if missing:
        raise RuntimeError(
            "Missing RunPod/R2 credentials for mini-heart SSH request: "
            + ", ".join(missing)
        )
    remote = shlex.join(["python3", "-c", REMOTE_EXEC, str(command[-1])])
    wrapped_command = [*(str(part) for part in command[:-1]), remote]
    header = json.dumps({key: environ[key] for key in CREDENTIAL_KEYS})
    if isinstance(input_data, bytes):
        return wrapped_command, header.encode("utf-8") + b"\n" + input_data
    return wrapped_command, header + "\n" + input_data


def make_run_wrapper(
    original_run: object = subprocess.run,
    environ: Mapping[str, str] | None = None,
):
    def wrapped_run(command, *args, **kwargs):
        input_data = kwargs.get("input")
        if is_controller_ssh_request(command, input_data):
            env = os.environ if environ is None else environ
            command, kwargs["input"] = wrap_controller_command(command, input_data, env)
        return original_run(command, *args, **kwargs)

    return wrapped_run


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    missing = missing_credentials(os.environ)
    if missing:
        if os.environ.get(_DOPPLER_GUARD) != "1" and shutil.which("doppler"):
            os.environ[_DOPPLER_GUARD] = "1"
            os.execvp(
                "doppler",
                doppler_argv(sys.executable, str(Path(__file__).resolve()), args),
            )
        raise SystemExit(
            "Missing RunPod/R2 credentials: "
            + ", ".join(missing)
            + ". Run under nested Doppler (manabot/prd + etude/prd)."
        )

    for key in UNSET_SERVER_KEYS:
        os.environ.pop(key, None)

    repo_root = str(REPO_ROOT)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from etude.cli import main as etude_main

    original_run = subprocess.run
    subprocess.run = make_run_wrapper(original_run)
    try:
        return int(etude_main(args) or 0)
    finally:
        subprocess.run = original_run


if __name__ == "__main__":
    raise SystemExit(main())
