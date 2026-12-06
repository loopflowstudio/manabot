"""Supply a single Doppler credential to the launcher process over SSH stdin."""

import os
import shlex
import subprocess
import sys

from etude.cli import main
from etude.deadline import remaining
from etude.launch import server


def ssh_with_runpod(address, argv, **options):
    if address != "mini-heart.local" or list(argv) != ["--server-request"]:
        return original_ssh(address, argv, **options)
    key = os.environ["RUNPOD_API_KEY"].encode()
    if not key or b"\n" in key or b"\r" in key:
        raise ValueError("invalid RunPod credential framing")
    root = '"${ETUDE_HOME:-$HOME/.etude}/programs/' + server._program()[0] + '"'
    remote = (
        f"test -f {root}/ready || exit 97; "
        "IFS= read -r RUNPOD_API_KEY || exit 2; export RUNPOD_API_KEY; "
        f"ETUDE_SERVER_LOCAL=1 exec {root}/.venv/bin/python -m etude {shlex.join(argv)}"
    )
    options["input"] = key + b"\n" + options.pop("input", b"")
    options["timeout"] = remaining(options.get("timeout"))
    return subprocess.run(server.ssh_command(address, server.login_shell(remote)), **options)


def freeze_grouped_source(run):
    if run.job.repo is None or run.job.revision is None or run.source is not None:
        return original_freeze(run)
    key = (run.job.repo, run.job.revision)
    if key not in positions:
        prepared = original_freeze(run)
        positions[key] = prepared.source
        return prepared
    return original_freeze(run.model_copy(update={"source": positions[key]}))


positions = {}
original_freeze = server.freeze
server.freeze = freeze_grouped_source
original_ssh = server._ssh
server._ssh = ssh_with_runpod
if sys.argv[1:2] == ["wait-u800"]:
    from etude.launch import client

    for status in client.wait(*sys.argv[2:], timeout=40):
        print(status.run, status.phase)
else:
    sys.exit(main())
