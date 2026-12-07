"""Unit tests for scripts/etude_runpod.py SSH credential forwarding."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import types

import pytest

from scripts import etude_runpod

DUMMY_ENV = {
    "RUNPOD_API_KEY": "rp_test_key",
    "R2_ACCOUNT_ID": "acct_123",
    "R2_ACCESS_KEY_ID": "ak_456",
    "R2_SECRET_ACCESS_KEY": "sk_789",
    "UNRELATED_SECRET": "must_not_forward",
}


@pytest.mark.parametrize(
    "host",
    ("mini-heart", "mini-heart.local", "jack@mini-heart.local"),
)
def test_wrap_controller_command_executes_remote_payload(host: str) -> None:
    remote_cmd = shlex.join(
        [
            sys.executable,
            "-c",
            (
                "import json, os, sys; "
                "print(json.dumps({"
                "'env': {k: os.environ.get(k) for k in sys.argv[1:]}, "
                "'stdin': sys.stdin.read()}))"
            ),
            *etude_runpod.CREDENTIAL_KEYS,
            "UNRELATED_SECRET",
        ]
    )
    ssh_cmd = ["ssh", "-T", host, f"{remote_cmd} # --server-request"]
    assert etude_runpod.is_controller_ssh_request(ssh_cmd, b'{"op":"quote"}\n')

    wrapped_cmd, wrapped_input = etude_runpod.wrap_controller_command(
        ssh_cmd, b'{"op":"quote"}\n', DUMMY_ENV
    )
    assert wrapped_cmd[:-1] == ["ssh", "-T", host]
    assert "rp_test_key" not in wrapped_cmd[-1]

    remote_argv = shlex.split(wrapped_cmd[-1])
    assert remote_argv[0] == "python3"
    result = subprocess.run(
        [sys.executable, *remote_argv[1:]],
        input=wrapped_input,
        capture_output=True,
        check=True,
        env={"PATH": os.environ.get("PATH", "")},
    )
    decoded = json.loads(result.stdout.decode("utf-8"))
    assert decoded["stdin"] == '{"op":"quote"}\n'
    assert decoded["env"] == {
        "RUNPOD_API_KEY": "rp_test_key",
        "R2_ACCOUNT_ID": "acct_123",
        "R2_ACCESS_KEY_ID": "ak_456",
        "R2_SECRET_ACCESS_KEY": "sk_789",
        "UNRELATED_SECRET": None,
    }


def test_wrap_controller_command_supports_str_input() -> None:
    ssh_cmd = ["ssh", "mini-heart", "etude --server-request"]
    _, wrapped_input = etude_runpod.wrap_controller_command(
        ssh_cmd, "payload", DUMMY_ENV
    )
    assert isinstance(wrapped_input, str)
    header, body = wrapped_input.split("\n", 1)
    assert json.loads(header) == {
        key: DUMMY_ENV[key] for key in etude_runpod.CREDENTIAL_KEYS
    }
    assert body == "payload"


@pytest.mark.parametrize(
    ("command", "input_data"),
    [
        (["git", "status"], b"x"),
        (["ssh", "other-host", "etude --server-request"], b"x"),
        (["ssh", "mini-heart", "ls -la"], b"x"),
        (["ssh", "mini-heart", "etude --server-request"], None),
        ("ssh mini-heart etude --server-request", b"x"),
    ],
)
def test_non_controller_commands_pass_through(
    command: object, input_data: object
) -> None:
    seen: list[tuple[object, object]] = []

    def fake_run(cmd, *args, **kwargs):
        seen.append((cmd, kwargs.get("input")))
        return "ok"

    wrapped = etude_runpod.make_run_wrapper(fake_run, environ=DUMMY_ENV)
    assert wrapped(command, input=input_data) == "ok"
    assert seen == [(command, input_data)]


def test_missing_credentials_raise_without_calling_ssh() -> None:
    ssh_cmd = ["ssh", "mini-heart", "etude --server-request"]
    with pytest.raises(RuntimeError, match="RUNPOD_API_KEY"):
        etude_runpod.wrap_controller_command(ssh_cmd, b"{}", {"R2_ACCOUNT_ID": "a"})


def test_main_reexecs_under_nested_doppler_when_credentials_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in (*etude_runpod.CREDENTIAL_KEYS, etude_runpod._DOPPLER_GUARD):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(etude_runpod.shutil, "which", lambda name: "/usr/bin/doppler")

    recorded: list[tuple[str, list[str], str | None]] = []

    def fake_execvp(file: str, argv: list[str]) -> None:
        recorded.append((file, argv, os.environ.get(etude_runpod._DOPPLER_GUARD)))
        raise RuntimeError("execvp-called")

    monkeypatch.setattr(etude_runpod.os, "execvp", fake_execvp)

    with pytest.raises(RuntimeError, match="execvp-called"):
        etude_runpod.main(["launch", "experiments/foo.py", "--quote"])

    assert len(recorded) == 1
    file, argv, guard = recorded[0]
    assert file == "doppler"
    assert guard == "1"
    assert argv[:14] == [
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
    ]
    assert argv[-3:] == ["launch", "experiments/foo.py", "--quote"]


def test_main_stops_if_credentials_still_missing_after_doppler_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in etude_runpod.CREDENTIAL_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(etude_runpod._DOPPLER_GUARD, "1")
    with pytest.raises(SystemExit, match="RUNPOD_API_KEY"):
        etude_runpod.main(["launch"])


def test_main_unsets_server_urls_and_restores_subprocess_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key, value in DUMMY_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("ETUDE_SERVER_URL", "https://example.invalid")
    monkeypatch.setenv("ETUDE_SERVER_KEY", "secret")

    original_run = subprocess.run
    observed: dict[str, object] = {}

    fake_etude = types.ModuleType("etude")
    fake_cli = types.ModuleType("etude.cli")

    def fake_etude_main(argv: list[str]) -> int:
        observed["argv"] = list(argv)
        observed["server_url"] = os.environ.get("ETUDE_SERVER_URL")
        observed["server_key"] = os.environ.get("ETUDE_SERVER_KEY")
        observed["patched"] = subprocess.run is not original_run
        observed["repo_on_path"] = str(etude_runpod.REPO_ROOT) in sys.path
        return 0

    fake_cli.main = fake_etude_main
    fake_etude.cli = fake_cli
    monkeypatch.setitem(sys.modules, "etude", fake_etude)
    monkeypatch.setitem(sys.modules, "etude.cli", fake_cli)

    assert etude_runpod.main(["runs", "--experiment", "demo"]) == 0
    assert subprocess.run is original_run
    assert observed == {
        "argv": ["runs", "--experiment", "demo"],
        "server_url": None,
        "server_key": None,
        "patched": True,
        "repo_on_path": True,
    }
