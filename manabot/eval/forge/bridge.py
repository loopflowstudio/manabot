"""Run one persistent, headless Forge referee and route each decision synchronously."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import os
from pathlib import Path
import secrets
import socket
import subprocess
from tempfile import TemporaryDirectory
import time
from typing import BinaryIO

from pydantic import ValidationError

from manabot.eval.forge.protocol import (
    EVENT,
    MAX_LINE,
    Decision,
    GameRequest,
    Hello,
    Reply,
    Result,
    Wire,
)
from manabot.eval.forge.setup import JAR, launch_files

STARTUP_SECONDS = 60
# Forge scores at 120s. A larger transport limit leaves room for the terminal message.
RESULT_SECONDS = 125
DECISION_SECONDS = 30


class BridgeError(RuntimeError):
    """Forge did not complete the expected protocol exchange."""


def _line(reader: BinaryIO) -> bytes:
    line = reader.readline(MAX_LINE + 2)
    if not line:
        raise EOFError("Forge closed its socket")
    if len(line) > MAX_LINE + 1 or not line.endswith(b"\n"):
        raise BridgeError("Oversized or truncated Forge protocol line")
    return line


def _send(conn: socket.socket, message: Wire) -> None:
    line = message.model_dump_json().encode()
    if len(line) > MAX_LINE:
        raise BridgeError("Outgoing Forge protocol line is too large")
    conn.sendall(line + b"\n")


def _accept(listener: socket.socket, process: subprocess.Popen) -> socket.socket:
    deadline = time.monotonic() + STARTUP_SECONDS
    listener.settimeout(0.25)
    while time.monotonic() < deadline:
        try:
            conn, _ = listener.accept()
            return conn
        except TimeoutError:
            if process.poll() is not None:
                raise BridgeError(
                    f"Forge JVM exited during startup ({process.returncode})"
                ) from None
    raise BridgeError("Forge JVM failed to connect within the startup timeout")


@contextmanager
def forge_worker(
    log_path: Path,
) -> Iterator[Callable[[GameRequest, Callable[[Decision], Reply]], Result]]:
    """Own a serial match channel. Leave the worker after a timeout or protocol failure."""
    java, dist, classes = launch_files()
    with (
        TemporaryDirectory(prefix="manabot-forge-") as home,
        log_path.open("wb") as log,
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener,
    ):
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        token = secrets.token_hex(16)
        process = subprocess.Popen(
            [
                java,
                "-Xmx1536m",
                f"-Duser.home={home}",
                "-cp",
                os.pathsep.join(map(str, (classes, dist / JAR))),
                "BridgeRunner",
                str(listener.getsockname()[1]),
            ],
            cwd=dist,
            env={**os.environ, "MANABOT_BRIDGE_TOKEN": token},
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            with _accept(listener, process) as conn, conn.makefile("rb") as reader:
                listener.close()
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                conn.settimeout(DECISION_SECONDS)
                # Do not surface validation errors containing token or board data.
                hello = Hello.model_validate_json(_line(reader))
                if not secrets.compare_digest(hello.token.encode(), token.encode()):
                    raise BridgeError("Forge worker authentication failed")
                usable = True

                def play(
                    request: GameRequest, decide: Callable[[Decision], Reply]
                ) -> Result:
                    nonlocal usable
                    if not usable:
                        raise BridgeError(
                            "Forge worker cannot be reused after a timeout or failed game"
                        )
                    usable = False
                    deadline = time.monotonic() + RESULT_SECONDS
                    conn.settimeout(DECISION_SECONDS)
                    _send(conn, request)
                    while (remaining := deadline - time.monotonic()) > 0:
                        conn.settimeout(remaining)
                        event = EVENT.validate_json(_line(reader))
                        if isinstance(event, Result):
                            usable = event.outcome != "timeout_draw"
                            return event
                        if event.position.viewer != request.seat:
                            raise BridgeError(
                                "Forge sent a decision for the wrong seat"
                            )
                        reply = decide(event)
                        conn.settimeout(DECISION_SECONDS)
                        _send(conn, reply)
                    raise BridgeError(
                        "Forge did not return a result before the transport deadline"
                    )

                yield play
        except (BridgeError, EOFError, OSError, ValidationError) as exc:
            detail = (
                str(exc) if isinstance(exc, BridgeError) else exc.__class__.__name__
            )
            raise BridgeError(f"{detail}. Forge log: {log_path}") from None
        finally:
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
