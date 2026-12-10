"""Controlled parent-side fixtures behind Etude's real game process boundary.

Persistence fixtures keep injected outcomes and counters in their pytest process.
The game process calls this importable bridge rather than importing a closure.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from multiprocessing.connection import Client, Listener
import os
from pathlib import Path
import tempfile
from threading import Thread

from etude.eval.records import Match
from etude.eval.result import EvalResult, Result, Tables
from etude.eval.run import EvalRun
import pytest


def play_callback(match: Match) -> Tables | Result:
    """Run the fixture in its owning process and retain SDK execution in a child."""
    with Client(os.environ["MANABOT_TEST_CALLBACK"], authkey=b"fixture") as connection:
        connection.send(match)
        result, error = connection.recv()
    if error is not None:
        raise error
    return result


@contextmanager
def callback_bridge(
    callback: Callable[[Match], Tables | Result],
) -> Iterator[None]:
    with tempfile.TemporaryDirectory(prefix="eval-fixture-") as folder:
        address = str(Path(folder) / "callback.sock")
        with Listener(address, backlog=128, authkey=b"fixture") as listener:

            def serve() -> None:
                while True:
                    with listener.accept() as connection:
                        try:
                            request = connection.recv()
                        except EOFError:
                            continue
                        if request is None:
                            return
                        try:
                            result = callback(request)
                        except Exception as error:
                            connection.send((None, error))
                        else:
                            connection.send((result, None))

            thread = Thread(target=serve, daemon=True)
            thread.start()
            previous = os.environ.get("MANABOT_TEST_CALLBACK")
            os.environ["MANABOT_TEST_CALLBACK"] = address
            try:
                yield
            finally:
                if previous is None:
                    os.environ.pop("MANABOT_TEST_CALLBACK", None)
                else:
                    os.environ["MANABOT_TEST_CALLBACK"] = previous
                with Client(address, authkey=b"fixture") as connection:
                    connection.send(None)
                thread.join()


def bridge_callbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep a local fixture's injected outcomes while using Etude's real scheduler."""
    original = EvalRun.play

    def play(
        run: EvalRun,
        callback: Callable[[Match], Tables | Result],
        *,
        workers: int | None = None,
    ) -> EvalResult:
        if "<locals>" not in callback.__qualname__:
            return original(run, callback, workers=workers)
        with callback_bridge(callback):
            return original(run, play_callback, workers=workers)

    monkeypatch.setattr(EvalRun, "play", play)
