"""Exercise Academy from an installed engine wheel, outside the checkout.

The release installer supplies the extra. This proof needs only that runtime:
no test framework, browser, training distribution or build tool is imported.
"""

from importlib.metadata import distributions
import json
import os
from pathlib import Path
from queue import Queue
import re
import signal
import socket
import subprocess
import sys
import tempfile
from threading import Thread
from time import monotonic
from typing import Any
from urllib.parse import parse_qs, urlparse
from urllib.request import urlopen

from websockets.sync.client import ClientConnection, connect

import managym

INSTALL_COMMAND = (
    "uv pip install --python .venv/bin/python --only-binary :all: 'managym[academy]'"
)
LAUNCH_COMMAND = "uv run --no-project managym academy"
DEFAULT_URL = "http://127.0.0.1:8000"


def _settled_message(ws: ClientConnection) -> dict[str, Any]:
    """Wait up to 30 seconds for a reply after progress and early receipts.

    An accepted command can still be running the opponent; only its settled
    reply supplies the next playable frame. Errors pass through to assertions.
    """
    deadline = monotonic() + 30
    while True:
        # The wire envelope contains heterogeneous JSON frames and receipts.
        message: dict[str, Any] = json.loads(
            ws.recv(timeout=max(0, deadline - monotonic()))
        )
        if message["type"] == "work_status":
            continue
        if (
            message["type"] == "command_outcome"
            and message.get("status") == "accepted"
            and (message.get("work") or {}).get("state") == "running"
        ):
            continue
        return message


def main() -> None:
    prefix = Path(sys.prefix).resolve()
    assert Path(managym.__file__).resolve().is_relative_to(prefix)
    assert Path(managym._managym.__file__).resolve().is_relative_to(prefix)
    installed = {d.metadata["Name"].lower() for d in distributions()}
    assert not installed.intersection({"manabot", "torch", "etude-sdk"})
    with tempfile.TemporaryDirectory(prefix="academy-wheel-") as directory:
        ready: Queue[str] = Queue()
        log: list[str] = []
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "managym.academy",
                "play",
                "--deck",
                "interactive",
                "--opponent-deck",
                "interactive",
                "--opponent",
                "passive",
                "--seed",
                "7",
                "--no-open",
                "--port",
                "0",
                "--traces-dir",
                directory,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            # Ignore checkout overrides: this proof must serve installed bytes.
            env={**os.environ, "PYTHONPATH": "", "ACADEMY_FRONTEND_BUILD": ""},
        )

        def read_output() -> None:
            assert process.stdout is not None
            for line in process.stdout:
                log.append(line)
                if line.startswith("ACADEMY_PLAY_READY "):
                    ready.put(line)

        reader = Thread(target=read_output, daemon=True)
        reader.start()
        try:
            record = json.loads(
                ready.get(timeout=30).removeprefix("ACADEMY_PLAY_READY ")
            )
            url = record["url"]
            port = urlparse(url).port
            assert port is not None
            assert record["traces_dir"] == str(Path(directory).resolve())
            launch_id = parse_qs(urlparse(record["open"]).query)["launch"][0]
            assert record["open"].startswith(url + "/?launch=")

            def get(path: str) -> bytes:
                with urlopen(url + path, timeout=10) as response:
                    return response.read()

            shell = get("/").decode()
            assert get("/replay") == shell.encode()
            assets = re.findall(r'[^"\s<>]*_app/immutable/[^"\s<>]+', shell)
            assert assets, shell
            assert get("/" + assets[0].removeprefix("./").lstrip("/"))
            catalog = json.loads(get("/api/opponents"))
            assert catalog["extension"] is None and catalog["opponents"] == []
            with connect(
                url.replace("http:", "ws:") + "/ws/play", open_timeout=10
            ) as ws:
                ws.send(
                    json.dumps(
                        {
                            "type": "new_game",
                            "config": {"launch": launch_id},
                        }
                    )
                )
                payload = _settled_message(ws)
                assert payload["launch"] == launch_id
                assert payload["recovery"]["frame"]["prompt"]
                ws.send(
                    json.dumps(
                        {
                            "type": "new_game",
                            "config": {
                                "hero_deck": {"Mountain": 1, "Gray Ogre": 1},
                                "villain_deck": {"Forest": 1, "Llanowar Elves": 1},
                                "villain_type": "search",
                                "villain_sims": 1,
                                "seed": 7,
                            },
                        }
                    )
                )
                payload = _settled_message(ws)
                frame = payload["recovery"]["frame"]
                for step in range(300):
                    if frame["projection"]["game_over"]:
                        break
                    offer = frame["offers"][0]
                    ws.send(
                        json.dumps(
                            {
                                "type": "command",
                                "command": {
                                    "command_id": f"wheel-{step}",
                                    "match_id": frame["match_id"],
                                    "expected_revision": frame["revision"],
                                    "prompt_id": frame["prompt"]["id"],
                                    "offer_id": offer["id"],
                                    "answers": [],
                                },
                            }
                        )
                    )
                    payload = _settled_message(ws)
                    assert payload["status"] == "accepted", payload
                    frame = payload["update"]["frame"]
                else:
                    raise AssertionError("Search game exceeded decision bound")
            traces = json.loads(get("/api/traces"))
            assert isinstance(traces, list) and traces
            trace_id = traces[0]["id"]
            route = f"/api/traces/{trace_id}"
            index = json.loads(get(f"{route}/recording"))
            key = next(
                position["key"]
                for position in index["positions"]
                if position["kind"] == "choice"
            )
            choice = json.loads(get(f"{route}/positions/{key}"))
            assert choice["decision"]["frame"]["offers"]
        finally:
            process.send_signal(signal.SIGINT)
            try:
                status = process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise
            reader.join(timeout=5)
            if status != 0:
                raise AssertionError(f"Academy exited {status}: {''.join(log)}")
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", port))
    print(
        "ACADEMY_WHEEL_PROOF "
        + json.dumps(
            {
                "manabot": False,
                "torch": False,
                "site": True,
                "played": True,
                "replay": True,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
