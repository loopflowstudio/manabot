"""Drive the installed Academy CLI and record the cold and warm play outcomes."""
import argparse
from hashlib import file_digest
from importlib.metadata import version
import json
import os
import sqlite3
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread
from time import monotonic
from urllib.parse import parse_qs, urlparse

from websockets.sync.client import connect

SCENE = "2bd2fafef222673338866102e8dec5069a5a0ac73143a4226706f8399f75d5c8"
V11 = "e99899b91d7a20a86ff69645dc094eb475894afb491b9eee5d08f84506a20bbd"
POLICY_SIZES = {SCENE: 76535328, V11: 5671666}


def settled(ws):
    deadline = monotonic() + 75
    while True:
        payload = json.loads(ws.recv(timeout=max(0, deadline - monotonic())))
        if payload["type"] == "work_status":
            continue
        if (
            payload["type"] == "command_outcome"
            and payload.get("status") == "accepted"
            and (payload.get("work") or {}).get("state") == "running"
        ):
            continue
        return payload


def catalog(cli):
    output = subprocess.check_output([cli, "opponents", "--json"], text=True)
    data = json.loads(output)
    selected = [
        {key: row.get(key) for key in ("name", "aliases", "available", "supports_search", "search_reason", "reason")}
        for row in data["opponents"]
        if row.get("policy", {}).get("artifacts", {}).get("actor") in (SCENE, V11)
    ]
    return data["default_opponent"], selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario", choices=("default", "older-first", "older-second", "legacy", "hosted-search", "native-search"))
    parser.add_argument("cache", type=Path)
    arguments = parser.parse_args()
    cache = arguments.cache.resolve()
    device = os.environ["MANABOT_EVAL_DEVICE"]
    os.environ.update(MANABOT_CACHE_DIR=str(cache), ACADEMY_HOSTED_POLICIES="1", OMP_NUM_THREADS="2", VECLIB_MAXIMUM_THREADS="2")
    cli = str(Path(sys.executable).with_name("managym"))
    if not Path(cli).is_file():
        raise FileNotFoundError(cli)
    catalog_before = catalog(cli)
    print(json.dumps({"version": version("manabot"), "device": device, "scenario": arguments.scenario, "catalog_before": catalog_before}), flush=True)
    if arguments.scenario in ("default", "older-first"):
        assert catalog_before[0] == "manabot", catalog_before
        assert not (cache / "sha256" / f"{SCENE}.safetensors").exists()
    options = {
        "legacy": ["--opponent", "tla-trophies-tau-x2-1000"],
        "hosted-search": ["--opponent", "manabot", "--decklists", "open", "--search", '{"rollouts":64,"depth":12}'],
        "native-search": ["--opponent", "search-64"],
    }.get(arguments.scenario, [])
    trace_dir = cache / ("traces-" + arguments.scenario)
    command = [cli, "play", "--no-open", "--port", "0", "--seed", "7", "--order", "draw", "--traces-dir", str(trace_dir), *options]
    started = monotonic()
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    ready = Queue()

    def read_output():
        for line in process.stdout:
            lines.append(line)
            if line.startswith("ACADEMY_PLAY_READY "):
                ready.put(json.loads(line.removeprefix("ACADEMY_PLAY_READY ")))
        ready.put(None)

    reader = Thread(target=read_output, daemon=True)
    reader.start()
    error = None
    game = None
    try:
        try:
            record = ready.get(timeout=75)
        except Empty:
            raise AssertionError("Academy did not emit READY within 75 seconds") from None
        if record:
            launch = parse_qs(urlparse(record["open"]).query)["launch"][0]
            with connect(record["url"].replace("http:", "ws:") + "/ws/play", open_timeout=10) as ws:
                ws.send(json.dumps({"type": "new_game", "config": {"launch": launch}}))
                payload = settled(ws)
                if not payload.get("recovery"):
                    error = payload
                else:
                    game = payload["game"]
                    frame = payload["recovery"]["frame"]
                    print(json.dumps({"opening_s": round(monotonic() - started, 2), "opening_keys": list(payload), "game": payload.get("game"), "opponent": payload.get("opponent"), "opponent_label": payload.get("opponent_label")}), flush=True)
                    expected_label = {
                        "default": "w256l12-p6.2026-12-10@u1500-ema",
                        "hosted-search": "w256l12-p6.2026-12-10@u1500-ema",
                        "legacy": "trophies",
                        "native-search": "Search 64",
                    }.get(arguments.scenario)
                    if expected_label is not None:
                        assert expected_label.lower() in payload["opponent_label"].lower(), payload["opponent_label"]
                    count = 6 if arguments.scenario in ("hosted-search", "native-search") else 16
                    for step in range(count):
                        assert not frame["projection"]["game_over"], frame
                        ws.send(json.dumps({"type": "command", "command": {
                            "command_id": f"scene-smoke-{step}",
                            "match_id": frame["match_id"],
                            "expected_revision": frame["revision"],
                            "prompt_id": frame["prompt"]["id"],
                            "offer_id": frame["offers"][0]["id"],
                            "answers": [],
                        }}))
                        payload = settled(ws)
                        assert payload.get("status") == "accepted", payload
                        frame = payload["update"]["frame"]
                    print(json.dumps({"accepted": count, "final_revision": frame["revision"]}), flush=True)
        else:
            error = "".join(lines)
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        reader.join(timeout=10)
        print("".join(lines), end="", flush=True)
    print(json.dumps({"error": error, "elapsed_s": round(monotonic() - started, 2)}), flush=True)
    if game is not None:
        with sqlite3.connect(trace_dir / "play.sqlite") as database:
            (opponent_moves, mirror_moves, native_search_moves, full_search_moves) = database.execute("""
                SELECT count(*), sum(json_extract(value, '$.bot_decision.mirror') IS NOT NULL),
                    sum(json_array_length(value, '$.bot_decision.search_scores') > 0),
                    sum(json_extract(value, '$.bot_decision.mirror.rollouts') >= 64
                        AND json_extract(value, '$.bot_decision.mirror.depth') = 12)
                FROM attempts, json_each(trace_json, '$.events')
                WHERE attempts.id = ?
                AND json_extract(value, '$.actor') = 'villain'
                AND json_extract(value, '$.decision.source') = 'policy'
                """, (game,)).fetchone()
        assert opponent_moves > 0, game
        if arguments.scenario == "hosted-search":
            assert mirror_moves > 0 and full_search_moves > 0, (game, mirror_moves, full_search_moves)
        if arguments.scenario == "native-search":
            assert native_search_moves > 0, game
        print(json.dumps({"opponent_moves": opponent_moves, "mirror_moves": mirror_moves, "native_search_moves": native_search_moves, "full_search_moves": full_search_moves}), flush=True)
    expected = V11 if arguments.scenario == "legacy" else SCENE
    if arguments.scenario != "native-search":
        artifact = cache / "sha256" / f"{expected}.safetensors"
        if artifact.exists():
            with artifact.open("rb") as stream:
                assert file_digest(stream, "sha256").hexdigest() == expected
            assert artifact.stat().st_size == POLICY_SIZES[expected]
            print(f"verified {expected} ({artifact.stat().st_size} bytes)", flush=True)
        elif arguments.scenario not in ("older-first", "older-second"):
            raise AssertionError(f"No cached artifact at {artifact}")
    catalog_after = catalog(cli)
    print(json.dumps({"catalog_after": catalog_after}), flush=True)
    if arguments.scenario in ("default", "hosted-search", "native-search", "legacy"):
        assert error is None, error
    if arguments.scenario in ("default", "hosted-search"):
        assert catalog_after[0] == "manabot"
        assert len(catalog_after[1]) == 2 and all(row["available"] for row in catalog_after[1])
        if arguments.scenario == "hosted-search" or os.environ.get("SCENE_EXPECT_SEARCH") == "1":
            assert next(row for row in catalog_after[1] if "manabot" in row["aliases"])["supports_search"]


if __name__ == "__main__":
    main()
