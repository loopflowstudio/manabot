import concurrent.futures
import re
from etude.controller.source import open_source
from etude.launch.schemas import AttemptRecord

study = "tla_scene_allocation"
storage = open_source(f"r2://manabot/jobs/{study}")
arms = (
    "scene-w160l8-p2", "scene-w160l8-p6", "scene-w160l12-p4",
    "scene-w256l8-p4", "scene-w384l8-p2-m4", "scene-w384l8-p6-m4",
    "v11-w384l8-control",
)

def inspect(arm):
    prefix = f"{arm}-u800@40902/"
    keys = tuple(k for k in storage.keys(prefix + "attempts/") if re.search(r"/attempts/[^/]+\.json$", k))
    output = []
    for key in keys:
        attempt = key.rsplit("/", 1)[-1].removesuffix(".json")
        record = AttemptRecord.model_validate_json(storage.get(key))
        pieces = record.log_pieces(attempt)
        text = b"".join(storage.get(prefix + p) for p in pieces).decode(errors="replace")
        for line in text.splitlines():
            if re.search(r"deadline=|collector and learner agree|collect.*learner agree|AssertionError|capability=|phase run:|Building managym|  × ", line):
                output.append(line.strip())
    return arm, keys, tuple(dict.fromkeys(output))

with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    for arm, keys, lines in pool.map(inspect, arms):
        print(f"{arm}: {len(keys)} stored attempts")
        for line in lines[:14]:
            print(" ", line)
