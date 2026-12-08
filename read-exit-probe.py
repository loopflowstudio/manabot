from json import dumps

from etude.run import RunListing
from etude.storage import storage_from_uri
from etude.train.read import read_located

from experiments.search_exit import PROBE_PHASES

experiment = "search_exit"
address = f"{experiment}/throughput-opt@79101"
source = storage_from_uri("r2://manabot/jobs")
listing = RunListing.read(source, experiments=(experiment,))
(located,) = (run for run in listing.declarations if run.file.id == address)
run = read_located(listing.storage, located, listing.keys)
fields = (
    "probe/warmup",
    "probe/games_started",
    "probe/forward_rows",
    "probe/cell_wall_seconds",
    "probe/labels_per_update",
    "probe/retained_labels_per_wall_second",
    "probe/reproducible_overrides_per_wall_second",
    "probe/updates_per_hour",
    "probe/peak_process_tree_rss_bytes",
    "coordinates/vram_peak_bytes",
    "probe/gpu_utilization_samples",
    "probe/shared_gpu_utilization_mean_pct",
    "probe/dynamo_frames",
    "probe/dynamo_recompiles",
    "probe/nonfinite_steps",
    *(f"probe/phase_seconds/{key}" for key in PROBE_PHASES),
)
cells = {}
for field in fields:
    points = run.points(field, "updates")
    for update, value in zip(points.x.tolist(), points.y.tolist(), strict=True):
        cells.setdefault(int(update), {})[field] = value
for update, cell in sorted(cells.items()):
    if not cell.get("probe/warmup"):
        cell["vs_historical_l40s"] = (
            cell["probe/retained_labels_per_wall_second"] / 6.29
        )
    print(dumps({"update": update, **cell}, allow_nan=False))
print(f"{run.address} {run.stored_state}; {len(cells)} measured cells including warmup")
