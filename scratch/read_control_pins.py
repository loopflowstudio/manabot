import json, sys
from etude.storage import storage_from_uri
from etude.train.read import read
storage = storage_from_uri("r2://manabot/jobs")
out = {}
for exp, run in [("tla_learning_utilization","control@40901"),("tla_learning_utilization","control@40902"),("tla_trophies_colab_500k_v2","w160l8@40902"),("tla_trophies_colab_500k_v2","w64@40902")]:
    data = read(storage, exp, run)
    out[f"{exp}/{run}"] = [json.loads(r.model_dump_json()) for r in data.checkpoints]
    print(exp, run, len(data.checkpoints), file=sys.stderr)
json.dump(out, open("/tmp/mtg534/pins.json","w"), indent=1)
