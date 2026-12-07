import gzip
import json
from pathlib import Path

root = Path(__file__).resolve().parent
ref = json.loads(Path("managym/perf/baseline.json").read_text())

def rows(path):
    return [json.loads(row) for row in path.read_text().splitlines()]

def search(path):
    return [{k: row[k] for k in ("seed", "decisions", "digest", "score_digest_blake3", "simulations", "cap_hits", "action_counts")} for row in rows(path) if "seed" in row]

def steps(path):
    row, = rows(path)
    return {k:row[k] for k in ("games","capped","steps","digest")}

base = root/"base"
probe = root/"probe"
expected = {k:ref["bench_steps"][k] for k in ("games","steps","digest")} | {"capped":0}
for folder in (base,probe):
    for required in ("steps-guest.jsonl", "steps-profile.jsonl", "steps-2.jsonl", "steps-3.jsonl"):
        assert (folder/required).is_file(), required
    for p in folder.glob("steps*.jsonl"):
        assert steps(p) == expected, p
    assert steps(folder/"steps.jsonl") == expected
    assert (folder/"search-2.jsonl").is_file()
    for p in folder.glob("search*.jsonl"):
        assert search(p) == search(base/"search.jsonl"), p
    scored = search(folder/"search.jsonl")
    assert len(scored) == 3
    assert {str(row["seed"]):row["digest"] for row in scored} == {k:v["digest"] for k,v in ref["bench_search"]["seeds"].items()}

def state_key(row):
    return tuple(row[k] for k in ("state","size","checkpoint","layer"))

for name in ("states-timing","states-allocations","states-search","states-profile"):
    ref_rows = rows(base/f"{name}.jsonl")
    got_rows = rows(probe/f"{name}.jsonl")
    assert ref_rows[-1] == got_rows[-1], name
    assert {state_key(r):r["work"] for r in ref_rows[:-1]} == {state_key(r):r["work"] for r in got_rows[:-1]}, name
    assert {r["state"] for r in ref_rows[:-1]} == {"diverse-statics","duplicate-creatures","duplicate-tokens"}
    print(name,len(ref_rows)-1,ref_rows[-1])
for b in ("steps","search","states"):
    count = seed = types = triggers = 0
    with gzip.open(base/f"{b}.stacks.gz", "rt") as file:
        stacks = file.readlines()
    for line in stacks:
        stack, n = line.rsplit(" ",1)
        n = int(n)
        count += n
        if "build_seed" in stack:
            seed += n
            types += n*("creature_types" in stack or "CreatureTypes>::among" in stack)
            triggers += n*("EffectiveTrigger" in stack)
    print(b,dict(total=count,build_seed=seed,creature_types=types,effective_trigger=triggers))
plain_states = rows(base/"states-allocations.jsonl")[:-1]
shared_states = rows(probe/"states-allocations.jsonl")[:-1]
assert len(plain_states) == 99 and all(row["work"]["source_plans"] == 0 for row in plain_states)
assert [(r["allocations"],r["allocated_bytes"]) for r in plain_states] == [(r["allocations"],r["allocated_bytes"]) for r in shared_states]
base_search = rows(base/"states-search.jsonl")[:-1]
probe_search = rows(probe/"states-search.jsonl")[:-1]
assert len(base_search) == 45
assert sum(r["work"]["source_plans"] for r in base_search) == 162
for name, savings in (("allocations", 1127), ("allocated_bytes", 120428)):
    assert sum(r[name] for r in base_search) - sum(r[name] for r in probe_search) == savings
for arm, count in ((base, 35_894_709_658), (probe, 35_809_806_976)):
    log = (arm/"steps-guest.txt").read_text()
    assert int(log.split("I refs:")[-1].strip().replace(",", "")) == count
print("Verified step, search, instruction and state receipts.")
