from pathlib import Path
import json
import statistics
import re

root = Path(__file__).resolve().parent / "results"
def read(rel):
    return [json.loads(s) for s in (root / rel).read_text().splitlines()]
def identity(row):
    return {k: v for k, v in row.items() if k not in {"total_s","median_s","worst_s","samples_s","elapsed_s","steps_per_s"}}
base_steps = identity(read("base/bench_steps.jsonl")[0])
base_search = [identity(x) for x in read("base/bench_search.jsonl") if "seed" in x]
print("steps:",base_steps)
print("search:",[(x['seed'],x['decisions'],x['simulations'],x['cap_hits'],x['digest'],x['score_digest_blake3']) for x in base_search])
assert base_steps == {"games":512, "capped":0, "steps":113735, "digest":4384023519714133525}
assert [x['digest'] for x in base_search] == [5846306511490100383,6849724801651806960,874563612510166907]
for path in root.glob("*/*.jsonl"):
    rows = read(path.relative_to(root))
    for row in rows:
        if "steps_per_s" in row:
            assert identity(row) == base_steps, path
    if any("seed" in x for x in rows):
        assert [identity(x) for x in rows if "seed" in x] == base_search, path

for b in ("bench_steps", "bench_search"):
    print(b)
    for arm in ("active","bypass"):
        metrics = [x["layer_metrics"] for x in read(f"diagnostic/{b}-{arm}.jsonl") if "layer_metrics" in x]
        print(arm,"boards", sum(x["boards"] for x in metrics))
        for field in ("story_calls","story_builds","story_present"):
            print(field, [sum(x[field][i] for x in metrics) for i in range(4)])
        if b == "bench_steps":
            assert [x["boards"] for x in metrics] == [216437]
        if b == "bench_search":
            assert [x["boards"] for x in metrics] == [3003335,2455927,1916667]
        if arm=="active":
            assert all(not any(x["story_present"]) for x in metrics)
def cells(rows):
    return {(x['state'],x['size'],x['checkpoint'],x['layer']):x for x in rows if 'state' in x}
def digest(rows):
    return [x for x in rows if 'state' not in x]
base_states = read("base/states.jsonl")
active = read("diagnostic/states-active.jsonl")
bypass = read("diagnostic/states-bypass.jsonl")
assert digest(active)==digest(base_states)
assert digest(read("diagnostic/sin-active.jsonl"))==digest(bypass) and digest(bypass)
assert digest(read("diagnostic/scaling-bypass.jsonl"))==digest(bypass)
assert cells(base_states).keys()==cells(active).keys()
baseline = cells(base_states)
skip = cells(bypass)
assert skip.keys()=={k for k in baseline if k[0]=="sin-land-copies"}
for key,x in cells(active).items():
    right = dict(x["work"]); story=right.pop("story")
    assert baseline[key]["work"]==right
    if key in skip:
        y=skip[key]
        assert not any(story['present'])
        assert right['output']==y['work']['output'] and right['witness_digest']==y['work']['witness_digest']
        if key[-1]=="step:resolve":
            print(key, "active/bypass boards",right['boards'],y['work']['boards'],"allocs",x['allocations'],y['allocations'],"story",story)
    elif key[-1]=="step:resolve":
        print(key,"positive control boards",right["boards"],"story",story)
for arm in ("base","probe"):
    directory=root/arm
    files=[directory/'bench_steps.time',*sorted(directory.glob('steps-*.time'))]
    cpu=lambda p:float(re.search(r'User time \(seconds\): ([.0-9]+)',p.read_text())[1])
    print(arm,"step user s",[cpu(p) for p in files],"search user s",cpu(directory/'bench_search.time'))
    print(arm,"search total", read(f"{arm}/bench_search.jsonl")[-1])
    for path in directory.glob('*.before'):
        after=path.with_suffix('.after')
        assert after.exists()
        for name in ["nr_throttled","throttled_time"]:
            stat=lambda p: int(re.search(r'^'+name+r' (\d+)',p.read_text(),re.M)[1])
            print("throttled",path.name,name,stat(after)-stat(path)) if stat(after)!=stat(path) else None
    v=directory/'guest-instructions.log'
    if v.exists(): print(arm,re.findall('I +refs:.*',v.read_text()))
for p in sorted(root.glob("*/*.stacks")):
    counts=dict(total=0,story=0,layer=0,day=0,index=0,obs=0)
    for s in p.read_text().splitlines():
        try: stack,w=s.rsplit(" ",1); w=int(w)
        except ValueError: continue
        counts["total"]+=w
        for k,term in [("story","sync_enduring_story"),("layer","compute_board"),("day","sync_day_night"),("index","build_trigger_index"),("obs","try_new")]:
            if term in stack: counts[k]+=w
    print(p.relative_to(root),counts)

for path in root.glob("diagnostic/sin-time-*.jsonl"):
    rows=read(path.relative_to(root))
    assert digest(rows)==digest(read("diagnostic/sin-time-active-2.jsonl"))
    print(path.name,[(k[1], x['ms']) for k,x in cells(rows).items() if k[-1]=="step:resolve"])
