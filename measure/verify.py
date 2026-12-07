from pathlib import Path
import json
import re
import statistics

root = Path(__file__).resolve().parent / "results"
budget = json.loads(Path("managym/perf/baseline.json").read_text())
arms = ("base", "candidate")
search_times = {"samples_s", "worst_s", "median_s", "total_s", "worst_overall_s", "total_overall_s"}

def load(arm, name):
    return [json.loads(line) for line in (root / arm / f"{name}.jsonl").read_text().splitlines()]

def payload(rows, omit):
    return [{k: v for k, v in row.items() if k not in omit} for row in rows]

def compare(name, reference, omit):
    for arm in arms:
        assert payload(load(arm, name), omit) == payload(reference, omit), (arm, name)

steps = load("base", "bench_steps-1")
search = load("base", "bench_search-1")
states = load("base", "states-1")
step_times = {"elapsed_s", "steps_per_s"}
for key in ("games", "steps", "digest"):
    assert budget["bench_steps"][key] == steps[0][key]
assert steps[0]["capped"] == 0
assert [r["seed"] for r in search[:-1]] == [1, 2, 3]
for r in search[:-1]:
    assert budget["bench_search"]["seeds"][str(r["seed"])]["digest"] == r["digest"]
    assert r["decisions"] == len(r["action_counts"]) == 40 and r["cap_hits"] == 0
for n in (1, 2):
    compare(f"bench_steps-{n}", steps, step_times)
    compare(f"bench_search-{n}", search, search_times)
    compare(f"states-{n}", states, {"ms"})
compare("bench_steps-counted", steps, step_times)
compare("bench_search-counted", load("base", "bench_search-counted"), search_times)
compare("search-profile", search, search_times)
print("Checked digests", steps[0]["digest"], [r["digest"] for r in search[:-1]], "states",len(states)-1, states[-1])
print("Search decisions and simulations", sum(r["decisions"] for r in search[:-1]), sum(r["simulations"] for r in search[:-1]))
for arm in arms:
    for bench in ("bench_steps", "bench_search"):
        for n in (1,2):
            stem = root / arm / f"{bench}-{n}"
            usage = stem.with_suffix(".time").read_text()
            cpu = re.search(r"Percent of CPU this job got: (\d+)%", usage)[1]
            rss = re.search(r"Maximum resident set size \(kbytes\): (\d+)", usage)[1]
            def throttles(suffix):
                return int(re.search(r"nr_throttled (\d+)", stem.with_suffix(suffix).read_text())[1])
            print(arm, bench, n, {k:v for k,v in load(arm,stem.name)[-1].items() if k in {"elapsed_s","steps_per_s","total_overall_s","worst_overall_s"}}, "cpu%",cpu,"rss KiB",rss,"throttles",throttles(".after")-throttles(".before"))
        counts = (root/arm/(bench+".cachegrind"))
        if counts.exists():
            print(arm, bench, "guest instructions", re.search(r"I\s+refs:\s+([\d,]+)", counts.read_text())[1])
scale = load("base","states-first")
for name in ("states-first", "scaling-1", "scaling-2"):
    compare(name, scale, {"ms"})
for i, row in enumerate(scale[:-1]):
    if row["checkpoint"] == "priority":
        print(row["state"],row["size"],"cold characteristics ms",[(arm,statistics.median(load(arm, f"scaling-{n}")[i]["ms"] for n in (1,2))) for arm in arms])
test = (root/"candidate/debug.txt").read_text()
assert re.search(r"test result: ok\. 1 passed; 0 failed;", test)
print("Nested mana value, CDA power and arrival debug test passed.")
if (root/"direct").exists():
    for n in (3,4):
        for arm in ("base","direct"):
            for name, ref, omit in (
                ("bench_steps", steps, step_times), ("bench_search", search, search_times),
                ("states", states, {"ms"}), ("scaling", scale, {"ms"})):
                assert payload(load(arm,f"{name}-{n}"),omit)==payload(ref,omit), (arm,name,n)
    for name, ref, omit in (
        ("states-first",scale,{"ms"}), ("search-profile",search, search_times),
        ("bench_steps-counted",steps,step_times),
        ("bench_search-counted",load("base","bench_search-counted"), search_times)):
        assert payload(load("direct",name),omit)==payload(ref,omit), name
    assert re.search(r"test result: ok\. 1 passed; 0 failed;", (root/"direct/debug.txt").read_text())
    for arm in ("base","direct"):
        for bench,key in (("bench_steps","elapsed_s"),("bench_search","total_overall_s"),("bench_search","worst_overall_s")):
            measurements = [load(arm, f"{bench}-{n}")[-1][key] for n in (3,4)]
            print("direct comparison",arm,key,measurements,statistics.median(measurements))
        for bench in ("bench_steps","bench_search"):
            print(arm, bench, "guest instructions",re.search(r"I\s+refs:\s+([\d,]+)",(root/arm/(bench+".cachegrind")).read_text())[1])
    for i,row in enumerate(scale[:-1]):
        if row["checkpoint"] == "priority":
            print("direct comparison",row["state"],row["size"],[(arm,statistics.median(load(arm,f"scaling-{n}")[i]["ms"] for n in (3,4))) for arm in ("base","direct")])
if (root/"direct/bench_search-5.jsonl").exists():
    def proportional_change(base,direct):
        return f"{(direct/base-1)*100:+.2f}%"
    for arm in ("base","direct"):
        assert payload(load(arm,"bench_steps-5"),step_times) == payload(steps,step_times)
        assert payload(load(arm,"bench_search-5"),search_times) == payload(search,search_times)
        assert payload(load(arm,"steps-profile"),step_times) == payload(steps,step_times)
        for n in (3,4,5):
            for bench in ("bench_steps", "bench_search"):
                stem = root/arm/f"{bench}-{n}"
                usage = stem.with_suffix(".time").read_text()
                throttle = [int(re.search(r"nr_throttled (\d+)",stem.with_suffix(ext).read_text())[1]) for ext in (".before",".after")]
                print("cpu",arm,n,bench,re.search(r"Percent of CPU this job got: (\d+)%",usage)[1], "throttles",throttle[1]-throttle[0])
    for bench,k in (("bench_steps","elapsed_s"),("bench_search","total_overall_s"),("bench_search","worst_overall_s")):
        values={arm:[load(arm,f"{bench}-{n}")[-1][k] for n in (3,4,5)] for arm in ("base","direct")}
        b,d = (statistics.median(values[arm]) for arm in ("base","direct"))
        print("FINAL",bench,k,values,"medians",b,d,proportional_change(b,d))
    for bench,k,ref,omit in (("short-steps","elapsed_s",steps,step_times),("short-search","total_overall_s",load("base","bench_search-counted"),search_times)):
        for arm in ("base","candidate","direct"):
            values=[]
            for n in (1,2):
                rows=load(arm,f"{bench}-{n}")
                assert payload(rows,omit)==payload(ref,omit)
                values.append(rows[-1][k])
            print(bench,arm,values)
    print("Debug CR613",re.search(r"test result: ok\. (\d+) passed; 0 failed;",(root/"direct/debug-cr613.txt").read_text())[1])
