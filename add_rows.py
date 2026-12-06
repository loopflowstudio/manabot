import json, sys
path = "managym/tests/fixtures/oracle_rulings.jsonl"
rows = [json.loads(l) for l in open(path) if l.strip()]
raw = open(path).read()
new = json.load(open(sys.argv[1]))
have = {(r["card"], r["ruling_hash"]) for r in rows}
for n in new:
    key = (n["card"], n["ruling_hash"])
    assert key not in have, key
    r = {"card": n["card"], "published_at": "2025-06-06", "ruling_hash": n["ruling_hash"], "status": n.get("status", "tested")}
    if r["status"] == "tested":
        r["test"] = n["test"] if "::" in n["test"] else "cards::fin::" + n["test"]
    elif r["status"] == "needs":
        r["needs"] = n["needs"]
    else:
        r["reason"] = n["reason"]
    r["summary"] = n["summary"]
    rows.append(r)
rows.sort(key=lambda r: (r["card"], r["published_at"], r["ruling_hash"]))
with open(path, "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
