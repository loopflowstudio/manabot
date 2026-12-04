import json, sys
d = json.load(open(sys.argv[1]))
c = json.loads(d["declaration"]["config_json"])
def strip(o):
    if isinstance(o, dict):
        return {k: ("<%d decks>" % len(v) if k == "decks" else strip(v)) for k, v in o.items() if k not in ("identities",)}
    if isinstance(o, list):
        return [strip(x) for x in o][:6]
    return o
print(json.dumps(strip(c), indent=1)[:9000])
print("source", c["training"]["identities"].get("source_commit"))
