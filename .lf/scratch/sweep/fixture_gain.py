"""Compare two coverage reports per Pass 2 prerequisite cluster.

usage: python3 fixture_gain.py <dump.json> <before.json> <after.json>
dump.json is the Pass 2 definition dump of Standard never_reached rows.
"""
import json, sys, collections
sys.argv, args = sys.argv[:2] + [sys.argv[1]], sys.argv[1:]
import importlib.util, io, contextlib
spec = importlib.util.spec_from_file_location('prereq', __file__.replace('fixture_gain.py', 'prereq.py'))
prereq = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(prereq)
dump, before, after = (json.load(open(p)) for p in args)

def statuses(report):
    out = {}
    for card in report['cards']:
        for a in card['abilities']:
            out[(card['definition'], card['name'], a['kind'], a['printed_index'])] = a['status']
    return out
b, a = statuses(before), statuses(after)
total, gained = collections.Counter(), collections.Counter()
for x in dump:
    if x['status'] != 'never_reached':
        continue
    key = (x['key'], x['name'], x['kind'], x['index'])
    hit = [n for n, t in prereq.CLUSTERS.items() if t(x['body'], x['text'])] or ['other']
    for n in hit:
        total[n] += 1
        gained[n] += a.get(key) == 'resolved'
for n, t in total.most_common():
    print(f'{gained[n]:4d}/{t:<4d} {n}')
moved = collections.Counter((b[k], a.get(k)) for k in b if a.get(k) != b[k])
print('catalog status changes (before -> after):')
for (x, y), n in moved.most_common():
    print(f'{n:5d}  {x} -> {y}')
