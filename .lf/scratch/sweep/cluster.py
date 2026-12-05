"""Cluster never_reached Standard rows by mechanical prerequisite.

usage: python3 cluster.py <report.json> <dump.json>
"""
import json, re, sys, collections
report = json.load(open(sys.argv[1]))
dump = json.load(open(sys.argv[2]))
cards = {c['definition']: c for c in report['cards'] if c['face'] == 'front'}
# A card none of whose rated abilities reached the stack probably never left hand.
untouched = {k for k, c in cards.items()
             if all(a['status'] in ('never_reached', 'never_applied', 'listed') for a in c['abilities'])}
def first_ident(s, after):
    m = re.search(re.escape(after) + r'\s*([A-Za-z]+)', s)
    return m.group(1) if m else '?'
clusters = collections.defaultdict(list)
for x in dump:
    if x['status'] != 'never_reached':
        continue
    b = x['body']
    if x['key'] in untouched:
        c = 'card never used (no ability of the card reached the stack)'
    elif x['kind'] == 'triggered':
        c = 'trigger: ' + first_ident(b, 'condition:')
    elif x['kind'] == 'activated':
        costs = re.findall(r'how: (\w+)', b.split('cost_modifications')[0])
        whats = re.findall(r'what: (\w+)', b.split('cost_modifications')[0])
        zone = first_ident(b, 'zone:')
        loyal = 'loyalty' in b.split('cost_modifications')[0].lower()
        c = 'activated: ' + ('zone ' + zone if zone != 'Battlefield' else
                             'loyalty' if loyal else
                             'costs ' + ','.join(f'{w}:{h}' for w, h in zip(whats, costs)) if costs else 'mana only')
    else:
        c = x['kind']
    clusters[c].append(x['name'])
for c, names in sorted(clusters.items(), key=lambda kv: -len(kv[1])):
    print(f'{len(names):4d}  {c}  e.g. {", ".join(sorted(set(names))[:4])}')
print(sum(map(len, clusters.values())))
