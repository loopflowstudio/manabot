"""Count Standard never_reached rows by the start-state prerequisite their
definition names. Rows can fall in several clusters; 'other' has none.

usage: python3 prereq.py <dump.json> [cluster-to-list]
"""
import json, re, sys, collections
dump = json.load(open(sys.argv[1]))
want = sys.argv[2] if len(sys.argv) > 2 else None
CLUSTERS = {
    'equip': lambda b, t: 'equip: true' in b,
    'friendly creature (target/sacrifice/tap another you control)': lambda b, t:
        re.search(r'controlled_by: You[^)]*?\)?[^}]*?types_any: \[Creature', b) is not None
        or re.search(r'what: (Another|Other)\w*', b) is not None
        or 'creature you control' in t.lower(),
    'raid / attacked this turn': lambda b, t: 'AttackedThisTurn' in b or 'Raid' in t,
    'kicker': lambda b, t: 'Kicked' in b,
    'artifact or enchantment target': lambda b, t: re.search(r'artifact or enchantment|target artifact|target enchantment', t.lower()) is not None,
    'spell on the stack (counter/copy)': lambda b, t: 'Counter {' in b or 'target spell' in t.lower(),
    'cast trigger': lambda b, t: b.startswith('Some(Triggered { condition: Casts'),
    'graveyard activation': lambda b, t: 'zone: Graveyard' in b,
    'life gained this turn': lambda b, t: 'GainsLife' in b[:80] or 'gained life this turn' in t,
    'loyalty': lambda b, t: 'Loyalty' in b.split('cost_modifications')[0],
}
counts = collections.Counter(); examples = collections.defaultdict(list)
for x in dump:
    if x['status'] != 'never_reached':
        continue
    hit = [name for name, test in CLUSTERS.items() if test(x['body'], x['text'])]
    for name in hit or ['other']:
        counts[name] += 1; examples[name].append(x['name'])
for name, n in counts.most_common():
    print(f'{n:4d}  {name}  e.g. {", ".join(sorted(set(examples[name]))[:5])}')
if want:
    print('\n'.join(sorted(set(examples[want]))))
