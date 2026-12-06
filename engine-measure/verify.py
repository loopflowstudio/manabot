import json
import re
from pathlib import Path

here = Path(__file__).resolve().parent
baseline = here.parent / 'card-perf'
evidence = here / 'evidence'

def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def instructions(path):
    return int(re.search(r'(\d+)\s+instructions retired', path.read_text())[1])

for name, keys in [
    ('steps', 'digest games steps capped'),
    ('search', 'digest score_digest_blake3 action_counts simulations cap_hits decisions seed'),
]:
    expected = rows(baseline / f'base.bench_{name}.jsonl')
    for label in [f'candidate.{name}', f'curated.{name}']:
        actual = rows(evidence / f'{label}.jsonl')
        assert len(expected) == len(actual)
        for previous, current in zip(expected, actual):
            if 'digest' in previous:
                assert all(previous[k] == current[k] for k in keys.split()), label
    a = instructions(baseline / f'base.bench_{name}.time')
    b = instructions(evidence / f'candidate.{name}.time')
    print(f'{name}: {a:,} -> {b:,} ({b/a-1:+.2%})')

state = 'cloud-equip-discount'
expected = rows(baseline / 'committed-states' / f'{state}.jsonl')
actual = rows(evidence / 'cloud.states.jsonl')
for row in actual + expected:
    row.pop('ms', None)
assert actual == expected
expected = [r for r in rows(baseline/'allocations.jsonl') if r.get('state')==state and r.get('layer')=='search']
actual = [r for r in rows(evidence/'cloud.allocations.jsonl') if 'layer' in r]
assert rows(evidence/'warm.allocations.jsonl') == rows(baseline/'allocations.jsonl')
assert [r for r in actual if r['checkpoint']=='equip-target'] == [r for r in expected if r['checkpoint']=='equip-target']
for size in (4,8,16):
    for card in ('cloud','undiscounted','yargle'):
        label = f'{card}.{size}'
        row, = rows(evidence / f'{label}.jsonl')
        assert row['simulations'] == row['cap_hits'] == 4*(size+1)
        assert row['actions'] == size + 1
        count = instructions(evidence / f'{label}.time') / row['repeats']
        print(label, round(count), row['score_digest'])
        if size == 16:
            sampled, = rows(evidence / f'{card}.profile.jsonl')
            assert sampled['score_digest'] == row['score_digest']
