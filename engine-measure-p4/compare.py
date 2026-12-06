"""Compare c558fcaf57 (after) against a78201a0cd (before), plus main curated."""
import json, re, sys
from pathlib import Path

here = Path(__file__).resolve().parent
before = here / 'before'
after = here / 'after'
main = here / 'main'

def rows(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]

def instr(path):
    return int(re.search(r'(\d+)\s+instructions retired', path.read_text())[1])

def strip(row, drop=('elapsed_s', 'steps_per_s', 'elapsed', 'seconds', 'wall_s')):
    return {k: v for k, v in row.items() if k not in drop and 'elapsed' not in k and 'per_s' not in k and not k.endswith('_ms') and not k.endswith('_ns') and not k.endswith('_s')}

bad = 0
for name in ['candidate.steps', 'candidate.search']:
    b, a = rows(before / f'{name}.jsonl'), rows(after / f'{name}.jsonl')
    same = [strip(x) for x in b] == [strip(x) for x in a]
    bi, ai = instr(before / f'{name}.time'), instr(after / f'{name}.time')
    print(f'{name}: behavior {"same" if same else "DIFF"}  {bi:,} -> {ai:,} ({(ai-bi)/bi:+.3%})')
    bad += not same
for card in ['cloud', 'undiscounted', 'yargle', 'mauler']:
    for size in [4, 8, 16]:
        f = f'{card}.{size}'
        b, a = rows(before / f'{f}.jsonl'), rows(after / f'{f}.jsonl')
        same = b[-1].get('score_digest') == a[-1].get('score_digest') and b[-1].get('actions') == a[-1].get('actions')
        bi, ai = instr(before / f'{f}.time') / 40, instr(after / f'{f}.time') / 40
        print(f'{f}: digest {"same" if same else "DIFF"}  {bi/1e6:.2f}M -> {ai/1e6:.2f}M per reply ({(ai-bi)/bi:+.1%})')
        bad += not same
for card in ['cloud', 'undiscounted']:
    for size in [4, 8, 16]:
        for pool in [0, 5, 8]:
            p = lambda d, n: d / f'priority.{card}.{size}.{pool}.{n}'
            same = all(rows(Path(str(p(before, n)) + '.jsonl'))[-1].get('offers_digest') == rows(Path(str(p(after, n)) + '.jsonl'))[-1].get('offers_digest') for n in [64, 512])
            per = lambda d: (instr(Path(str(p(d, 512)) + '.time')) - instr(Path(str(p(d, 64)) + '.time'))) / 448
            bp, ap = per(before), per(after)
            print(f'priority {card} N={size} pool={pool}: offers {"same" if same else "DIFF"}  {bp:,.0f} -> {ap:,.0f} ({(ap-bp)/bp:+.1%})')
            bad += not same
for name in ['candidate.steps', 'candidate.search']:
    m, a = rows(main / f'{name}.jsonl'), rows(after / f'{name}.jsonl')
    same = [strip(x) for x in m] == [strip(x) for x in a]
    mi, ai = instr(main / f'{name}.time'), instr(after / f'{name}.time')
    print(f'main vs after {name}: behavior {"same" if same else "DIFF"}  {mi:,} -> {ai:,} ({(ai-mi)/mi:+.3%})')
for f in ['cloud.states.jsonl', 'cloud.allocations.jsonl']:
    b, a = rows(before / f), rows(after / f)
    diffs = [(i, keys) for i, (x, y) in enumerate(zip(b, a)) if (keys := sorted(k for k in set(x) | set(y) if k != 'ms' and x.get(k) != y.get(k)))]
    print(f'{f}: {len(b)} vs {len(a)} rows, {len(diffs)} differ')
    for i, keys in diffs:
        print('  row', i, keys, {k: (b[i].get(k), a[i].get(k)) for k in keys if k != 'work'})
sys.exit(1 if bad else 0)
