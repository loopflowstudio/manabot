import json
import re
from collections import defaultdict
from pathlib import Path

root = Path(__file__).parent
for bench in ('bench_steps', 'bench_search'):
    behavior = []
    for rev in ('base', 'head'):
        rows = [json.loads(line) for line in (root / f'{rev}.{bench}.jsonl').read_text().splitlines()]
        summary = [{key: value for key, value in row.items()
                    if key in ('seed','games','steps','capped','simulations','cap_hits','action_counts','score_digest_blake3','digest')}
                   for row in rows if 'digest' in row]
        behavior.append(summary)
    counts = [int(re.search(r'(\d+)\s+instructions retired',(root / f'{rev}.{bench}.time').read_text())[1]) for rev in ('base','head')]
    print(bench,counts, f'{100*(counts[1]/counts[0]-1):+.3f}%', 'matching behavior:', behavior[0] == behavior[1])
for file in sorted((root/'states').glob('*.jsonl')):
    sets = defaultdict(dict)
    for line in file.read_text().splitlines():
        row = json.loads(line)
        if 'size' in row:
            sets[row['checkpoint'],row['layer']][row['size']] = row
    print(file.stem)
    for (checkpoint,layer), values in sets.items():
        if set(values) != {4,8,16}:
            print('  incomplete', checkpoint, layer, sorted(values))
            continue
        rows = [values[n] for n in [4,8,16]]
        work = {k:[r['work'][k] for r in rows] for k in ('calls','comparisons','trigger_sources','triggers_found','allocated_bytes') if k in rows[-1]['work']}
        notable = {k:c for k,c in work.items() if c[-1] > 4*c[0] and c[-1]>2*c[1]}
        times = [round(r['ms'],5) for r in rows]
        if notable or layer.startswith('step:') or (times[-1]>4*times[0] and times[-1]>2*times[1]):
            print(' ',checkpoint,layer,times,notable)
