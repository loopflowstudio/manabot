from pathlib import Path
import json
from statistics import median
import re
from collections import defaultdict

root=Path(__file__).resolve().parent
def rows(path): return [json.loads(line) for line in path.open()]
def metric(path, text):
    return float(re.search(text, path.read_text()).group(1))
def state_key(row):
    return tuple(row[k] for k in ('state','size','checkpoint','layer'))
for name in ['base','probe']:
    f=root/name
    times=[rows(p)[0]['elapsed_s'] for p in (f/'steps.jsonl',f/'steps-2.jsonl',f/'steps-3.jsonl')]
    cpu=[metric(p,r'User time \(seconds\): ([0-9.]+)') for p in (f/'steps.time',f/'steps-2.time',f/'steps-3.time')]
    print(name,'steps',times,'median',median(times),'user CPU',cpu)
    for p in (f/'search.jsonl',f/'search-2.jsonl'):
        if p.exists(): print(name,p.name,rows(p)[-1],[round(x['total_s'],3) for x in rows(p)[:-1]])
    for p in (f/'steps.time',f/'search.time'):
        print(name,p.name,'peak KiB',metric(p,r'Maximum resident set size \(kbytes\): (\d+)'))
    for p in f.glob('*.before'):
        def stat(p): return dict(x.split() for x in p.read_text().splitlines())
        print(name,p.stem,'throttle usec',int(stat(p.with_suffix('.after'))['throttled_usec'])-int(stat(p)['throttled_usec']))
for n in ['states-allocations','states-search']:
    ds=[{state_key(r):r for r in rows(root/arm/f'{n}.jsonl')[:-1]} for arm in ('base','probe')]
    group=defaultdict(lambda:[0]*7)
    changed=0
    for key,r in ds[0].items():
        q=ds[1][key]
        changed+=q['allocations']!=r['allocations']
        v=group[key[:2]]
        for i,k in enumerate(('allocations','allocated_bytes')):
            v[i*2]+=r[k];v[i*2+1]+=q[k]
        v[4]+=r['work']['source_plans']
        v[5]+=q['work']['source_plans']
        v[6]+=1
    print(n,'alloc changed cells',changed,'of',len(ds[0]))
    for key,v in group.items(): print(key,*v)
