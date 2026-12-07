from pathlib import Path
import gzip,json,re,statistics
from collections import Counter
from hashlib import sha256

root=Path(__file__).parent/"results"
runs=[(arm,n) for arm,n in [('base',1),('candidate',1),('candidate',2),('base',2)]]
def read(arm,file):
    return [json.loads(l) for l in (root/arm/file).read_text().splitlines()]
def load(arm,n,name):
    return read(arm, f'{name}-{n}.jsonl')
def usage(arm,n,b):
    text=(root/arm/f'{b}-{n}.time').read_text()
    return float(re.search('User time .seconds.: (.*)',text)[1]), re.search('Percent of CPU this job got: (.*)',text)[1]
def payload(rows,omit):
    return [{k:v for k,v in row.items() if k not in omit} for row in rows]
base_steps=load('base',1,'bench_steps')
base_search=load('base',1,'bench_search')
base_states=load('base',1,'states')
for arm,n in runs:
    steps=load(arm,n,'bench_steps')
    search=load(arm,n,'bench_search')
    assert payload(steps,{'elapsed_s','steps_per_s'})==payload(base_steps,{'elapsed_s','steps_per_s'})
    search_time={'samples_s','worst_s','median_s','total_s','worst_overall_s','total_overall_s'}
    assert payload(search,search_time)==payload(base_search,search_time)
    states=load(arm,n,'states')
    assert states[-1]==base_states[-1]
    assert payload(states,{'ms'})==payload(base_states,{'ms'})
    print(arm,n,'steps',steps[0]['steps_per_s'],usage(arm,n,'bench_steps'),'search',search[-1],usage(arm,n,'bench_search'))
print('steps',payload(base_steps,{'elapsed_s','steps_per_s'}))
print('search',[(s['seed'],s['decisions'],s['simulations'],s['cap_hits'],s['score_digest_blake3']) for s in base_search[:-1]])
print('states',base_states[-1],len(base_states)-1)
for i,row in enumerate(base_states[:-1]):
    if (row['checkpoint']=='priority' and row['layer']=='characteristics' or row['layer']=='step:damage'):
        times=[load(arm,n,'states')[i]['ms'] for arm,n in runs]
        print(row['state'],row['size'],row['checkpoint'],row['layer'],row['work']['boards'],times)
for b in ['bench_steps','bench_search']:
    assert payload(read('base',b+'-profile.jsonl'),search_time|{'steps_per_s','elapsed_s'})==payload(read('candidate',b+'-profile.jsonl'),search_time|{'steps_per_s','elapsed_s'})
    for arm in ['base','candidate']:
        c=Counter()
        with gzip.open(root/arm/(b+'.stacks.gz'),'rt') as f:
            for line in f:
                stack,num=line.rstrip().rsplit(' ',1); num=int(num); c['total']+=num
                if '::compute_board' in stack or '::evaluate_board' in stack:
                    c['board']+=num
                    for leaf in ['instruction_range','effects_on','functioning_battlefield_statics','build_seed','take_slot','order_battlefield','next_effects']:
                        if '::'+leaf in stack:c[leaf]+=num
        print(arm,b,c)
budget=json.loads(Path('managym/perf/baseline.json').read_text())
assert base_steps[0]['digest']==budget['bench_steps']['digest']
assert base_steps[0]['steps']==budget['bench_steps']['steps']
for seed in base_search[:-1]:
    assert seed['digest']==budget['bench_search']['seeds'][str(seed['seed'])]['digest']
profile=read('base','curated-search-profile.jsonl')
assert payload(profile,search_time)==payload(base_search,search_time)
with gzip.open(root/'base/curated-search.stacks.gz','rt') as f:
    c=Counter()
    for line in f:
        stack,n=line.rstrip().rsplit(' ',1); n=int(n); c['all']+=n
        for key in ['priority_action_space','compute_board','evaluate_board','Observation>::try_new','trigger_index','instruction_range','effects_on','take_slot','build_seed','functioning_battlefield_statics','order_battlefield']:
            if key in stack:c[key]+=n
        if 'compute_board' in stack or 'evaluate_board' in stack:
            c['board']+=n
            if 'effects_on' in stack:c['board effects_on']+=n
print('curated Search-64 samples',c)
for arm in ['base','candidate']:
    assert payload(read(arm,'steps-instructions.jsonl'),{'steps_per_s','elapsed_s'})==payload(base_steps,{'steps_per_s','elapsed_s'})
    count=re.search(r'I\s+refs:\s+([\d,]+)',(root/arm/'steps.cachegrind').read_text())
    print('cachegrind guest instructions',arm,int(count[1].replace(',','')))
    for path in (root/arm).glob('*.after'):
        before=dict(line.split() for line in path.with_suffix('.before').read_text().splitlines())
        after=dict(line.split() for line in path.read_text().splitlines())
        assert before['nr_throttled']==after['nr_throttled']
for test in ['statics','layers']:
    out=(root/'candidate'/('debug-'+test+'.txt')).read_text()
    summary=re.search(r'test result: ok\. ([1-9]\d*) passed; 0 failed;',out)
    assert summary,out[-500:]
    print('debug',test,summary[1])
counts=read('candidate','source-counts.jsonl')
assert payload(counts[:1],{'elapsed_s','steps_per_s'})==payload(base_steps,{'elapsed_s','steps_per_s'})
print('source counts',counts[1]['layer_metrics'])
scale={arm:[read(arm,f'scaling-{r}.jsonl') for r in range(1,9)] for arm in ['base','candidate']}
reference=scale['base'][0]
for runs_ in scale.values():
    for rows in runs_:
        assert payload(rows,{'ms'})==payload(reference,{'ms'})
alloc={arm:read(arm,'scaling-allocations.jsonl') for arm in ['base','candidate']}
assert payload(alloc['base'],{'allocations','allocated_bytes'})==payload(alloc['candidate'],{'allocations','allocated_bytes'})
assert alloc['base'][-1]==reference[-1]
print('fixed-core scaling median ms; allocations',reference[-1])
for i,row in enumerate(reference[:-1]):
    if (row['checkpoint'],row['layer']) not in [('priority','characteristics'),('damage','step:damage')]: continue
    print(row['state'],row['size'],row['layer'], row['work']['boards'],
          *[(round(statistics.median(run[i]['ms'] for run in scale[arm]),6),
              alloc[arm][i]['allocations']) for arm in ['base','candidate']])
for arm in ['base','candidate']:
    durations,layer_durations=[],[]
    for n in range(1,5):
        steps=read(arm,f'pinned-steps-{n}.jsonl')
        sr=read(arm,f'pinned-layers-{n}.jsonl')
        assert payload(steps,{'steps_per_s','elapsed_s'})==payload(base_steps,{'steps_per_s','elapsed_s'})
        assert payload(sr,search_time)==payload(read('base','bench_search-profile.jsonl'),search_time)
        durations.append(steps[0]['elapsed_s'])
        layer_durations.append(sr[-1]['total_overall_s'])
    print('pinned',arm,'steps',durations,statistics.median(durations),'layer search',layer_durations,statistics.median(layer_durations))
