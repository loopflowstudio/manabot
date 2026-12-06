import json,sys
# usage: addrows.py card hash status test|reason summary  (status tested|needs|out-of-scope)
P='tests/fixtures/oracle_rulings.jsonl'
rows=[json.loads(l) for l in open(P)]
miss={}
for l in open('../.lf/scratch/tla_missing.jsonl'):
    r=json.loads(l); miss[(r['card'],r['ruling_hash'])]=r
card,h,status,extra,summary=sys.argv[1:6]
m=miss[(card,h)]
row={"card":card,"published_at":m["published_at"],"ruling_hash":h,"status":status}
if status=="tested": row["test"]="cards::tla::"+extra
elif status=="needs": row["needs"]=extra.split(",")
else: row["reason"]=extra
row["summary"]=summary
rows=[r for r in rows if (r['card'],r['ruling_hash'])!=(card,h)]+[row]
rows.sort(key=lambda r:(r['card'],r['published_at'],r['ruling_hash']))
open(P,'w').write(''.join(json.dumps(r,separators=(',',':'),ensure_ascii=False)+'\n' for r in rows))
