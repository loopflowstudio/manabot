import runpy
import sys
import subprocess
from pathlib import Path
import time

here=Path(__file__).resolve().parent
action,*args=sys.argv[1:]
sys.argv=['pod.py','query']
s=runpy.run_path(str(here/'pod.py'))
q='query($id:String!){pod(input:{podId:$id}){name runtime{ports{ip publicPort privatePort isIpPublic}}}}'
for attempt in range(9):
    pod=s['gql'](q,{'id':s['state'].read_text()})['pod']
    assert pod['name']=='mtg664-layer-measure'
    ports=(pod.get('runtime') or {}).get('ports') or []
    ssh=next((p for p in ports if p['isIpPublic'] and p['privatePort']==22),None)
    if ssh: break
    if attempt<8: time.sleep(6)
if not ssh: sys.exit('SSH port pending')
target='root@'+ssh['ip']
opts=['-i',str(Path.home()/'.ssh/id_ed25519'),'-o','IdentitiesOnly=yes','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','StrictHostKeyChecking=accept-new','-o','UserKnownHostsFile='+str(here/'known_hosts')]
port=str(ssh['publicPort'])
def remote(cmd):
    subprocess.run(['ssh',*opts,'-p',port,target,cmd],check=True)
if action=='send':
    remote('mkdir -p /workspace/mtg664')
    subprocess.run(['scp',*opts,'-P',port,*[str(here/f) for f in args],target+':/workspace/mtg664/'],check=True)
elif action=='get':
    subprocess.run(['scp','-r',*opts,'-P',port,*[target+':/workspace/mtg664/'+f for f in args],str(here)],check=True)
elif action=='run':
    remote('cd /workspace/mtg664 && '+args[0])
