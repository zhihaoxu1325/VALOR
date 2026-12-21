import json,gzip,re,csv,subprocess
from pathlib import Path
R=Path('results')
D=R/'rvv';D.mkdir(exist_ok=True)
def measured(e,k):
 p=D/f'{e}_{k}.json'
 if p.exists():return json.load(open(p))
 item=json.load(open(R/'spike'/f'{e}_{k}_32.json'))
 cmd=item['cmd']
 res=subprocess.run(cmd[:-1]+['-l','--instructions='+str(item['perdot']+36),cmd[-1]],timeout=10,capture_output=True)
 text=res.stderr.decode()
 # first iteration of 32, including its loop-back jump, with no counter instruction
 part=text.split('>>>>  loop_start')[1].split('>>>>  loop_start')[0]
 body=[l for l in part.splitlines() if '0x000000008' in l][:item['perdot']]
 assert len(body)==item['perdot'] and 'j ' in body[-1],body[-3:]
 code=[l.split(')')[1].strip().split()[0] for l in body]
 vect=[x for x in code if x.startswith('v')]
 assert 'vsetvli' in vect and 'vfredusum.vs' in vect
 with gzip.open(D/f'{e}_{k}.txt.gz','wt') as f:f.write(text)
 out=dict(total=len(body),rvv=len(vect),cfg=vect.count('vsetvli'),trace_cmd=cmd[:-1]+['-l','--instructions='+str(item['perdot']+36),cmd[-1]])
 p.write_text(json.dumps(out));return out
rows=[]
for path in sorted((R/'counts').glob('*.csv')):
 total=rvv=cfg=0
 for row in csv.DictReader(open(path)):
  e=int(row['eta']);k=int(row['K']);n=int(row['dots'])
  v=measured(e,k);assert v['total']==int(row['instructions_per_dot'])
  total+=v['total']*n;rvv+=v['rvv']*n;cfg+=v['cfg']*n
 rows.append([e,row['name'],total,rvv,cfg])
with open(R/'rvv_counts.csv','w') as f:
 w=csv.writer(f);w.writerow(['eta','artifact','all','rvv_including_cfg','vsetvli']);w.writerows(rows)
print(len(rows),'sets',len(list(D.glob('*.json'))),'unique dynamic traces')
