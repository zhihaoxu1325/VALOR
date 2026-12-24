import csv,json,math,sys,statistics,io,hashlib
from pathlib import Path
from collections import Counter
def read(path):return list(csv.DictReader(open(path,encoding="utf-8-sig")))
def get(path):return json.loads(path.read_text())
def csvsave(filename,rows):
 with (Path('results')/filename).open('w',newline='') as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def collect(strict=False):
 profiles=read('config/profile_map.csv')
 seeds=get(Path('config/protocol.json'))['finetune_seeds']
 root=Path('results')
 summary=[];per_eta=[];jobs={}
 for group in read('config/training_groups.csv'):
  for seed in seeds:
   g=group['group'];d=root/g/str(seed)
   if not (d/'evaluated.json').exists():continue
   rec=get(d/'evaluated.json')
   run=get(d/'trained.json')
   assert rec['sha256']==run['sha256'] and rec['seed']==seed and rec['group']==g and rec['method']==group['method'] and rec['model']==group['model']
   assert rec['predictions_sha256']==sha(d/rec['predictions'])
   assert run['log_sha256']==sha(d/'loss.jsonl')
   assert run['rank_sha256']==group['ranks_sha256'] and run['environment']['protocol']==sha(Path('config/protocol.json'))
   assert rec['n']>0 and abs(rec['original']-rec['score']-rec['loss_pp'])<1e-8
   assert len((d/'loss.jsonl').read_text().splitlines())==run['steps']
   assert run['steps']=={'ResNet-50':189,'MobileNetV2':189,'ArcFace':96,'YOLOv4':192}[rec['model']]
   jobs[g,seed]=rec
 for row in profiles:
  for s in seeds:
   if (row['group'],s) not in jobs:continue
   v=jobs[row['group'],s]
   assert v['method']==row['method'] and v['model']==row['model'] and row['eta'] in [t.strip() for t in v['etas'].split('|')]
   per_eta.append(dict(model=row['model'],method=row['method'],eta=row['eta'],group=row['group'],seed=s,metric=v['metric'],n=v['n'],original=v['original'],score=v['score'],loss_pp=v['loss_pp'],nofinetune_loss_pp=row["no_ft_loss_pp"],fixed_flop_reduction_pct=row['no_ft_flop_reduction_pct'],fixed_kernel_instruction_reduction_pct=row['no_ft_kernel_instruction_reduction_pct'],fixed_kernel_rvv_reduction_pct=row['no_ft_kernel_rvv_reduction_pct'],checkpoint_sha256=v['sha256']))
 for m,t in dict.fromkeys((r['model'],r['method']) for r in per_eta):
  q=[r for r in per_eta if r['model']==m and r['method']==t]
  if len(q)!=21:continue
  v=[]
  for s in seeds:
   x=[r for r in q if r['seed']==s]
   assert sorted(int(r['eta']) for r in x)==[4,8,16,32,64,128,256]
   v.append(statistics.mean(r['loss_pp'] for r in x))
  r=q[0]
  a=dict(model=m,method=t,metric=r['metric'],n=r['n'],original=r['original'],score=statistics.mean(i['score'] for i in q),mean_loss_pp=statistics.mean(v),sd_across_training_seeds_pp=statistics.stdev(v),unique_groups=len(set(i['group'] for i in q)))
  for s,w in zip(seeds,v):a['loss_pp_seed_'+str(s)]=w
  for col in ['nofinetune_loss_pp','fixed_flop_reduction_pct','fixed_kernel_instruction_reduction_pct','fixed_kernel_rvv_reduction_pct']:a[col]=statistics.mean(float(i[col]) for i in q)
  summary.append(a)
 print('checked',len(jobs),'evaluations',len(per_eta),'mapped rows',len(summary),'complete method-model pairs')
 if strict:assert (len(jobs),len(per_eta),len(summary))==(93,420,20)
 if per_eta:csvsave('profiles_by_seed.csv',per_eta)
 if summary:csvsave('measured_summary.csv',summary)
 for r in summary:print(r['model'],r['method'],round(r['score'],3),round(r['mean_loss_pp'],3),round(r['sd_across_training_seeds_pp'],3))
if __name__=='__main__':collect('--strict' in sys.argv)

