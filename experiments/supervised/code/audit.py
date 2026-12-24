"""Independently re-evaluate every saved prediction and audit training jobs."""
from pathlib import Path
import csv,json,hashlib,os,sys,io,gzip,contextlib,zipfile
from collections import Counter
import numpy as np
from collect import read,get,collect,csvsave
from model import sha,writej,groups,models,readj
from coco_eval import evaluate
P=readj('config/protocol.json')
root=Path('results')
def check_score(k,dst,rec):
 fp=dst/rec['predictions']
 assert rec['predictions_sha256']==sha(fp)
 if k in ('res','mob'):
  labels=np.array([int(r['label']) for r in read('config/'+k+'_manifest.csv') if r['split']=='test'])
  with np.load(fp) as z:
   assert np.array_equal(labels,z['labels']) and np.isfinite(z['logits']).all()
   preds=z['logits'].argmax(1)
  acc=(labels==preds).sum()/10
  assert rec['unique_classes']==len(set(preds.tolist()))
 elif k=='arc':
  with np.load(fp) as z:
   labels=z['labels'];sim=z['similarity']
   assert np.isfinite(sim).all()
  assert np.array_equal(labels,np.array([int(r['label']) for r in read('config/arc_manifest.csv')]))
  grid=np.linspace(-1,1,2001)
  count=((sim[:32,None]>grid)==labels[:32,None]).sum(0)
  threshold=float(np.median(grid[count==max(count)]))
  assert threshold==rec["threshold"]
  acc=((sim[64:]>threshold)==labels[64:]).sum()/10
 else:
  ids=[int(r['id']) for r in read('config/yolo_manifest.csv') if r['split']=='test']
  pred=get(fp)
  assert {item['image_id'] for item in pred}<=set(ids)
  with contextlib.redirect_stdout(io.StringIO()):acc,ap50=evaluate(pred,ids)
  assert abs(ap50-rec['ap50'])<1e-8
 assert abs(float(acc)-rec['score'])<1e-8,(dst,acc,rec['score'])
 return float(acc)
def main():
 full='--strict' in sys.argv
 collect(full)
 report=[]
 for k,name in models.items():
  d=root/('original_'+k)
  if not (d/'evaluated.json').exists():
   if full:raise ValueError(k)
   continue
  orig=check_score(k,d,get(d/'evaluated.json'))
  for g,r in groups.items():
   if r['model']!=name:continue
   for s in P['finetune_seeds']:
    p=root/g/str(s)
    if not (p/'evaluated.json').exists():continue
    run=get(p/'trained.json');rec=get(p/'evaluated.json')
    assert run['sha256']==sha(p/'weights.pt')
    assert rec['original']==orig
    sc=check_score(k,p,rec)
    assert run['supervised'] and P['distill']==False
    assert run['delta']>0 and run['seed']==s
    assert sha('config/'+g+'.json')==run['rank_sha256']
    for c,h in run['environment']['code'].items():assert sha('code/'+c+'.py')==h
    assert sha('code/evaluate.py')==rec['eval_script']
    assert run['train_archive']==readj('config/datafiles.json')[P[k]['dataset']+'.zip']
    steps=[json.loads(l) for l in (p/'loss.jsonl').read_text().splitlines()]
    assert [v['step'] for v in steps]==list(range(1,run['steps']+1))
    assert all(np.isfinite(v['loss']) and np.isfinite(v['grad_norm']) for v in steps)
    n={'res':3992,'mob':3992,'arc':2048,'yolo':1024}[k]
    for epoch in range(3):
     perm=np.load(p/f'order{epoch}.npy')
     assert np.array_equal(np.sort(perm),np.arange(n))
     assert sum(v['n'] for v in steps if v['epoch']==epoch+1)==n
     anchor=next(t for t in groups if groups[t]['model']==name)
     assert np.array_equal(perm,np.load(root/anchor/str(s)/f'order{epoch}.npy'))
    report.append(dict(model=name,group=g,method=r['method'],seed=s,n=rec['n'],train_samples=n,train_steps=len(steps),first_loss=steps[0]['loss'],last_loss=steps[-1]['loss'],score=sc,loss_pp=orig-sc,unique_classes=rec.get('unique_classes',''),predictions_sha256=rec['predictions_sha256'],checkpoint_sha256=run['sha256'],reference_max_abs_error=run['initial_reference_max_error']))
    print('audited',g,s,sc,flush=True)
 if full:assert len(report)==93
 if report:csvsave('verified_jobs.csv',report)
 print('verified',len(report),'runs')
if __name__=='__main__':main()

