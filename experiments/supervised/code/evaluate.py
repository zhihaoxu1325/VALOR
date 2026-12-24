"""Final-checkpoint evaluation using the original small test splits. Never used during training."""
import os,sys,time,gc,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from model import base_model,make_start,models,groups,check_forward,readj,writej,sha
from train import configure,P
from samples_io import valdata,normalize

# PyTorch 2.0 must allow loading new BN buffers between seeds.
@torch.no_grad()
def score(k,a,val,dst,device):
 a.eval().to(device)
 x,y=val
 pred=[]
 bs=16 if k=='yolo' else 32
 if k=='yolo':
  from coco_eval import decode,evaluate
 start=64 if k=='yolo' else 0
 for j in range(start,len(x),bs):
  z=a(normalize(x[j:j+bs],k,device)).cpu()
  assert torch.isfinite(z).all()
  if k=='yolo':
   for q,idx in zip(z,y[j:j+bs]):pred.extend(decode(q,int(idx)))
  elif k=='arc':
   pred.append(F.cosine_similarity(z[::2],z[1::2]).numpy())
  else:pred.append(z.numpy())
 if k=='yolo':
  file=dst/'predictions.coco.json'
  file.write_text(json.dumps(pred,separators=(',',':'),allow_nan=False))
  ap,ap50=evaluate(pred,y[64:])
  assert len(y[64:])==500
  info=dict(metric="AP_50_95",score=ap,ap50=ap50,n=500,detections=len(pred))
 elif k=='arc':
  vals=np.concatenate(pred)
  grid=np.linspace(-1,1,2001)
  acc=((vals[:32,None]>grid)==y[:32,None]).mean(0)
  threshold=float(np.median(grid[acc==acc.max()]))
  assert len(vals)==1064
  correct=int(((vals[64:]>threshold)==y[64:]).sum())
  file=dst/'predictions.npz'
  np.savez(file,similarity=vals,labels=y)
  info=dict(metric="verification_pct",n=1000,score=correct/10,correct=correct,threshold=threshold)
 else:
  logits=np.concatenate(pred)
  out=logits.argmax(1)
  assert logits.shape==(1000,1000)
  correct=int((out==y).sum())
  file=dst/'predictions.npz'
  np.savez(file,logits=logits,labels=y)
  info=dict(metric="top1_pct",n=len(y),score=correct/10,correct=correct,unique_classes=len(set(out.tolist())),max_logit_range=float(np.ptp(logits,axis=0).max()))
 info.update(predictions=file.name,predictions_sha256=sha(file),eval_script=sha('code/evaluate.py'))
 return info
def run(k,device):
 base=base_model(k)
 err=check_forward(base,k,k)
 val=valdata(k)
 dst=Path('results')/('original_'+k)
 dst.mkdir(exist_ok=True,parents=True)
 orig=score(k,base,val,dst,device)
 base.cpu()
 writej(dst/'evaluated.json',orig);print(k,'original',orig)
 for g,r in groups.items():
  if r['model']!=models[k]:continue
  a=make_start(k,base,g)
  for seed in P['finetune_seeds']:
   dst=Path('results')/g/str(seed)
   if not (dst/'trained.json').is_file():
    print('INCOMPLETE',k,g,seed);continue
   run=readj(dst/'trained.json')
   assert run['sha256']==sha(dst/'weights.pt') and run['rank_sha256']==r['ranks_sha256']
   if (dst/'evaluated.json').exists():
    old=readj(dst/'evaluated.json')
    if old['sha256']==run['sha256'] and old['eval_script']==sha('code/evaluate.py') and old['predictions_sha256']==sha(dst/old['predictions']):continue
   a.load_state_dict(torch.load(dst/'weights.pt',map_location='cpu',weights_only=True))
   res=score(k,a,val,dst,device)
   res.update(group=g,seed=seed,sha256=run['sha256'],model=models[k],method=r['method'],original=orig['score'],loss_pp=orig['score']-res['score'],etas=r['etas'])
   writej(dst/'evaluated.json',res)
   print(time.ctime(),k,g,seed,res['score'],res['loss_pp'],flush=True)
  del a;gc.collect()
if __name__=="__main__":
 device=sys.argv[1]
 configure(device)
 for k in sys.argv[2:]:run(k,device)

