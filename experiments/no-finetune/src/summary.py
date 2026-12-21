import json,csv,struct,hashlib,sys,itertools
import numpy as np
from pathlib import Path
R=Path('results')
sh=json.load(open(R/'shapes.json'))
cfg=json.load(open('config.json'))
test=np.load('data/y.npy')[384:]
manifest=list(csv.DictReader(open('data/manifest.csv')))
assert len(set(x['sha256'] for x in manifest))==len(manifest)==1384
assert [int(x['label']) for x in manifest if x['split']=='test']==test.tolist()
def evaluate(name):
 z=np.load(R/(name+'.logits.npy'))
 assert z.shape==(1000,1000) and np.isfinite(z).all()
 pred=z.argmax(axis=1)
 top5=np.any(np.argsort(z)[:,-5:]==test[:,None],axis=1)
 with open(R/(name+'.pred.csv'),'w') as f:
  w=csv.writer(f);w.writerow(['shard_row','true','predicted','top1_correct','top5_correct'])
  w.writerows((row['shard_row'],y,p,int(y==p),int(t)) for row,y,p,t in zip(manifest[384:],test,pred,top5))
 return (int((pred==test).sum()),int(top5.sum()),pred==test)
def loadr(n):
 return json.load(open(R/(n+'.ranks.json'))) if n!='original' else dict.fromkeys(sh,0)
def cost(name,e):
 ranks=loadr(name);total=0;ops=0
 rows=list(csv.DictReader(open(R/'counts'/f'{name}_eta{e}.csv')))
 idx=0
 for layer,(b,k,n) in sh.items():
  r=ranks[layer]
  assert 0<=r<=min(k,n)
  if name.startswith('VALOR') and r:
   assert r*((k+e-1)//e)+n*((r+e-1)//e)<n*((k+e-1)//e)
  for a,w in ([(k,r),(r,n)] if r else [(k,n)]):
   entry=json.load(open(R/'spike'/f'{e}_{a}_32.json'))
   vl,inst,dot,remaining,last=struct.unpack('<QQf4xQQ',bytes.fromhex(entry['raw']))
   assert (vl,dot,remaining,last)==(e,.75*a,0,a%e or e)
   assert inst%32==0
   row=rows[idx];idx+=1
   v=inst//32*b*w
   assert int(row['weighted_instructions'])==v and int(row['flops'])==2*b*a*w
   assert row['layer']==layer
   total+=v;ops+=2*b*a*w
 assert idx==len(rows)
 return ops,total
def write(path,items):
 with open(path,'w') as f:
  w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
raw=[];base=[];methods=['SVD','ALDS-1g','BSR-beam','LCNN-C','VALOR']
correct,t5,orig=evaluate('original')
for e in sorted(cfg['eta']):
 lm=min(e//4,8);vl=32*e//lm
 fo,io=cost('original',e)
 base.append(dict(eta=e,VLEN=vl,LMUL=lm,correct=correct,top5=t5,flops=fo,dot_instructions=io))
 for method in methods:
  name=method+'-'+str(e) if method=='VALOR' else method
  hit,t,ok=evaluate(name)
  f,i=cost(name,e)
  assert f<=(1-cfg['min_mac_saving'])*fo
  ranks=loadr(name)
  row=dict(eta=e,VLEN=vl,LMUL=lm,SEW=32,model='ResNet-50',method=method,seed=cfg['seed'],n=1000,original_correct=correct,correct=hit,top1_pct=hit/10,original_top1_pct=correct/10,top5_pct=t/10,accuracy_loss_pp=(correct-hit)/10,original_flops=fo,flops=f,flop_reduction_pct=round(100*(1-f/fo),6),original_instructions=io,instructions=i,instruction_reduction_pct=round(100*(1-i/io),6),scope='Spike FP32 dot minstret x Conv/Gemm output count',decomposed=sum(r>0 for r in ranks.values()),lost=int((orig&~ok).sum()),gained=int((~orig&ok).sum()),artifact=name)
  raw.append(row)
assert len(raw)==35
write(R/'per_eta.csv',raw);write(R/'original.csv',base)
avg=[]
for m in methods:
 rr=[r for r in raw if r['method']==m]
 avg.append(dict(method=m,unique_ranks=len({tuple(loadr(r['artifact']).values()) for r in rr}),**{k:round(float(np.mean([r[k] for r in rr])),4) for k in ['top1_pct','accuracy_loss_pp','flop_reduction_pct','instruction_reduction_pct']}))
write(R/'mean.csv',avg)
print(*avg,sep='\n')
for r in raw:
 if r['method']=='VALOR':print(*(r[k] for k in ['eta','top1_pct','flop_reduction_pct','instruction_reduction_pct','decomposed']))
print('35 rows checked against binary counters and predictions')
