"""Independent replay of ranking scores with locked validation data. No fine-tuning."""
import os,time,sys,math,json,csv,hashlib
from pathlib import Path
from collections import Counter
import torch,numpy as np
from scipy.stats import kendalltau,spearmanr
from model import base_model,dense_parts,models,sha,readj,writej
from torch.nn import functional as F
from coco_eval import anchors,cats,sizes,doc
root=Path(os.environ['VALOR_HOME'])
oldcache=Path(os.environ['CACHE_ROOT'])
device=os.environ.get('VALOR_DEVICE', 'mps' if torch.backends.mps.is_available() else 'cpu')
dst=Path('diagnostics')
dst.mkdir(exist_ok=True)
def logcsv(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def sha_rank(r):return hashlib.sha256(np.array(r,dtype='<i8').tobytes()).hexdigest()
def assigned(j):
 W,H=sizes[j];ii=[];cc=[]
 for a in doc['annotations']:
  if a["iscrowd"] or a["image_id"]!=j:continue
  x,y,w,h=a['bbox'];cx=(x+w/2)/W;cy=(y+h/2)/H
  wh=np.array([w/W,h/H])*320
  ar=np.minimum(wh,anchors).prod(1)
  b=int(np.argmax(ar/(wh.prod()+anchors.prod(1)-ar)));d=[40,20,10][b//3]
  ii.append([0,4800,6000][b//3]+(b%3)*d*d+min(int(cy*d),d-1)*d+min(int(cx*d),d-1))
  cc.append(cats.index(a['category_id']))
 return torch.tensor(ii,dtype=torch.long),torch.tensor(cc,dtype=torch.long)
def full_loss(k,z,y):
 if k in ['mob','res']:return float(F.cross_entropy(z,y))
 if k=='arc':return float(F.binary_cross_entropy_with_logits(10*(F.cosine_similarity(z[::2],z[1::2])-.3),y.float()))
 total=[]
 for one,(ids,labels) in zip(z,y):
  v=F.softplus(one[:,4]).mean()
  if len(ids):
   a=one[ids]
   v=v+F.softplus(-a[:,4]).mean()+F.cross_entropy(a[:,5:],labels)
  total.append(float(v))
 return float(np.mean(total))
def timing():
 if device=="mps":torch.mps.synchronize()
 if device.startswith("cuda"):torch.cuda.synchronize()
 return time.monotonic()
@torch.no_grad()
def run(k,only=False):
 d={'res':'','arc':'face','yolo':'yolo','mob':'mobile'}[k]
 folder=root/'extra'/d if d else root
 rr=folder/'results'
 names=list(readj(rr/'shapes.json'))
 options=readj(folder/'config.json')
 n=options['cal']
 gram=np.load(rr/'fisher.npz')['grams'].reshape(len(names),n,n)
 budgets=([16,64,128,256] if n==256 else [4,8,12,16,32])
 stages=[16,64,256] if n==256 else [4,12,32]
 A={}
 for cnt in budgets:
  g=gram[:,:cnt,:cnt].reshape(len(names),-1)
  h=np.sqrt(np.maximum(np.einsum('ik,jk->ij',g,g),0))/cnt
  A[cnt]=np.triu(np.clip(h/np.maximum(1e-40,np.sqrt(np.outer(h.diagonal(),h.diagonal()))),0,1),1)
  if cnt==n:diag=h.diagonal()
 diag=diag/max(1.e-40,diag.mean())
 ss=[];svds={}
 for name in names:
  with np.load(oldcache/d/(name+'.npz')) as a:
   s=a['s'].astype(float)
   ss.append(np.r_[0,np.maximum(0,1-np.cumsum(s*s)/np.sum(s*s))])
 def err(r):return np.array([v[i] for v,i in zip(ss,r)])
 def proxy(e,b):return float(e.sum()+np.einsum('i,ij,j->',e,A[b],e))
 seq=[];pools={};tops={};budget=[]
 for eta in [4,8,16,32,64,128,256]:
  path=folder/'logs'/f'search{eta}.jsonl'
  items=[json.loads(x) for x in path.read_text().splitlines()]
  opts=readj(rr/f'options{eta}.json')
  unique={}
  worst=0.
  for br,stage,score,r in items:
   key=sha_rank(r)
   unique[key]=r
   current=proxy(err(r),stages[stage])
   worst=max(worst,abs(current-score))
  sel=readj(rr/f'VALOR-{eta}.selection.json')
  ranks=list(readj(rr/f'VALOR-{eta}.ranks.json').values())
  assert min(sel,key=lambda a:a[0])[3]==ranks and worst<1e-7,(eta,worst)
  assert len(unique)==options["VALOR"]["trials"]
  budget.append(dict(model=k,eta=eta,config_count=sum(map(len,opts)),mean_options_per_node=np.mean(list(map(len,opts))),nodes=len(opts),unique_proposals=len(unique),proxy_calls=len(items),last_stage_calls=sum(s==2 for _,s,_,_ in items),shortlist_size=len(sel),max_proxy_error=worst,candidate_log_sha256=sha(path),chosen_ranks_sha256=sha_rank(ranks)))
  pool=list(unique.items())
  indices=np.random.default_rng(855).choice(len(pool),100,replace=False)
  pools[eta]=[]
  for i in indices:
   key,r=pool[i]; e=err(r)
   v=dict(eta=eta,proposal_index=int(i),key=key,svd=float(e.sum()),diagonal=float(e@diag))
   for b in budgets:v['coupling_'+str(b)]=proxy(e,b)
   pools[eta].append(v);seq.append((key,r))
  for val,_,_,r in sel:
   tops[sha_rank(r)]=val
   seq.append((sha_rank(r),r))
 logcsv(dst/(k+'_search_replay.csv'),budget)
 unique=dict(seq)
 print(k,"replay ok",len(unique),"unique validation passes",flush=True)
 writej(dst/(k+'_candidates.json'),unique)
 writej(dst/(k+'_planned.json'),pools)
 if only:return
 x=np.load(folder/'data/x.npy',mmap_mode='c')
 y=np.load(folder/'data/y.npy')
 if k=='arc':x=x[64:128];y=torch.tensor(y[32:64])
 elif k=='yolo':x=x[32:64];y=[assigned(int(j)) for j in y[32:64]]
 else:x=x[256:384];y=torch.tensor(y[256:384])
 x=torch.from_numpy(x.copy()).to(device)
 m=base_model(k).to(device).eval()
 layers=dense_parts(m)
 assert list(layers)==names
 orig={name:layer.weight.detach().clone() for name,layer in layers.items()}
 def infer():
  t=timing()
  z=torch.cat([m(batch) for batch in x.split(8 if k=='yolo' else 16)]).cpu()
  assert torch.isfinite(z).all()
  loss=full_loss(k,z,y)
  return loss,timing()-t
 base,_=infer()
 for name in names:
  if not any(r[names.index(name)] for r in unique.values()):continue
  with np.load(oldcache/d/(name+'.npz')) as a:
   svds[name]=tuple(torch.from_numpy(a[q].copy()).to(device) for q in ['u','s','v'])
 outfile=dst/(k+'_losses.jsonl')
 got={}
 if outfile.exists():
  for l in outfile.read_text().splitlines():
   rec=json.loads(l)
   assert rec['script']==sha(__file__)
   got[rec['key']]=rec
 codehash=sha(__file__)
 prev=[0]*len(names)
 # W_r=(U[:,:r]*s[:r])@V[:r] folded back to the original shape for this loss-only calculation.
 with outfile.open("a") as outf:
  for j,(key,r) in enumerate(unique.items()):
   if key in got:continue
   start=timing()
   for name,rank,pr in zip(names,r,prev):
    if rank==pr:continue
    layer=layers[name]
    if rank==0:layer.weight.copy_(orig[name])
    else:
     u,s,v=svds[name]
     w=(u[:,:rank]*s[:rank])@v[:rank,:]
     layer.weight.copy_(w.reshape_as(layer.weight))
   prev=r
   cost,sec=infer()
   rec=dict(key=key,base=base,measured_loss=cost,delta=cost-base,forward_seconds=sec,total_seconds=timing()-start,script=codehash)
   if key in tops:rec["old_factorized_loss"]=tops[key]
   print(json.dumps(rec,allow_nan=False),file=outf,flush=True)
   got[key]=rec
   if j%25==0:print(time.ctime(),k,j+1,len(unique),round(cost,5),round(sec,3),flush=True)
 results=[];corr=[]
 for eta,rows in pools.items():
  vals=[got[row['key']]['delta'] for row in rows]
  for r,t in zip(rows,vals):results.append(dict(r,measured_delta=t))
  for col in list(rows[0])[3:]:
   pred=[row[col] for row in rows]
   corr.append(dict(model=k,eta=eta,proxy=col,n=len(vals),spearman=spearmanr(vals,pred).statistic,kendall=kendalltau(vals,pred).statistic))
 logcsv(dst/(k+'_scored.csv'),results)
 logcsv(dst/(k+'_corr.csv'),corr)
 print(k,'reference loss max delta',max(abs(got[key]['measured_loss']-v) for key,v in tops.items()),'average spearman',np.mean([x['spearman'] for x in corr if x['proxy']=='coupling_'+str(n)]),flush=True)
if __name__=='__main__':
 torch.set_num_threads(3)
 for k in sys.argv[1:]:
  if k in models:
   run(k,'--only' in sys.argv)
   if device=="mps":torch.mps.empty_cache()
