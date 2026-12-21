from network import *
import sys
cfg=json.load(open('config.json'))
target=cfg['min_mac_saving']
def options(i,eta):
 k,n=K[i],N[i]
 u=np.arange(1,min(k,n)+1)
 if eta:
  full=(k+eta-1)//eta
  u=u[u*full+n*((u+eta-1)//eta)<n*full]
 u=u[unit[i]*u<mac[i]]
 return np.r_[0,u]
def select(pool,name):
 cand=[]
 for proxy,r in pool:
  ce,correct=score(r)
  cand.append((ce,correct,proxy,r))
  print(name,'selection CE/correct/proxy',ce,correct,proxy)
 json.dump([[ce,c,float(s),r.tolist()] for ce,c,s,r in cand],open('results/'+name+'.selection.json','w'))
 best=min(cand,key=lambda p:p[0])[3]
 save(name,best)
 return best
def beam():
 # width-limited joint beam, bucketed by saved MACs
 beam=[(0,0,[])]
 for i in range(len(names)):
  opts=options(i,0)
  if len(opts)>1:opts=np.unique(np.r_[0,opts[np.linspace(1,len(opts)-1,18).astype(int)]])
  buckets={}
  for prev,saved,r in beam:
   for j in opts:
    val=saved+((mac[i]-unit[i]*j)/total if j else 0)
    if val>target+.03:continue
    key=int(val*250)
    buckets.setdefault(key,[]).append((prev+loss[i][j],val,r+[int(j)]))
  beam=[q for v in buckets.values() for q in sorted(v,key=lambda z:z[0])[:cfg['BSR']['beam']]]
  print('beam',i,len(beam))
 best=sorted((p,v,r) for p,v,r in beam if v>=target)[:cfg['BSR']['shortlist']]
 return [(p,np.array(r)) for p,_,r in best]
def search(eta):
 rng=np.random.default_rng(855)
 opts=[options(i,eta) for i in range(len(K))]
 json.dump([o.tolist() for o in opts],open(f'results/options{eta}.json','w'))
 # Restrict proposals to individually FLOP-saving options in this pilot.
 errs=[loss[i][o] for i,o in enumerate(opts)]
 gains=[np.where(o,mac[i]-unit[i]*o,0)/total for i,o in enumerate(opts)]
 def proposal(z):
  weights=np.exp(z)
  lo,hi=0.,5000.
  for _ in range(20):
   lam=(lo+hi)/2
   ids=[np.argmin(e*w-lam*g) for e,g,w in zip(errs,gains,weights)]
   if sum(g[j] for g,j in zip(gains,ids))>=target:hi=lam
   else:lo=lam
  ids=[np.argmin(e*w-hi*g) for e,g,w in zip(errs,gains,weights)]
  r=np.array([o[j] for o,j in zip(opts,ids)])
  assert sum(g[j] for g,j in zip(gains,ids))>=target
  return r,np.array([e[j] for e,j in zip(errs,ids)])
 grams=np.load('results/fisher.npz')['grams'].reshape(len(K),256,256)
 matrices=[]
 for n in [16,64,256]:
  g=grams[:,:n,:n].reshape(len(K),-1); h=np.sqrt(np.maximum(np.einsum('ik,jk->ij',g,g),0))
  a=np.clip(h/np.maximum(1e-40,np.sqrt(np.outer(h.diagonal(),h.diagonal()))),0,1)
  assert np.isfinite(a).all()
  matrices.append(np.triu(a,1))
 pool=[]; history=[]
 # BOHB-style: successive halving brackets plus independent Gaussian KDE likelihood ratios
 def sample():
  if len(history)<24 or rng.random()<.30:return rng.normal(0,.65,len(K))
  hist=sorted(history,key=lambda t:t[0]);values=np.array([x for _,x in hist])
  m=max(5,len(hist)//5);good,bad=values[:m],values[m:]
  choices=good[rng.integers(m,size=24)]+rng.normal(0,.25,(24,len(K)))
  def logkde(a):
   h=np.maximum(.18,a.std(0)*.65)
   return np.log(np.exp(-.5*((choices[:,None,:]-a[None,:,:])/h)**2).mean(1)/h+1e-50).sum(1)
  return choices[np.argmax(logkde(good)-logkde(bad))]
 with open(f'logs/search{eta}.jsonl','w') as f:
  for br in range(6):
   trials=[]
   for j in range(64):
    z=sample() if br+j else np.zeros(len(K))
    r,e=proposal(z);trials.append((z,r,e))
   for stage in range(br%3,3):
    ranked=[]
    for z,r,e in trials:
     score=float(e.sum()+np.einsum('i,ij,j->',e,matrices[stage],e))
     ranked.append((score,z,r,e))
     f.write(json.dumps([br,stage,score,r.tolist()])+'\n')
     if stage==2:pool.append((score,r))
    ranked.sort(key=lambda x:x[0])
    if stage==2:history.extend((p,z) for p,z,r,e in ranked)
    trials=[(z,r,e) for p,z,r,e in ranked[:len(ranked)//4]]
  print('search',eta,len(pool))
 unique={}
 for p,r in sorted(pool,key=lambda t:t[0]):unique.setdefault(tuple(r),(p,r))
 return list(unique.values())[:cfg['VALOR']['shortlist']]
if __name__=='__main__':
 jobs=cfg['eta'] if sys.argv[1]=='valor' else [0]
 for e in jobs:
  name='VALOR-'+str(e) if e else 'BSR-beam'
  if Path('results/'+name+'.logits.npy').exists():continue
  r=select(search(e) if e else beam(),name)
  assess(name,lowrank(r))
