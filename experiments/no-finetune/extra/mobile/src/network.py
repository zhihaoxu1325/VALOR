from base import *
sh=json.load(open('results/shapes.json'))
names=list(sh)
B,K,N=np.array(list(sh.values())).T
mac=B*K*N
total=mac.sum()
unit=B*(N+K)
locked=np.array([n in json.load(open('results/locked.json')) for n in names])
unit[locked]=mac[locked]+1
S=[np.load(C/(n+'.npz'))['s'].astype(float) for n in names]
loss=[np.r_[0,np.maximum(0,1-np.cumsum(s*s)/np.sum(s*s))] for s in S]
def lowrank(r):
 m=model()
 for i,(name,l) in enumerate(layers(m)):
  rank=int(r[i])
  if not rank: continue
  with np.load(C/(name+'.npz')) as f:
   u,s,v=f['u'][:,:rank],f['s'][:rank],f['v'][:rank]
  if isinstance(l,nn.Conv2d):
   a=nn.Conv2d(l.in_channels,rank,l.kernel_size,l.stride,l.padding,bias=False)
   b=nn.Conv2d(rank,l.out_channels,1,bias=l.bias is not None)
   if l.bias is not None:b.bias=l.bias
  else:
   a=nn.Linear(l.in_features,rank,bias=False)
   b=nn.Linear(rank,l.out_features)
   b.bias=l.bias
  a.weight=nn.Parameter(torch.from_numpy(v.copy()).reshape(a.weight.shape))
  b.weight=nn.Parameter(torch.from_numpy(u*s).reshape(b.weight.shape))
  parent,_,attr=name.rpartition('.')
  setattr(m.get_submodule(parent),attr,nn.Sequential(a,b))
 return m.eval()
def save(name,r):
 print(name,1-np.where(r>0,unit*r,mac).sum()/total,flush=True)
 json.dump(dict(zip(names,map(int,r))),open('results/'+name+'.ranks.json','w'),indent=1)
def read(name):
 j=json.load(open('results/'+name+'.ranks.json'))
 return np.array([j[n] for n in names])
def score(r):
 x,y=data()
 with torch.inference_mode():
  m=lowrank(r);z=torch.cat([m(torch.from_numpy(x[i:i+8])) for i in range(256,384,8)])
  return float(nn.functional.cross_entropy(z,torch.tensor(y[256:384]))),int((z.argmax(1).numpy()==y[256:384]).sum())
