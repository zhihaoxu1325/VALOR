from network import *
cfg=json.load(open('config.json'));target=cfg['min_mac_saving']
def bisect(fn):
 lo,hi=0.,1.
 for _ in range(60):
  t=(lo+hi)/2;r=fn(t)
  if np.where(r,unit*r,mac).sum()<=total*(1-target):hi=t
  else:lo=t
 return fn(hi)
def spectral(t):
 r=np.array([max(1,int((s>t*s[0]).sum())) for s in S])
 return np.where(r*unit<mac,r,0)
def lag(t):
 r=np.array([max(1,int(((s*s)>t*u).sum())) for u,s in zip(unit,S)])
 return np.where([loss[i][k]*np.sum(s*s)+t*unit[i]*k<t*mac[i] for i,(k,s) in enumerate(zip(r,S))],r,0)
if __name__=='__main__':
 save('SVD',np.where(locked,0,np.maximum(1,np.floor((1-target*total/mac[~locked].sum())*mac/unit).astype(int))))
 save('ALDS-1g',bisect(spectral))
 save('LCNN-C',bisect(lag))
 for name in ['SVD','ALDS-1g','LCNN-C']:
  if not Path('results/'+name+'.metrics.json').exists():assess(name,lowrank(read(name)))
