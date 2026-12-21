from sp import measure
from pathlib import Path
import csv,json,os,sys,time
sh=json.load(open('results/shapes.json'))
et=json.load(open('config.json'))['eta']
def get(k,e):
 p=Path(f'results/spike/{e}_{k}_32.json')
 if not p.exists():measure(k,e)
 v=json.load(open(p));assert v['K']==k and v['vl']==e and v['dot']==k*.75
 return v['perdot']
def run(name,e):
 ranks=json.load(open(f'results/{name}.ranks.json')) if name!='original' else dict.fromkeys(sh,0)
 out=[]
 for layer,(b,k,n) in sh.items():
  r=ranks[layer]
  for part,m,d in ([(1,k,r),(2,r,n)] if r else [(0,k,n)]):
   cnt=get(m,e)
   out.append([e,name,layer,part,b,m,d,b*d,cnt,b*d*cnt,2*b*m*d])
 dest=Path(f'results/counts/{name}_eta{e}.csv')
 with open(dest,'w') as f:
  w=csv.writer(f);w.writerow('eta,name,layer,part,B,K,N,dots,instructions_per_dot,weighted_instructions,flops'.split(','));w.writerows(out)
 print(name,e,sum(v[-2] for v in out),sum(v[-1] for v in out),flush=True)
if __name__=='__main__':
 Path('results/counts').mkdir(exist_ok=True)
 todo=[(n,e) for e in et for n in ['original',f'VALOR-{e}','SVD','ALDS-1g','BSR-beam','LCNN-C']]
 for t in range(3200):
  for n,e in todo.copy():
   if n=='original' or Path(f'results/{n}.ranks.json').exists():
    run(n,e);todo.remove((n,e))
  if not todo:break
  time.sleep(3)
 assert not todo,todo
