from network import *
import csv
x,y=data()
rows=[]
for e in [4,16,32,128,256]:
 r=read(f'VALOR-{e}')
 for mode in ['as_selected','keep_last_two','keep_rank_lt_16','original']:
  p=r.copy()
  if mode=='keep_last_two':p[-3:]=0
  if mode=='keep_rank_lt_16':p[p<16]=0
  if mode=='original':p[:]=0
  with torch.no_grad():
   m=lowrank(p)
   z=torch.cat([m(torch.from_numpy(x[k:k+8])) for k in range(256,384,8)]).numpy()
  q=z.argmax(1)
  row=[e,mode,float(100*(1-np.where(p,p*unit,mac).sum()/total)),int((q==y[256:384]).sum()),len(set(q)),float(np.ptp(z,axis=0).max())]
  print(row);rows.append(row)
with open('results/diagnostic.csv','w') as f:
 w=csv.writer(f);w.writerow(['eta','intervention','flop_reduction_pct','correct_128','classes_predicted','max_logit_range']);w.writerows(rows)
