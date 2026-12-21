from network import *
import csv
with open('results/first_layer_diagnostic.csv','w') as f:
 w=csv.writer(f);w.writerow(['name','conv1_rank','validation_ce','validation_correct','n','mac_reduction_pct'])
 for n in ['VALOR-4','VALOR-32','VALOR-128','VALOR-256']:
  r=read(n)
  for j in ([r[0],0] if r[0] else [0,25]):
   r[0]=j;ce,h=score(r)
   row=[n,j,ce,h,128,100*(1-np.where(r,unit*r,mac).sum()/total)]
   print(row);w.writerow(row)
