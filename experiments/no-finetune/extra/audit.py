from pathlib import Path
import csv,hashlib,struct,numpy as np,json,sys
D=Path(sys.argv[1]);R=D/'results'
model={'mobile':'MobileNetV2','face':'ArcFace','yolo':'YOLOv4'}[D.name]
names=['SVD','ALDS-1g','BSR-beam','LCNN-C','VALOR']
def rows(p):
 with open(p) as f:return list(csv.DictReader(f))
def dump(p,items):
 with open(p,'w') as f:
  w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
def read(p):return json.loads(p.read_text())
sh=read(R/'shapes.json');lock=read(R/'locked.json')
rv={(int(v['eta']),v['artifact']):v for v in rows(R/'rvv_counts.csv')}
assert len(rv)==42
y=np.load(D/'data/y.npy');manifest=rows(D/'data/manifest.csv')
assert len(manifest)==len(y)
test=[r for r in manifest if r['split']=='test']
if D.name=='face':assert len({i[k] for i in manifest for k in ['left','right']})==len(manifest)*2
else:assert len({i['sha256'] for i in manifest})==len(manifest)
G=np.load(R/'fisher.npz')
g=G['grams'];assert np.isfinite(g).all()
np.testing.assert_allclose(np.sqrt(np.maximum(0,np.einsum('ik,jk->ij',g,g)))/int(np.sqrt(g.shape[1])),G['H'],rtol=1e-5)
def task(n):
 if D.name=='mobile':
  z=np.load(R/(n+'.logits.npy'));assert np.isfinite(z).all()
  pred=z.argmax(1);ok=pred==y[384:]
  dump(R/(n+'.pred.csv'),[dict(row=m['shard_row'],label=m['label'],prediction=int(p),correct=int(c)) for m,p,c in zip(test,pred,ok)])
  return 'top1_pct',ok.sum()/10
 info=read(R/(n+'.metrics.json'))
 if D.name=='face':
  z=np.load(R/(n+'.npz'));c=z['similarities'][64:];assert np.isfinite(c).all()
  pred=(c>info['threshold']).astype(int);ok=pred==y[64:];assert int(ok.sum())==info['correct']
  dump(R/(n+'.pred.csv'),[dict(key=m['key'],label=m['label'],cosine=v,threshold=info['threshold'],prediction=p,correct=int(h)) for m,v,p,h in zip(test,c,pred,ok)])
 if D.name=='yolo':
  det=read(R/(n+'.coco.json'));assert set(row['image_id'] for row in det)<=set(y[64:]) and 0<=info['score']<=100
 return info['metric'],info['score']
def cost(n,e):
 ranks=read(R/(n+'.ranks.json')) if n!='original' else dict.fromkeys(sh,0)
 assert all(ranks[j]==0 for j in lock)
 f=i=v=0
 entries=iter(rows(R/'counts'/f'{n}_eta{e}.csv'))
 for l,(b,k,o) in sh.items():
  r=ranks[l];assert 0<=r<=min(k,o)
  if r and n.startswith('VALOR'):assert r*((k+e-1)//e)+o*((r+e-1)//e)<o*((k+e-1)//e)
  for m,d in ([(k,r),(r,o)] if r else [(k,o)]):
   a=next(entries);assert a['layer']==l and int(a['K'])==m and int(a['dots'])==b*d
   z=read(R/'spike'/f'{e}_{m}_32.json')
   vl,inst,dot,rem,last=struct.unpack('<QQf4xQQ',bytes.fromhex(z['raw']))
   assert (vl,rem,dot,last)==(e,0,.75*m,m%e or e) and inst%32==0
   trace=read(R/'rvv'/f'{e}_{m}.json')
   assert inst//32==trace['total']==int(a['instructions_per_dot'])
   i+=inst//32*b*d;v+=trace['rvv']*b*d;f+=2*b*m*d
 assert next(entries,None)==None and i==int(rv[e,n]['all']) and v==int(rv[e,n]['rvv_including_cfg'])
 return f,i,v
metric,orig=task('original')
output=[];base=[]
for e in [4,8,16,32,64,128,256]:
 fo,io,vo=cost('original',e);lm=min(8,e//4)
 base.append(dict(model=model,eta=e,original_score=orig,flops=fo,total=io,rvv=vo))
 for method in names:
  name=method if method!='VALOR' else f'VALOR-{e}'
  _,score=task(name)
  f,i,v=cost(name,e)
  assert f<=fo*.8
  output.append(dict(model=model,method=method,eta=e,VLEN=e*32//lm,SEW=32,LMUL=lm,n=len(test),metric=metric,original_score=orig,score=score,accuracy_loss_pp=round(orig-score,6),original_flops=fo,flops=f,flop_reduction_pct=round(100*(1-f/fo),6),original_instructions=io,instructions=i,instruction_reduction_pct=round(100*(1-i/io),6),original_rvv=vo,rvv=v,rvv_reduction_pct=round(100*(1-v/vo),6),seed=855,ranks_hash=hashlib.sha256((R/(name+'.ranks.json')).read_bytes()).hexdigest(),scope='Spike FP32 dot x output elements',artifact=name))
dump(R/'per_eta.csv',output);dump(R/'original.csv',base)
for m in names:
 rr=[r for r in output if r['method']==m];print(m,orig,[round(r['score'],3) for r in rr],np.mean([r['instruction_reduction_pct'] for r in rr]))
print('checked',len(output),len(rv),len(test))
