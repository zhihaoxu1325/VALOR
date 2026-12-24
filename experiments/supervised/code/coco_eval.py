import json,numpy as np,torch
from torchvision.ops import batched_nms
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
doc=json.load(open('config/coco_eval.json'))
cats=sorted(c['id'] for c in doc['categories']);sizes={r['id']:(r['width'],r['height']) for r in doc['images']}
anchors=np.array([[12,16],[19,36],[40,28],[36,75],[76,55],[72,146],[142,110],[192,243],[459,401]])
def decode(z,j):
 W,H=sizes[j];out=[];off=0
 for i,d in enumerate([40,20,10]):
  v=z[off:off+3*d*d];off+=len(v)
  keep=torch.where(v[:,4]>-6.91)[0];v=v[keep]
  conf=v[:,4:5].sigmoid()*v[:,5:].sigmoid()
  a,c=torch.where(conf>.001);s=conf[a,c];v=v[a];k=keep[a]
  grid=torch.stack([k%d,(k//d)%d],1)
  scale=[1.2,1.1,1.05][i]
  center=(v[:,:2].sigmoid()*scale-(scale-1)/2+grid)/d
  anchor=torch.from_numpy(anchors[3*i:3*i+3]).float()[k//(d*d)]
  half=v[:,2:4].clamp(-12,12).exp()*anchor/640
  out.append((torch.cat((center-half,center+half),1).clamp(0,1),s,c))
 box,s,c=[torch.cat(v) for v in zip(*out)]
 idx=s.argsort(descending=True)[:3000];box,s,c=box[idx],s[idx],c[idx]
 ids=batched_nms(box,s,c,.5)[:100]
 rows=[]
 for k in ids.tolist():
  a,b,x,y=box[k].tolist()
  if x>a and y>b:rows.append(dict(image_id=int(j),category_id=cats[int(c[k])],bbox=[a*W,b*H,(x-a)*W,(y-b)*H],score=float(s[k])))
 return rows
def evaluate(rows,ids):
 if not rows:return (0.,0.)
 gt=COCO('config/coco_eval.json');pred=gt.loadRes([r.copy() for r in rows])
 evaluator=COCOeval(gt,pred,'bbox');evaluator.params.imgIds=list(map(int,ids))
 evaluator.evaluate();evaluator.accumulate();evaluator.summarize()
 return tuple(float(s*100) for s in evaluator.stats[:2])
