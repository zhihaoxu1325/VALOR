from pathlib import Path
import os,numpy as np,torch,torchvision as tv,json,hashlib,time
from torch import nn
C=Path(os.environ['CACHE_ROOT'])/'yolo'
torch.set_num_threads(4)
torch.manual_seed(855)
from dark import Dark
def model():return Dark().eval()
def layers(m):
 return [(n,l) for n,l in m.named_modules() if isinstance(l,(nn.Conv2d,nn.Linear))]
def data():
 return np.load('data/x.npy',mmap_mode='c'),np.load('data/y.npy')
def export(m,path):
 torch.onnx.export(m,torch.zeros(1,3,320,320),str(path),opset_version=17,input_names=['images'],output_names=['logits'],dynamic_axes={'images':{0:'B'},'logits':{0:'B'}},dynamo=False)
def session(path):
 import onnxruntime as ort
 opt=ort.SessionOptions();opt.intra_op_num_threads=4;opt.inter_op_num_threads=1
 return ort.InferenceSession(str(path),sess_options=opt,providers=['CPUExecutionProvider'])
def predict(s,x):
 return np.concatenate([s.run(None,{'images':x[i:i+8]})[0] for i in range(0,len(x),8)])
from torchvision.ops import batched_nms
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
doc=json.load(open('data/instances_val2017.json'))
cats=sorted(c['id'] for c in doc['categories']);sizes={r['id']:(r['width'],r['height']) for r in doc['images']}
gain={j:[] for j in sizes}
for a in doc['annotations']:
 if not a['iscrowd']:gain[a['image_id']].append(a)
anchors=np.array([[12,16],[19,36],[40,28],[36,75],[76,55],[72,146],[142,110],[192,243],[459,401]])
def target(j):
 W,H=sizes[j];ii=[];cc=[]
 for a in gain[j]:
  x,y,w,h=a['bbox'];cx=(x+w/2)/W;cy=(y+h/2)/H
  wh=np.array([w/W,h/H])*320; ar=np.minimum(wh,anchors).prod(1)
  b=int(np.argmax(ar/(wh.prod()+anchors.prod(1)-ar)))
  scale=[40,20,10][b//3]
  ii.append([0,4800,6000][b//3]+(b%3)*scale**2+min(int(cy*scale),scale-1)*scale+min(int(cx*scale),scale-1))
  cc.append(cats.index(a['category_id']))
 return ii,cc
def loss(z,j):
 ids,classes=target(j)
 val=nn.functional.softplus(z[:,4]).mean()
 if ids:
  v=z[ids]
  val=val+nn.functional.softplus(-v[:,4]).mean()+nn.functional.cross_entropy(v[:,5:],torch.tensor(classes))
 return val
def objective(m,x,y,i):return loss(m(torch.from_numpy(x[i:i+1]))[0],int(y[i]))
def selection(m):
 x,y=data()
 z=torch.cat([m(torch.from_numpy(x[i:i+4])) for i in range(32,64,4)])
 cost=np.mean([float(loss(o,int(j))) for o,j in zip(z,y[32:64])])
 return float(cost),None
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
 gt=COCO('data/instances_val2017.json');pred=gt.loadRes([r.copy() for r in rows])
 evaluator=COCOeval(gt,pred,'bbox');evaluator.params.imgIds=list(map(int,ids))
 evaluator.evaluate();evaluator.accumulate();evaluator.summarize()
 return tuple(float(s*100) for s in evaluator.stats[:2])
def assess(name,m):
 x,y=data();path='models/'+name+'.onnx'; export(m,path);s=session(path)
 with torch.no_grad():pred=m(torch.from_numpy(x[32:33])).numpy()
 z=predict(s,x[32:33]);err=float(abs(pred-z).max());print('ORT error',err)
 assert np.allclose(pred,z,atol=.005,rtol=1e-4)
 rows=[]
 for i in range(64,len(x),4):
  z=predict(s,x[i:i+4]);assert np.isfinite(z).all()
  for r,j in zip(z,y[i:i+4]):rows.extend(decode(torch.from_numpy(r),j))
  if (i-64)%100==0:print(name,i-64,len(rows))
 json.dump(rows,open('results/'+name+'.coco.json','w'))
 ap,ap50=evaluate(rows,y[64:])
 info=dict(score=ap,ap50=ap50,n=500,metric='COCO_AP_50_95',err=err)
 json.dump(info,open('results/'+name+'.metrics.json','w'));print(name,info)
if __name__=='__main__':assess('original',model())
