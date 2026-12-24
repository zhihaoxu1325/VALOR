"""Build the frozen rank assignments from the original checkpoints."""
from pathlib import Path
import torch,torchvision,os,sys,json,csv,hashlib,copy
import numpy as np
from torch import nn
from torch.nn import functional as F
from functools import lru_cache
from arc import Arc
from dark import Dark
def readj(p):return json.loads(Path(p).read_text())
def readcsv(p):
 with open(p,encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def writej(p,obj):
 p=Path(p)
 tmp=p.with_suffix(".part")
 tmp.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False))
 tmp.replace(p)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
models={'res':'ResNet-50','mob':'MobileNetV2','arc':'ArcFace','yolo':'YOLOv4'}
bases={'mob':'mobile.pth','res':'resnet50.pth','arc':'arc.onnx','yolo':'yolov4.weights'}
groups={r["group"]:r for r in readcsv("config/training_groups.csv")}
def base_model(k):
 f=Path('original')/bases[k]
 assert sha(f)==readj('config/bases.json')[f.name]
 if k in ('res','mob'):
  a=(torchvision.models.resnet50 if k=='res' else torchvision.models.mobilenet_v2)()
  a.load_state_dict(torch.load(f,map_location='cpu',weights_only=True))
 elif k=='arc':a=Arc()
 else:
  assert sha('original/yolov4.cfg')==readj('config/bases.json')['yolov4.cfg']
  a=Dark()
 return a.eval()
def dense_parts(a):
 return {name:l for name,l in a.named_modules() if isinstance(l,(nn.Conv2d,nn.Linear))}
def check_forward(a,k,g):
 x=torch.from_numpy(np.load('checks/'+k+'.npy'))
 with torch.no_grad():z=a.eval()(x).numpy()
 if k=='yolo':z=z.reshape(-1)[np.load('checks/yolo_index.npy')]
 orig=np.load('checks/'+g+'_ref.npy')
 err=float(np.max(np.abs(z-orig)))
 assert np.isfinite(z).all() and np.allclose(z,orig,atol=.005,rtol=.0001),(g,err,float(np.abs(orig).max()))
 return err
def make_start(k,orig,g):
 h=groups[g]
 assert h['model']==models[k] and sha('config/'+g+'.json')==h['ranks_sha256']
 a=copy.deepcopy(orig)
 ranks=readj('config/'+g+'.json')
 parts=dense_parts(a)
 assert list(ranks)==list(parts)
 cache=Path(os.environ.get('FTCACHE','cache'))/'svd'/k
 cache.mkdir(exist_ok=True,parents=True)
 for name,layer in parts.items():
  r=ranks[name]
  if r==0:continue
  assert getattr(layer,'groups',1)==1
  fp=cache/(name+'.pt')
  if not fp.exists():
   w=layer.weight.detach().flatten(1)
   u,s,v=torch.linalg.svd(w,full_matrices=False)
   assert float((w-(u*s)@v).norm()/w.norm())<1e-4
   tmp=fp.with_suffix('.'+str(os.getpid())+'.part')
   torch.save((u,s,v),tmp);tmp.replace(fp)
  u,s,v=torch.load(fp,map_location='cpu',weights_only=True)
  if isinstance(layer,nn.Conv2d):
   x=nn.Conv2d(layer.in_channels,r,layer.kernel_size,layer.stride,layer.padding,bias=False)
   y=nn.Conv2d(r,layer.out_channels,1,bias=layer.bias is not None)
  else:
   x=nn.Linear(layer.in_features,r,bias=False)
   y=nn.Linear(r,layer.out_features,bias=layer.bias is not None)
  with torch.no_grad():
   x.weight.copy_(v[:r].reshape_as(x.weight))
   y.weight.copy_((u[:,:r]*s[:r]).reshape_as(y.weight))
   if layer.bias is not None:y.bias.copy_(layer.bias)
  parent,_,attr=name.rpartition('.')
  setattr(a.get_submodule(parent),attr,nn.Sequential(x,y))
 return a.eval()
if __name__=='__main__':
 torch.set_num_threads(3)
 for k in sys.argv[1:]:
  o=base_model(k)
  print(k,check_forward(o,k,k),flush=True)
  for g,row in groups.items():
   if row['model']==models[k]:
    m=make_start(k,o,g);print(k,g,check_forward(m,k,g),flush=True)
    del m

