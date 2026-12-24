import io,zipfile,hashlib,csv,json
import numpy as np, torch
from pathlib import Path
from PIL import Image
from model import readj,sha,readcsv
from torchvision.transforms import functional as TF

def verified(name):
 p=Path("datasets")/name
 assert sha(p)==readj("config/datafiles.json")[name],name
 return p
def dataset(k,protocol,small=False):
 name=protocol[k]["dataset"]
 arc=k=="arc"
 det=k=="yolo"
 with zipfile.ZipFile(verified(name+'.zip')) as z:
  records=json.loads(z.read("manifest.json"))
  assert len(records)=={"cls":3992,"arc":2048,"det":1024}[name]
  if small:records=records[:8]
  imgs=[]
  for r in records:
   raw=z.read(r['member'])
   assert hashlib.sha256(raw).hexdigest()==r['stored_sha256']
   im=Image.open(io.BytesIO(raw)).convert("RGB")
   imgs.append(np.array(im))
  labels=[r['targets'] if det else r['label'] for r in records]
  size={'cls':256,'arc':112,'det':320}[name]
  x=torch.from_numpy(np.stack(imgs))
  assert list(x.shape[1:])==[size,size,3]
  return x, labels

def valdata(k):
 if k in ('mob','res'):
  rows=readcsv('config/'+k+'_manifest.csv')
  x=[];y=[]
  with zipfile.ZipFile(verified('cls_eval.zip')) as z:
   for i,r in enumerate(rows):
    if r['split']!='test':continue
    raw=z.read(str(i)+'.jpg')
    assert hashlib.sha256(raw).hexdigest()==r['sha256']
    im=Image.open(io.BytesIO(raw)).convert('RGB')
    im=TF.center_crop(TF.resize(im,232),224)
    x.append(np.array(im));y.append(int(r['label']))
  assert len(x)==1000
  return torch.from_numpy(np.stack(x)),np.array(y)
 with np.load(verified(k+'_eval.npz')) as f:
  return torch.from_numpy(f['x']).permute(0,2,3,1),f['y']

def normalize(x,k,device):
 x=x.to(device).permute(0,3,1,2).float()
 if k=='arc':return (x-127.5)/127.5
 x=x/255
 if k=='yolo':return x
 return (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]

def batch(x,y,k,indices,rng,device):
 b=x[torch.as_tensor(indices)]
 targets=[y[j] for j in indices]
 if k in ('res','mob'):
  # Per-example crop offsets. Index on CPU to keep all random draws paired.
  iy=torch.from_numpy(rng.integers(0,33,(len(indices),1,1)))+torch.arange(224)[None,:,None]
  ix=torch.from_numpy(rng.integers(0,33,(len(indices),1,1)))+torch.arange(224)[None,None,:]
  b=b[torch.arange(len(indices))[:,None,None],iy,ix]
 flip=rng.random(len(indices))<.5
 mask=torch.from_numpy(flip)
 b[mask]=b[mask].flip(2)
 if k=='yolo':
  from losses import assign
  targets=assign([[[c,1-x if flipped else x,y,w,h] for c,x,y,w,h in items] for flipped,items in zip(flip,targets)])
 else:targets=torch.tensor(targets,dtype=torch.long,device=device)
 return normalize(b,k,device),targets

