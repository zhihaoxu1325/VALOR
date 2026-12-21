from pathlib import Path
import os,numpy as np,torch,torchvision as tv,json,hashlib,time
from torch import nn
C=Path(os.environ['CACHE_ROOT'])/'mobile'
torch.set_num_threads(4)
torch.manual_seed(855)
def model():
 m=tv.models.mobilenet_v2()
 m.load_state_dict(torch.load('models/mobile.pth',map_location='cpu',weights_only=True))
 return m.eval()
def layers(m):
 return [(n,l) for n,l in m.named_modules() if isinstance(l,(nn.Conv2d,nn.Linear))]
def data():
 return np.load('data/x.npy',mmap_mode='c'),np.load('data/y.npy')
def prepare():
 import pyarrow.parquet as pq,io,csv
 from PIL import Image
 source=C.parent/'downloads/val.parquet'
 assert hashlib.file_digest(source.open('rb'),'sha256').hexdigest()=='d6c34e2ca504b2aa6bb45bfbd7bfb1ca6abc4b3a17e31dce9bdac10ff8e13f1e'
 rows=pq.read_table(source).to_pylist()
 transform=tv.models.MobileNet_V2_Weights.IMAGENET1K_V2.transforms()
 x=np.lib.format.open_memmap('data/x.npy',mode='w+',dtype='float32',shape=(1384,3,224,224))
 labels=[]; seen=set()
 with open('data/manifest.csv','w') as f:
  w=csv.writer(f);w.writerow(['index','split','shard_row','label','sha256'])
  for j in np.random.default_rng(855).permutation(len(rows)):
   r=rows[j]; b=r['image']['bytes']; h=hashlib.sha256(b).hexdigest()
   if h in seen:continue
   seen.add(h); i=len(labels)
   x[i]=transform(Image.open(io.BytesIO(b)).convert('RGB')).numpy()
   w.writerow([i,'cal' if i<256 else 'select' if i<384 else 'test',j,r['label'],h])
   labels.append(r['label'])
   if len(labels)==1384:break
 assert len(labels)==1384 and min(labels)>=0 and max(labels)<1000
 np.save('data/y.npy',labels);print('test classes',len(set(labels[384:])))
def export(m,path):
 torch.onnx.export(m,torch.zeros(1,3,224,224),str(path),opset_version=17,input_names=['images'],output_names=['logits'],dynamic_axes={'images':{0:'B'},'logits':{0:'B'}},dynamo=False)
def session(path):
 import onnxruntime as ort
 opt=ort.SessionOptions();opt.intra_op_num_threads=4;opt.inter_op_num_threads=1
 return ort.InferenceSession(str(path),sess_options=opt,providers=['CPUExecutionProvider'])
def predict(s,x):
 return np.concatenate([s.run(None,{'images':x[i:i+8]})[0] for i in range(0,len(x),8)])
def assess(name,m):
 x,y=data();path='models/'+name+'.onnx'
 export(m,path);s=session(path)
 with torch.no_grad():
  pred=m(torch.from_numpy(x[256:260])).numpy()
 z=predict(s,x[256:260]); err=float(abs(pred-z).max())
 print('PT ORT max error',err);assert err<.005
 start=time.time();z=predict(s,x[384:]);assert np.isfinite(z).all()
 np.save('results/'+name+'.logits.npy',z)
 print(name,'correct',int((z.argmax(1)==y[384:]).sum()),'time',time.time()-start)
if __name__=='__main__':
 prepare();m=model();assess('original',m)
