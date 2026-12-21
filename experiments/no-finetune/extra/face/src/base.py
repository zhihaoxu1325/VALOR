from pathlib import Path
import os,numpy as np,torch,torchvision as tv,json,hashlib,time
from torch import nn
C=Path(os.environ['CACHE_ROOT'])/'face'
torch.set_num_threads(4)
torch.manual_seed(855)
from arc import Arc
def model():return Arc().eval()
def layers(m):
 return [(n,l) for n,l in m.named_modules() if isinstance(l,(nn.Conv2d,nn.Linear))]
def data():
 return np.load('data/x.npy',mmap_mode='c'),np.load('data/y.npy')
def export(m,path):
 torch.onnx.export(m,torch.zeros(1,3,112,112),str(path),opset_version=17,input_names=['images'],output_names=['logits'],dynamic_axes={'images':{0:'B'},'logits':{0:'B'}},dynamo=False)
def session(path):
 import onnxruntime as ort
 opt=ort.SessionOptions();opt.intra_op_num_threads=4;opt.inter_op_num_threads=1
 return ort.InferenceSession(str(path),sess_options=opt,providers=['CPUExecutionProvider'])
def predict(s,x):
 return np.concatenate([s.run(None,{'images':x[i:i+8]})[0] for i in range(0,len(x),8)])
def cosine(v):
 return nn.functional.cosine_similarity(v[::2],v[1::2])
def crit(c,y):
 return nn.functional.binary_cross_entropy_with_logits(10*(c-.3),torch.as_tensor(y,dtype=torch.float32))
def objective(m,x,y,i):return crit(cosine(m(torch.from_numpy(x[i*2:i*2+2]))),y[i:i+1])
def selection(m):
 x,y=data()
 v=torch.cat([m(torch.from_numpy(x[i:i+8])) for i in range(64,128,8)])
 c=cosine(v)
 return float(crit(c,y[32:64])),int(np.sum((c.numpy()>.3)==y[32:64]))
def assess(name,m):
 x,y=data();path='models/'+name+'.onnx'
 export(m,path);s=session(path)
 with torch.no_grad():v=m(torch.from_numpy(x[64:68])).numpy()
 err=float(abs(v-predict(s,x[64:68])).max());assert err<.003,err
 z=predict(s,x);assert np.isfinite(z).all()
 c=cosine(torch.from_numpy(z)).numpy()
 grid=np.linspace(-1,1,2001)
 acc=((c[:32,None]>grid)==y[:32,None]).mean(0)
 threshold=float(np.median(grid[acc==acc.max()]))
 correct=int(((c[64:]>threshold)==y[64:]).sum())
 np.savez('results/'+name+'.npz',similarities=c,labels=y)
 info=dict(correct=correct,n=1000,metric='verification_pct',score=correct/10,threshold=threshold,err=err)
 json.dump(info,open('results/'+name+'.metrics.json','w'));print(name,info)
if __name__=='__main__':assess('original',model())
