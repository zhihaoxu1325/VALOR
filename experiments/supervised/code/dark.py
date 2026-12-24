import torch,numpy as np
from torch import nn
class Dark(nn.Module):
 def __init__(self):
  super().__init__()
  blocks=[]
  for line in open('original/yolov4.cfg'):
   s=line.split('#')[0].strip()
   if not s:continue
   if s.startswith('['):blocks.append(dict(type=s[1:-1]))
   elif '=' in s:
    key,val=s.split('=',1);blocks[-1][key.strip()]=val.strip()
  self.cfg=blocks[1:]; self.ops=nn.ModuleList()
  dims=[];d=3
  with open('original/yolov4.weights','rb') as f:
   f.read(20)
   def load(p):p.data.copy_(torch.from_numpy(np.fromfile(f,np.float32,p.numel())).view_as(p))
   for b in self.cfg:
    t=b['type'];mod=nn.Identity()
    if t=='convolutional':
     n,k,s=map(int,[b['filters'],b['size'],b['stride']])
     bn=b.get('batch_normalize')=='1'
     conv=nn.Conv2d(d,n,k,s,k//2,bias=not bn)
     mod=nn.Sequential(conv)
     if bn:
      norm=nn.BatchNorm2d(n,eps=1e-5)
      for p in [norm.bias,norm.weight,norm.running_mean,norm.running_var]:load(p)
      mod.append(norm)
     else:load(conv.bias)
     load(conv.weight);d=n
     act=b['activation']
     if act=='mish':mod.append(nn.Mish())
     if act=='leaky':mod.append(nn.LeakyReLU(.1))
    elif t=='maxpool':
     k=int(b['size']);mod=nn.MaxPool2d(k,1,k//2)
    elif t=='upsample':mod=nn.Upsample(scale_factor=2,mode='nearest')
    elif t=='route':
     b['ids']=[int(j) for j in b['layers'].split(',')];d=sum(dims[j] for j in b['ids'])
    elif t not in ['shortcut','yolo']: raise ValueError(t)
    dims.append(d);self.ops.append(mod)
   assert not f.read(1)
 def forward(self,x):
  prev=[];out=[]
  for b,op in zip(self.cfg,self.ops):
   t=b['type']
   if t=='route':x=torch.cat([prev[j] for j in b['ids']],1)
   elif t=='shortcut':x=x+prev[int(b['from'])]
   elif t=='yolo':out.append(x.view(x.shape[0],3,85,-1).permute(0,1,3,2).reshape(x.shape[0],-1,85))
   else:x=op(x)
   prev.append(x)
  return torch.cat(out,1)
