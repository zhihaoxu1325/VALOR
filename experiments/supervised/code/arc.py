from torch import nn
import torch,onnx
class Arc(nn.Module):
 def __init__(self):
  super().__init__()
  g=onnx.load('original/arc.onnx').graph;d={v.name:torch.from_numpy(onnx.numpy_helper.to_array(v).copy()) for v in g.initializer}
  self.ops=nn.ModuleList();self.info=[]
  for node in g.node:
   a={p.name:onnx.helper.get_attribute_value(p) for p in node.attribute};t=node.op_type
   par=[d[n] for n in node.input[1:] if n in d];op=nn.Identity()
   if t in ('Conv','Gemm'):
    w,b=par; n,k=w.shape[:2]
    if t=='Conv':op=nn.Conv2d(k,n,w.shape[2:],tuple(a['strides']),tuple(a['pads'][:2]))
    else:op=nn.Linear(k,n)
    op.weight=nn.Parameter(w);op.bias=nn.Parameter(b)
   elif t=='BatchNormalization':
    op=(nn.BatchNorm2d if node.input[1]!='features.weight' else nn.BatchNorm1d)(len(par[0]),eps=a['epsilon'])
    for p,x in zip([op.weight,op.bias,op.running_mean,op.running_var],par):p.data.copy_(x)
   elif t=='PRelu':
    op=nn.PReLU(par[0].numel());op.weight=nn.Parameter(par[0].flatten())
   elif t=='Flatten':op=nn.Flatten()
   else:assert t=='Add'
   self.ops.append(op);self.info.append((t,list(node.input),node.output[0]))
 def forward(self,x):
  d={'input.1':x}
  for (t,ins,y),op in zip(self.info,self.ops):
   d[y]=d[ins[0]]+d[ins[1]] if t=='Add' else op(d[ins[0]])
  return d[y]
