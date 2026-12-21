import numpy as np
from base import *
n=256 if Path('models/mobile.pth').exists() else 32
G=np.load('results/fisher.npz')['grams'].reshape(-1,n,n)
assert np.isfinite(G).all() and np.allclose(G,G.transpose(0,2,1))
assert np.all(np.diagonal(G,axis1=1,axis2=2)>=0)
m=model();x,y=data()
for i in [0,n//2,n-1]:
 m.zero_grad(set_to_none=True)
 if n==256:l=nn.functional.cross_entropy(m(torch.from_numpy(x[i:i+1])),torch.tensor(y[i:i+1]))
 else:l=objective(m,x,y,i)
 l.backward()
 sq=np.array([np.sum(np.square(layer.weight.grad.detach().numpy(),dtype='d')) for _,layer in layers(m)])
 delta=np.abs(sq-G[:,i,i])/np.maximum(sq,1e-20)
 print(i,delta.max());assert delta.max()<.001
