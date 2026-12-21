from base import *
m=model();x,y=data(); ls=layers(m)
D=C/'sample_grads';D.mkdir(exist_ok=True)
t=time.time()
for i in range(256):
 m.zero_grad(set_to_none=True)
 out=m(torch.from_numpy(x[i:i+1]))
 nn.functional.cross_entropy(out,torch.tensor([int(y[i])])).backward()
 with open(D/str(i),'wb') as f:
  for n,l in ls: l.weight.grad.detach().numpy().tofile(f)
 if i%16==15:print('gradients',i+1,time.time()-t)
fs=[open(D/str(i),'rb') for i in range(256)]
grams=[]
for n,l in ls:
 g=np.zeros((256,256),'f')
 left=l.weight.numel()
 while left:
  k=min(131072,left)
  v=np.empty((256,k),'f')
  for f,row in zip(fs,v):assert f.readinto(row)==k*4
  g+=v@v.T;left-=k
 grams.append(g)
 print(n, time.time()-t)
for f in fs: assert not f.read(1);f.close()
G=np.array(grams,dtype='d').reshape(len(ls),-1)
H=np.sqrt(np.maximum(G@G.T,0))/256
A=H/np.maximum(1e-40,np.sqrt(np.outer(H.diagonal(),H.diagonal())))
assert np.isfinite(A).all() and A.max()<1.00001
np.savez('results/fisher.npz',H=H,coupling=np.clip(A,0,1),grams=G)
for i in range(256):(D/str(i)).unlink()
