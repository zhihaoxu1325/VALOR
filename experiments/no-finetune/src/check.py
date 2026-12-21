from baselines import *
assert np.array_equal(bisect(lag),read('LCNN-C'))
f=np.load('results/fisher.npz');g=f['grams'];assert np.isfinite(g).all()
h=np.sqrt(np.maximum(np.einsum('ik,jk->ij',g,g),0))/256
print('Fisher independent reduction',np.max(np.abs(h-f['H'])),h.min(),h.max())
np.testing.assert_allclose(h,f['H'],rtol=1e-6)
G=g.reshape(len(K),256,256)
assert np.allclose(G,G.transpose(0,2,1))
assert np.all(np.diagonal(G,axis1=1,axis2=2)>=0)
print('recomputing independent gradient cross-check')
x,y=data();m=model();grads=[]
for i in [0,17,254]:
 m.zero_grad(set_to_none=True)
 nn.functional.cross_entropy(m(torch.from_numpy(x[i:i+1])),torch.tensor([int(y[i])])).backward()
 grad=[l.weight.grad.detach().numpy().ravel().copy() for n,l in layers(m)]
 for j,other in grads+[(i,grad)]:
  actual=np.array([np.sum(v.astype(float)*w) for v,w in zip(grad,other)])
  scale=(G[:,i,i]*G[:,j,j])**.5
  rel=np.max(abs(actual-G[:,i,j])/np.maximum(scale,1e-30))
  print(i,j,rel)
  assert rel<.0005
 grads.append((i,grad))
with torch.no_grad():
 r=np.minimum(K,N);full=lowrank(r)
 v=torch.from_numpy(x[256:272])
 a=m(v);b=full(v)
 print('full-rank test',float((a-b).abs().max()),int((a.argmax(1)==b.argmax(1)).sum()))
 assert (a-b).abs().max()<.005 and torch.equal(a.argmax(1),b.argmax(1))
 export(full,C/'fullrank.onnx');o=session(C/'fullrank.onnx')
 z=predict(o,x[256:272]);print('full-rank export error',np.abs(a.numpy()-z).max());assert np.max(abs(z-a.numpy()))<.005
print('OK')
