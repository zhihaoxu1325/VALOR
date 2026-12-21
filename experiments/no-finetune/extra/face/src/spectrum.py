from base import *
m=model()
shapes={}
json.dump([n for n,l in layers(m) if getattr(l,'groups',1)>1 or getattr(l,'lock',False)],open('results/locked.json','w'))
handles=[]
for name,l in layers(m):
 def hook(l,x,y,name=name):
  shapes[name]=[int(y.numel()//y.shape[1]),l.weight[0].numel(),l.weight.shape[0]]
 handles.append(l.register_forward_hook(hook))
with torch.no_grad():m(torch.zeros(1,3,112,112))
for h in handles:h.remove()
json.dump(shapes,open('results/shapes.json','w'))
for name,l in layers(m):
 w=l.weight.detach().flatten(1)
 u,s,v=torch.linalg.svd(w,full_matrices=False)
 error=(w-(u*s)@v).norm()/w.norm()
 assert error<1e-4
 np.savez(C/(name+'.npz'),u=u.numpy(),s=s.numpy(),v=v.numpy())
 print(name,shapes[name],float(error))
