from network import *
x,y=data()
with torch.inference_mode():
 v=torch.from_numpy(x[32:36])
 a=model()(v);r=np.where(locked,0,np.minimum(K,N))
 b=lowrank(r)(v)
 print('full rank max diff',float((a-b).abs().max()),'relative',float((a-b).norm()/a.norm()))
 assert (a-b).norm()/a.norm()<.0002
 if Path('models/mobile.pth').exists():
  s=session('models/original.onnx')
  print('reference ORT',np.abs(a.numpy()-predict(s,x[32:36])).max())
  from collections import Counter
  for p in sorted(Path('results').glob('*.ranks.json')):
   name=p.name.split('.')[0];r=read(name);assert (r[locked]==0).all()
   z=np.load('results/'+name+'.logits.npy')
   print(name,Counter(z.argmax(1)).most_common(2),np.ptp(z,axis=0).max(),r[(r>0)].min())
