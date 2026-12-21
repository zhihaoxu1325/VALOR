from base import *
import tarfile,cv2,csv
torch.set_num_threads(2)
groups=[[],[]];rng=np.random.default_rng(855)
for k in range(3):
 with tarfile.open(C.parent/f'downloads/lfw{k}.tar') as t:
  ms=t.getmembers()
  for i in range(0,len(ms),4):
   label=int(t.extractfile(ms[i]).read())
   assert (ms[i].name.startswith('genuine'))==bool(label)
   imgs=[t.extractfile(ms[i+j]).read() for j in [1,2]]
   groups[label].append((ms[i].name,imgs))
pairs=[];seen=set()
for lab in [0,1]:
 a=0
 for j in rng.permutation(len(groups[lab])):
  n,imgs=groups[lab][j];hs=[hashlib.sha256(b).hexdigest() for b in imgs]
  if set(hs)&seen or len(set(hs))<2:continue
  seen.update(hs);pairs.append((a,lab,n,imgs,hs));a+=1
  if a==532:break
 assert a==532
pairs.sort()
x=np.lib.format.open_memmap('data/x.npy',mode='w+',shape=(2128,3,112,112),dtype='f')
with open('data/manifest.csv','w') as f:
 w=csv.writer(f);w.writerow(['index','split','key','label','left','right'])
 for i,(_,lab,n,imgs,hs) in enumerate(pairs):
  w.writerow([i,'cal' if i<32 else 'select' if i<64 else 'test',n,lab,*hs])
  for j,b in enumerate(imgs):x[2*i+j]=(cv2.imdecode(np.frombuffer(b,np.uint8),1)[:,:,::-1].transpose(2,0,1).astype('f')-127.5)/127.5
np.save('data/y.npy',[p[1] for p in pairs])
s=session('models/arc.onnx')
v=s.run(None,{s.get_inputs()[0].name:x[:8]})[0]
with torch.no_grad():o=model()(torch.from_numpy(x[:8])).numpy()
print('source check',abs(o-v).max());assert np.max(abs(o-v))<.002
