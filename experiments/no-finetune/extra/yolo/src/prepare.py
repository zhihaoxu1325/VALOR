from base import *
import zipfile,cv2,csv
D=C.parent/'downloads'
with zipfile.ZipFile(D/'annotations_trainval2017.zip') as z:
 doc=json.loads(z.read('annotations/instances_val2017.json'))
json.dump(doc,open('data/instances_val2017.json','w'))
ids=sorted(i['id'] for i in doc['images'])
sub=np.random.default_rng(855).permutation(ids)[:564]
imgs=np.lib.format.open_memmap('data/x.npy',mode='w+',shape=(564,3,320,320),dtype='f')
with zipfile.ZipFile(D/'val2017.zip') as z,open('data/manifest.csv','w') as f:
 w=csv.writer(f);w.writerow(['index','split','id','sha256'])
 for i,j in enumerate(sub):
  raw=z.read('val2017/%012d.jpg'%j)
  im=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
  imgs[i]=cv2.resize(im,(320,320))[:,:,::-1].transpose(2,0,1)/255.
  w.writerow([i,'cal' if i<32 else 'select' if i<64 else 'test',j,hashlib.sha256(raw).hexdigest()])
np.save('data/y.npy',sub)
print('ready')
