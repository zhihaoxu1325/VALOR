import os, json, csv, io, zipfile, hashlib, sys
from pathlib import Path
from collections import Counter
import numpy as np,pyarrow.parquet as pq
from PIL import Image
import cv2
D=Path(os.environ["FTCACHE"])/'downloads'
C=Path(os.environ["CACHE_ROOT"])/'downloads'
out=Path('datasets')
def read(k):return list(csv.DictReader(open("config/"+k+"_manifest.csv")))
def sha(x):return hashlib.sha256(x).hexdigest()
def dump(name,entries):
 hashes=set()
 with zipfile.ZipFile(out/(name+'.zip'),'w',compression=zipfile.ZIP_STORED) as z:
  data=[]
  for b,row in entries:
   assert row['sha256'] not in hashes
   hashes.add(row['sha256'])
   path=str(len(data))+'.jpg'
   row.update(stored_sha256=sha(b),member=path)
   data.append(row);z.writestr(path,b)
  text=json.dumps(data,separators=(',',':'))
  z.writestr('manifest.json',text)
  (out/(name+'.json')).write_text(text)
 print(name,len(data),len(set(x.get("label") for x in data)),(out/(name+'.zip')).stat().st_size,flush=True)
def encode(im):
 f=io.BytesIO();im.convert('RGB').save(f,'JPEG',quality=90);return f.getvalue()
def cls():
 m=json.load(open("config/synsets.json"))
 forbidden={r['sha256'] for r in read('res')+read('mob')}
 seen=set()
 for i,row in enumerate(pq.read_table(D/'im4.parquet').to_pylist()):
  path=row['image']['path']; b=row['image']['bytes'];h=sha(b)
  assert row['split']=='train' and path[0]=='n' and path.endswith(".JPEG")
  label=m[path.split('_')[0]]
  if h in forbidden or h in seen:print('excluded',path);continue
  seen.add(h)
  im=Image.open(io.BytesIO(b)).convert('RGB')
  from PIL import ImageOps
  im=ImageOps.fit(im,(256,256),method=Image.Resampling.BILINEAR)
  yield encode(im),dict(sha256=h,label=label,key=path,source_index=i)
def arc():
 forbid={r[k] for r in read("arc") for k in ["left","right"]}
 with zipfile.ZipFile(D/'di.zip') as z:
  rng=np.random.default_rng(855)
  for lab,subject in enumerate(rng.permutation(2000)[:256]):
   for ix in rng.permutation(72)[:8]:
    path=f"{subject}/{ix}.png"; b=z.read(path);h=sha(b);assert h not in forbid
    im=Image.open(io.BytesIO(b)).convert("RGB")
    assert im.size==(112,112)
    yield b,dict(label=lab,sha256=h,key=path)
def det():
 forbid={r["sha256"] for r in read("yolo")}
 forbidden_ids={int(r["id"]) for r in read("yolo")}
 allrows=pq.read_table(D/'coco.parquet').to_pylist()
 # Validate input annotations against COCO train2017, including category IDs.
 import re
 chosen=np.random.default_rng(855).permutation(len(allrows))[:1024]
 rows={allrows[i]['image_id']:allrows[i] for i in chosen}
 assert set(rows).isdisjoint(forbidden_ids)
 with zipfile.ZipFile(C/'annotations_trainval2017.zip') as z:
  data=json.loads(z.read('annotations/instances_train2017.json'))
 cats=sorted(r['id'] for r in data['categories'])
 gt={i:[] for i in rows}
 for a in data["annotations"]:
  if a["image_id"] in gt and not a["iscrowd"]:
   gt[a["image_id"]].append(a)
 del data
 seen=set()
 for i in chosen:
  row=allrows[i];j=row['image_id'];b=row["image"]["bytes"];h=sha(b)
  if h in seen or h in forbid:continue
  seen.add(h)
  w,h0=row["width"],row["height"]
  lab=[]
  for a in gt[j]:
   x,y,r,s=a["bbox"]
   if r>0 and s>0:lab.append([cats.index(a["category_id"]),(x+r/2)/w,(y+s/2)/h0,r/w,s/h0])
  im=cv2.imdecode(np.frombuffer(b,np.uint8),1);assert im.shape[:2]==(h0,w)
  im=cv2.resize(im,(320,320))
  yield cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,90])[1].tobytes(),dict(sha256=h,image_id=j,source_index=int(i),targets=lab)
if __name__=='__main__':
 for arg in sys.argv[1:]:dump(arg,dict(cls=cls,arc=arc,det=det)[arg]())

