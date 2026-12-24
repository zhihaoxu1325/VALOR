import numpy as np,os,zipfile,json,hashlib,csv
from pathlib import Path
import pyarrow.parquet as pq
root=Path(os.environ['VALOR_HOME'])
v=pq.read_table(Path(os.environ['CACHE_ROOT'])/"downloads/val.parquet").to_pylist()
rows=list(csv.DictReader(open('config/res_manifest.csv')))
assert rows==list(csv.DictReader(open('config/mob_manifest.csv')))
with zipfile.ZipFile('datasets/cls_eval.zip','w') as z:
 for i,row in enumerate(rows):
  r=v[int(row["shard_row"])]
  b=r['image']['bytes']
  assert hashlib.sha256(b).hexdigest()==row['sha256'] and r['label']==int(row['label'])
  z.writestr(str(i)+'.jpg',b)
print("val bytes",os.stat("datasets/cls_eval.zip").st_size)
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,"sha256").hexdigest()
files=sorted(p for p in Path("datasets").glob("*") if p.suffix in [".zip",".npz"])
d={p.name:digest(p) for p in files}
print(d)
Path("config/datafiles.json").write_text(json.dumps(d,indent=2))
