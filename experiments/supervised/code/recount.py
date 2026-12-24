import hashlib,os,csv,struct,subprocess,json,gzip
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
def load(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(p):
 with p.open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def save(p,records):
 with p.open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
root=Path(os.environ['VALOR_HOME'])
out=Path('recount')
out.mkdir(exist_ok=True)
tool=Path(os.environ.get('SPIKE', root/'tools/bin/spike'))
paths=dict(zip(["ResNet-50","MobileNetV2","ArcFace","YOLOv4"],[root,root/'extra/mobile',root/'extra/face',root/'extra/yolo']))
profiles=read(Path('config/profile_map.csv'))
needed={};rows=[]
for f in profiles:
 e=int(f['eta'])
 for key in ['counts','original_counts']:
  for l in read(root/f[key]):
   k=int(l['K'])
   needed[(f['model'],e,k)]=paths[f['model']]
def measure(key):
 model,e,k=key
 base=paths[model]
 folder=out/model
 folder.mkdir(exist_ok=True)
 target=folder/f"{e}_{k}.json"
 if target.exists():return load(target)
 lm=min(8,e//4);vlen=32*e//lm
 elf=base/'results/spike'/f'k{k}_m{lm}_n32.elf'
 cmd=[str(tool),'--disable-dtb','--pc=0x80000000','-m32',f'--isa=rv64gcv_zvl{vlen}b',str(elf)]
 b=subprocess.check_output(cmd,timeout=15)
 vl,inst,dot,rem,last=struct.unpack('<QQf4xQQ',b)
 assert vl==e and inst%32==0 and rem==0 and dot==.75*k and last==(k%e or e)
 total=inst//32
 log=subprocess.run(cmd[:-1]+['-l','--instructions='+str(total+36),cmd[-1]],timeout=20,capture_output=True)
 text=log.stderr.decode()
 part=text.split('>>>>  loop_start')[1].split('>>>>  loop_start')[0]
 lines=[l for l in part.splitlines() if '0x000000008' in l][:total]
 assert len(lines)==total and 'j ' in lines[-1]
 codes=[l.split(')')[1].strip().split()[0] for l in lines]
 vec=sum(s.startswith('v') for s in codes);cfg=codes.count('vsetvli')
 assert cfg==(k+e-1)//e and 'vfredusum.vs' in codes
 with gzip.open(target.with_suffix('.trace.gz'),'wb') as f:f.write(log.stderr)
 rec=dict(model=model,eta=e,LMUL=lm,VLEN=vlen,K=k,raw=b.hex(),total=total,rvv=vec,cfg=cfg,elf_sha256=sha(elf))
 orig=load(base/'results/spike'/f"{e}_{k}_32.json")
 v=load(base/'results/rvv'/f"{e}_{k}.json")
 assert rec['raw']==orig['raw'] and (total,vec,cfg)==(v['total'],v['rvv'],v['cfg'])
 target.write_text(json.dumps(rec))
 return rec
print('count',len(needed),'spike',sha(tool),flush=True)
with ThreadPoolExecutor(max_workers=3) as pool:
 measured={}
 for i,rec in enumerate(pool.map(measure,needed)):
  measured[rec['model'],rec['eta'],rec['K']]=rec
  if not i%250:print('completed',i+1,flush=True)
save(out/'dot_counts.csv',list(measured.values()))
def cost(m,e,r):
 bse=paths[m]
 sh=load(bse/'results/shapes.json')
 f=i=v=0
 for name,(b,k,n) in sh.items():
  rank=r.get(name,0)
  for kk,nn in ([(k,rank),(rank,n)] if rank else [(k,n)]):
   item=measured[m,e,kk]
   f+=2*b*kk*nn
   i+=b*nn*item['total'];v+=b*nn*item['rvv']
 return f,i,v
for row in profiles:
 m=row['model'];e=int(row['eta'])
 orig=cost(m,e,{})
 p=Path('config')/(row['group']+'.json')
 assert sha(p)==sha(root/row['ranks'])
 vals=cost(m,e,load(p))
 record=dict(model=m,eta=e,method=row['method'],group=row['group'],rank_sha256=sha(p))
 for i,col in enumerate(['flop','kernel_instruction','kernel_rvv']):
  record['original_'+col]=orig[i];record[col]=vals[i]
  rec=100*(1-vals[i]/orig[i])
  assert abs(rec-float(row['no_ft_'+col+'_reduction_pct']))<1e-6
  record[col+'_reduction_pct']=rec
 rows.append(record)
assert len(rows)==140
save(out/'profiles.csv',rows)
print("recomputed",len(rows),"profiles from",len(measured),"Spike measurements",flush=True)
