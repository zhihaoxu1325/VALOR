import csv,statistics,json
from pathlib import Path
def read(p):
 with open(p) as f:return list(csv.DictReader(f))
def save(p,rows):
 with open(p,'w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
a=[]
for root in ['..','mobile','face','yolo']:
 p=Path(root)/'results/per_eta.csv'
 if not p.exists():continue
 rows=read(p)
 for r in rows:
  if root=='..':r.update(rvv=r['rvv_including_cfg'],score=r['top1_pct'],original_score=r['original_top1_pct'],metric='top1_pct')
  a.append({k:r[k] for k in 'model method eta VLEN LMUL SEW seed n metric original_score score accuracy_loss_pp original_flops flops flop_reduction_pct original_instructions instructions instruction_reduction_pct original_rvv rvv rvv_reduction_pct ranks_hash artifact scope'.split()})
assert len(a)==len(set((r['model'],r['method'],r['eta']) for r in a))
save('all_models.csv',a)
b=[]
for model,method in dict.fromkeys((r['model'],r['method']) for r in a):
 rr=[r for r in a if r['model']==model and r['method']==method]
 assert len(rr)==7
 b.append(dict(model=model,method=method,metric=rr[0]['metric'],n=rr[0]['n'],original=rr[0]['original_score'],rank_sets=len(set(r['ranks_hash'] for r in rr)),**{k:round(statistics.mean(float(r[k]) for r in rr),5) for k in 'score accuracy_loss_pp flop_reduction_pct instruction_reduction_pct rvv_reduction_pct'.split()}))
save('mean.csv',b)
def fmt(x):
 v=float(x)
 if 0<v<0.005:return '<0.005'
 return f'{v:.2f}'
def table(rows,headers,fields):
 return ['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|']+['|'+'|'.join(r[k] if k in ['model','method','metric','eta'] else fmt(r[k]) for k in fields)+'|' for r in rows]
lines=['# VALOR · 四模型初步实验','',f'共 {len(a)} 条记录。七档等权平均，单种子 855。每次从同档原模型计算降幅，负值表示指令增加。未做微调及 BN 重校准。','',
'精度列中 ResNet-50、MobileNetV2 为 ImageNet Top-1，ArcFace 为 LFW 配对准确率，YOLOv4 为 COCO AP@[.50:.95]，统一以 0–100 表示，不能跨任务取均值。指令列均为 Spike 点积内核按层加权的估计。','',
'## 各方法均值','']+table(b,['模型','方法','原始','压缩后','损失 pp','FLOPs ↓ %','总指令 ↓ %','RVV ↓ %'],'model method original score accuracy_loss_pp flop_reduction_pct instruction_reduction_pct rvv_reduction_pct'.split())
for model in dict.fromkeys(r['model'] for r in a):
 lines+=['','## '+model+' · VALOR','']+table([r for r in a if r['model']==model and r['method']=='VALOR'],['η','压缩后','损失 pp','FLOPs ↓ %','总指令 ↓ %','RVV ↓ %'],'eta score accuracy_loss_pp flop_reduction_pct instruction_reduction_pct rvv_reduction_pct'.split())
lines+=['',Path('PROTOCOL.md').read_text()]
Path('REPORT.md').write_text('\n'.join(lines)+'\n')
print(len(a),'rows');print(*[r for r in b if r['method']=='VALOR'],sep='\n')
