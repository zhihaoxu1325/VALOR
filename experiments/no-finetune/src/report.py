import csv,json,hashlib
from pathlib import Path
R=Path('results')
def rows(file):
 return list(csv.DictReader(open(R/file)))
a=rows('per_eta.csv'); met=rows('mean.csv')
rvv={(int(x['eta']),x['artifact']):x for x in rows('rvv_counts.csv')}
assert len(rvv)==42
def red(e,n):
 return 100*(1-int(rvv[e,n]['rvv_including_cfg'])/int(rvv[e,'original']['rvv_including_cfg']))
for r in a:
 e=int(r['eta']);n=r['artifact']
 assert int(rvv[e,n]['all'])==int(r['instructions'])
 r['original_rvv']=rvv[e,'original']['rvv_including_cfg']
 r['rvv_including_cfg']=rvv[e,n]['rvv_including_cfg']
 r['rvv_reduction_pct']=round(red(e,n),6)
 r['ranks_hash']=hashlib.sha256((R/(n+'.ranks.json')).read_bytes()).hexdigest()
with open(R/'per_eta.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
def fmt(x):return f'{float(x):.2f}'
lines=['# ResNet-50 · RVV 初步复测','',
'ImageNet 验证集子集，种子 855。原模型 Top-1 为 80.8%（808/1000）。各方法约束为卷积与全连接层至少节省 20% MAC，未做微调或 BN 重校准。本轮为独立重实现的单种子探索，不能用于认定原论文数据已复现。','',
'## 七档等权均值','',
'|实现|不同秩方案数|Top-1 %|精度损失 pp|FLOPs 降幅 %|点积总指令降幅 %|仅 RVV 降幅 %|','|---|---:|---:|---:|---:|---:|---:|']
for m in met:
 rm=[float(r['rvv_reduction_pct']) for r in a if r['method']==m['method']]
 lines.append('|'+m['method']+'|'+m['unique_ranks']+'|'+'|'.join(fmt(m[k]) for k in ['top1_pct','accuracy_loss_pp','flop_reduction_pct','instruction_reduction_pct'])+'|'+fmt(sum(rm)/7)+'|')
lines+=['','## VALOR 分档结果','','|η|VLEN / LMUL|秩文件摘要|Top-1 %|精度损失 pp|FLOPs 降幅 %|点积总指令降幅 %|仅 RVV 降幅 %|','|---:|---:|---|---:|---:|---:|---:|---:|']
for r in a:
 if r['method']=='VALOR':
  lines.append('|'+r['eta']+'|'+r['VLEN']+' / '+r['LMUL']+'|'+r['ranks_hash'][:8]+'|'+'|'.join(fmt(r[k]) for k in ['top1_pct','accuracy_loss_pp','flop_reduction_pct','instruction_reduction_pct','rvv_reduction_pct'])+'|')
lines+=['','## 各方法点积总指令降幅（%）','','|η|SVD|ALDS-1g|BSR-beam|LCNN-C|VALOR|','|---:|---:|---:|---:|---:|---:|']
for e in [4,8,16,32,64,128,256]:
 lines.append('|'+str(e)+'|'+'|'.join(fmt(r['instruction_reduction_pct']) for r in a if int(r['eta'])==e)+'|')
lines+=['',Path('METHODS.md').read_text()]
Path('REPORT.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines[:33]))
