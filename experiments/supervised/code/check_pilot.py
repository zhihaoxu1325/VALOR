"""Read the unmodified pilot records, recompute metrics and freeze the evidence used in this comparison."""
import os,io,contextlib
import csv,json,hashlib
from pathlib import Path
models={'res':'ResNet-50','mob':'MobileNetV2','arc':'ArcFace','yolo':'YOLOv4'}
key=lambda r:(r['model'],r['method'],int(r['eta']))
def unique(records,f):
    tab={f(r):r for r in records}
    assert len(tab)==len(records)
    return tab
def close(a,b,tol=1e-8):assert abs(float(a)-float(b))<tol,(a,b)
def read(fp):
    with open(fp,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def js(fp):return json.loads(Path(fp).read_text())
def digest(fp):return hashlib.sha256(Path(fp).read_bytes()).hexdigest()
def put(fp,rows):
    with open(fp,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
from coco_eval import evaluate
loc=Path(os.environ.get('VALOR_HOME','pilot'))
profiles=unique(read('config/profile_map.csv'),key)
metrics=[]
for k,d in zip(models,['.','extra/mobile','extra/face','extra/yolo']):
    folder=loc/d
    rr=folder/'results'
    name=models[k]
    test=[r for r in read('config/'+k+'_manifest.csv') if r['split']=='test']
    table=read(rr/'per_eta.csv')
    assert len(table)==35 and len(unique(table,key))==35
    cache={}
    def score(artifact):
        path=rr/(artifact+('.coco.json' if k=='yolo' else '.pred.csv'))
        h=digest(path)
        if h not in cache:
            if k=='yolo':
                ids=[int(v['id']) for v in test]
                p=js(path)
                assert {a['image_id'] for a in p}<=set(ids)
                with contextlib.redirect_stdout(io.StringIO()):val,ap50=evaluate(p,ids)
                close(js(rr/(artifact+'.metrics.json'))['ap50'],ap50,1e-5)
            else:
                raw=read(path)
                assert len(raw)==len(test)==1000
                count=0
                for u,v in zip(raw,test):
                    assert int(u.get('true',u.get('label')))==int(v['label'])
                    if k=='arc':
                        assert u['key']==v['key']
                        if abs(float(u['cosine'])-float(u['threshold']))>1e-7:
                            assert int(u['prediction'])==int(float(u['cosine'])>float(u['threshold']))
                    else:
                        assert u.get('row',u.get('shard_row'))==v['shard_row']
                    counted=int(int(u.get('prediction',u.get('predicted')))==int(v['label']))
                    assert int(u.get('top1_correct',u.get('correct')))==counted
                    count+=counted
                val=count/10
            cache[h]=val
        return h,cache[h]
    basehash,ref=score('original')
    for a in table:
        assert a['model']==name
        row=profiles[key(a)]
        predhash,val=score(a['artifact'])
        close(ref,a.get('original_score',a.get('original_top1_pct')),1e-5)
        close(val,a.get('score',a.get('top1_pct')),1e-5)
        close(ref-val,a['accuracy_loss_pp'],1e-5)
        close(ref-val,row['no_ft_loss_pp'],1e-5)
        assert js(loc/row['ranks'])==js('config/'+row['group']+'.json')
        metrics.append(dict(model=name,method=a['method'],eta=a['eta'],group=row['group'],artifact=a['artifact'],baseline=ref,score=val,loss=ref-val,base_predictions_sha256=basehash,predictions_sha256=predhash))
    replay=Path('diagnostics')/(k+'_search_replay.csv')
    for x in read(replay) if replay.exists() else []:
        assert digest(folder/'logs'/('search'+x['eta']+'.jsonl'))==x['candidate_log_sha256']
    print(name,'checked',len(table),'profiles',len(cache),'different prediction files',ref,flush=True)
assert len(metrics)==140
put('pilot_checked.csv',metrics)
