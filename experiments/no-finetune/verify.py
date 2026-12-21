"""Verify the pilot tables and rank files with the Python standard library."""
import csv
import hashlib
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
paths = {'ResNet-50': '.', 'MobileNetV2': 'extra/mobile',
         'ArcFace': 'extra/face', 'YOLOv4': 'extra/yolo'}
methods = ['SVD', 'ALDS-1g', 'BSR-beam', 'LCNN-C', 'VALOR']
def read(name):
    with (root/'extra'/name).open(newline='') as f:
        return list(csv.DictReader(f))

def check(a, b, key, tolerance=0.000001):
    if abs(float(a)-float(b)) <= tolerance:
        return
    raise ValueError((key, a, b))

rows, averages = read('all_models.csv'), read('mean.csv')
assert len(rows) == 140 and len(averages) == 20
for model, path in paths.items():
    for method in methods:
        group = [r for r in rows if (r['model'],r['method']) == (model,method)]
        assert sorted(int(r['eta']) for r in group) == [4,8,16,32,64,128,256]
        summary, = [r for r in averages if (r['model'],r['method']) == (model,method)]
        for r in group:
            key = (model,method,r['eta'])
            assert r['seed'] == '855' and r['SEW'] == '32'
            assert int(r['VLEN'])*int(r['LMUL']) == 32*int(r['eta'])
            ranks = root/path/'results'/(r['artifact']+'.ranks.json')
            assert hashlib.sha256(ranks.read_bytes()).hexdigest() == r['ranks_hash'], key
            check(r['original_score'], summary['original'], key)
            check(float(r['original_score'])-float(r['score']), r['accuracy_loss_pp'], key)
            for col, label in [('flops','flop'),('instructions','instruction'),('rvv','rvv')]:
                reduction = 100*(1-int(r[col])/int(r['original_'+col]))
                check(reduction,r[label+'_reduction_pct'],key)
        assert len({r['ranks_hash'] for r in group}) == int(summary['rank_sets'])
        for field in ['score','accuracy_loss_pp','flop_reduction_pct',
                      'instruction_reduction_pct','rvv_reduction_pct']:
            check(mean(float(r[field]) for r in group),summary[field],(model,method,field),0.0000051)
print('Verified 140 configurations, rank hashes and 20 means.')
