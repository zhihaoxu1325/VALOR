import json
import os,sys,math,platform,time,traceback,random,gc
from pathlib import Path
import numpy as np
import torch,torchvision
from torch import nn
from torch.nn import functional as F
from model import models,groups,readj,writej,sha,base_model,make_start,check_forward,bases
import samples_io as data
from losses import detloss,faceloss
P=readj('config/protocol.json')
assert not P['distill'] and not P['latency']
def configure(device):
 torch.set_num_threads(3)
 if device=='cuda':
  torch.backends.cuda.matmul.allow_tf32=False
  torch.backends.cudnn.allow_tf32=False
  torch.backends.cudnn.benchmark=False
  torch.backends.cudnn.deterministic=True

def identify():
 return dict(python=sys.version,torch=str(torch.__version__),vision=str(torchvision.__version__),cuda=torch.version.cuda,device=torch.cuda.get_device_name() if torch.cuda.is_available() else platform.machine(),protocol=sha("config/protocol.json"),code={s:sha("code/"+s+".py") for s in ["model","train","losses","samples_io","dark","arc"]})
def train(k,g,base,seed,dataset,device,smoke=False):
 cfg=P[k]
 dst=Path(os.environ["FTCACHE"])/"smoke"/g if smoke else Path("results")/g/str(seed)
 dst.mkdir(exist_ok=True,parents=True)
 if not smoke and (dst/'trained.json').is_file():
  info=readj(dst/'trained.json')
  assert info['environment']['protocol']==sha('config/protocol.json') and info['sha256']==sha(dst/'weights.pt')
  return
 torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
 net=make_start(k,base,g)
 err=check_forward(net,k,g)
 print(time.ctime(),"start",g,seed,err,flush=True)
 torch.manual_seed(seed)
 rng=np.random.default_rng(seed)
 net.train().to(device)
 if device=='cuda' and k not in ['yolo','arc']:net.to(memory_format=torch.channels_last)
 head=nn.Linear(512,256,bias=False).to(device) if k=='arc' else None
 parts=[dict(params=list(net.parameters()),mult=1.)]
 if head is not None:parts.append(dict(params=list(head.parameters()),mult=20.))
 opt=torch.optim.SGD(parts,lr=cfg['lr'],momentum=.9,weight_decay=P['weight_decay'])
 x,y=dataset
 bs=cfg['batch'] if not smoke else 4
 nb=math.ceil(len(x)/bs)
 total=nb*cfg['epochs']
 steps=0
 t=time.monotonic()
 meta=dict(k=k,group=g,seed=seed,rank_sha256=groups[g]['ranks_sha256'],method=groups[g]['method'],profiles=groups[g]['etas'],environment=identify(),supervised=True,loss=cfg['loss'],train_archive=readj('config/datafiles.json')[cfg['dataset']+'.zip'],initial_reference_max_error=err)
 writej(dst/'run.json',meta)
 first=next(net.parameters()).detach().cpu().clone()
 with (dst/'loss.jsonl').open('w') as log:
  for epoch in range(1 if smoke else cfg['epochs']):
   order=rng.permutation(len(x))
   if not smoke:np.save(dst/f'order{epoch}.npy',order)
   losses=[]
   for start in range(0,len(x),bs):
    eta=(steps+1)/total
    lr=cfg['lr']*(eta/.05 if eta<.05 else .1+.9*(1+math.cos(math.pi*(eta-.05)/.95))/2)
    for q in opt.param_groups:q['lr']=lr*q['mult']
    xb,yb=data.batch(x,y,k,order[start:start+bs],rng,device)
    opt.zero_grad(set_to_none=True)
    z=net(xb)
    if k=='yolo':loss=detloss(z,yb)
    elif k=='arc':loss=faceloss(z,head,yb)
    else:loss=F.cross_entropy(z,yb,label_smoothing=.05)
    loss.backward()
    norm=nn.utils.clip_grad_norm_([p for q in opt.param_groups for p in q['params']],5.,error_if_nonfinite=True)
    opt.step()
    lv=float(loss.detach().item())
    assert math.isfinite(lv)
    losses.append(lv)
    steps+=1
    print(json.dumps(dict(epoch=epoch+1,step=steps,lr=lr,loss=lv,grad_norm=float(norm),n=len(xb))),file=log,flush=True)
    if smoke:break
   print(time.ctime(),g,seed,'epoch',epoch+1,'loss',np.mean(losses),'s',round(time.monotonic()-t,1),flush=True)
   if smoke:break
 delta=float((first-next(net.parameters()).detach().cpu()).abs().max())
 assert delta>0 and math.isfinite(delta),(k,g,delta)
 if smoke:
  print('gradient update',g,delta);return
 assert steps==total
 frozen={n:w.detach().cpu() for n,w in net.state_dict().items()}
 assert all(torch.isfinite(v).all().item() for v in frozen.values())
 tmp=dst/'weights.tmp'
 torch.save(frozen,tmp);tmp.replace(dst/'weights.pt')
 if head is not None:torch.save(head.cpu().state_dict(),dst/'train_head.pt')
 meta.update(steps=steps,sha256=sha(dst/'weights.pt'),delta=delta,training_seconds=time.monotonic()-t,log_sha256=sha(dst/'loss.jsonl'))
 writej(dst/'trained.json',meta)
 print('saved',g,seed,meta['sha256'],flush=True)
if __name__=="__main__":
 device=sys.argv[1]
 configure(device)
 smoke='--smoke' in sys.argv
 for k in (a for a in sys.argv[2:] if a in models):
  base=base_model(k)
  print(k,'original',check_forward(base,k,k))
  ds=data.dataset(k,P,small=smoke)
  ids=[g for g,h in groups.items() if h['model']==models[k]]
  if smoke:ids=[dict(mob='FT17',res='FT05',arc='FT22',yolo='FT30')[k]]
  for s in P['finetune_seeds'][:1 if smoke else 3]:
   for g in ids:
    train(k,g,base,s,ds,device,smoke)
    gc.collect()
  del base,ds

