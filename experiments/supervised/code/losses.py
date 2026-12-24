import numpy as np,torch,math
from torch.nn import functional as F
ANCHORS=np.array([[12,16],[19,36],[40,28],[36,75],[76,55],[72,146],[142,110],[192,243],[459,401]],dtype='f')
def assign(rows):
 # Canonical YOLOv4 output order is anchor-major within each grid.
 # Resolve one-cell collisions by keeping the best matching ground-truth shape.
 out=[]
 for b,group in enumerate(rows):
  used={}
  for c,x,y,w,h in group:
   if not (w>0 and h>0 and 0<=x<=1 and 0<=y<=1):raise ValueError(group)
   wh=np.array([w,h])*320
   inter=np.minimum(wh,ANCHORS).prod(1)
   scores=inter/(wh.prod()+ANCHORS.prod(1)-inter)
   a=int(scores.argmax())
   idx=a//3
   d=(40,20,10)[idx]
   gx,gy=min(int(x*d),d-1),min(int(y*d),d-1)
   loc=(0,4800,6000)[idx]+a%3*d*d+gy*d+gx
   if loc in used and used[loc][0]>=scores[a]:continue
   used[loc]=(scores[a],[b,loc,c,x,y,w,h,gx,gy,d,(1.2,1.1,1.05)[idx],*(ANCHORS[a]/320)])
  out.extend(x[1] for x in used.values())
 return np.asarray(out,dtype=np.float32).reshape(-1,13)
def detloss(pred,targets):
 t=torch.from_numpy(targets).to(pred.device)
 logits=pred[:,:,4]
 mask=torch.zeros_like(logits)
 if len(t)==0:return F.softplus(logits).mean()
 i,j,cat=t[:,:3].long().unbind(1)
 mask[i,j]=1.
 p=pred[i,j,:]
 xy=(p[:,:2].sigmoid()*t[:,10:11]-(t[:,10:11]-1)*.5+t[:,7:9])/t[:,9:10]
 wh=p[:,2:4].clamp(-10,8).exp()*t[:,11:13]
 a,b=xy-wh*.5,xy+wh*.5
 c,d=t[:,3:5]-t[:,5:7]*.5,t[:,3:5]+t[:,5:7]*.5
 inter=(torch.minimum(b,d)-torch.maximum(a,c)).clamp_min(0).prod(1)
 iou=inter/(wh.prod(1)+t[:,5:7].prod(1)-inter+1e-8)
 penalty=(xy-t[:,3:5]).square().sum(1)/((torch.maximum(b,d)-torch.minimum(a,c)).square().sum(1)+1e-8)
 v=(4/math.pi**2)*(torch.atan(t[:,5]/t[:,6])-torch.atan(wh[:,0]/wh[:,1])).square()
 box=(1-iou+penalty+(v/(1-iou+v+1e-8)).detach()*v).mean()
 obj=F.softplus(-p[:,4]).mean()+20*(F.softplus(logits)*(1-mask)).mean()
 labels=torch.zeros_like(p[:,5:]);labels.scatter_(1,cat[:,None],1)
 cls=F.binary_cross_entropy_with_logits(p[:,5:],labels,reduction='none').sum(1).mean()
 return 4*box+obj+cls
def faceloss(emb,head,y):
 cos=F.linear(F.normalize(emb),F.normalize(head.weight))
 margins=torch.zeros_like(cos);margins.scatter_(1,y[:,None],.15)
 return F.cross_entropy(32*(cos-margins),y)

