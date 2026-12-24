from pathlib import Path
import hashlib,os,csv,numpy as np,onnxruntime as ort,json,gc,time
root=Path(os.environ['VALOR_HOME'])
src=list(csv.DictReader(open('config/training_groups.csv',encoding='utf-8-sig')))
op=ort.SessionOptions()
op.intra_op_num_threads=3
op.inter_op_num_threads=1
op.add_session_config_entry('session.intra_op.allow_spinning','0')
for model,n,d in zip(['MobileNetV2','ResNet-50','ArcFace','YOLOv4'],['mob','res','arc','yolo'],['extra/mobile','.','extra/face','extra/yolo']):
 x=np.load(root/d/'data/x.npy',mmap_mode='r')[:1].copy()
 np.save('checks/'+n+'.npy',x)
 groups=[(n,root/d/'models/original.onnx')]+[(r['group'],root/r['reference_onnx']) for r in src if r['model']==model]
 for g,fp in groups:
  with fp.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()

  s=ort.InferenceSession(str(fp),sess_options=op,providers=['CPUExecutionProvider'])
  z=s.run(None,{s.get_inputs()[0].name:x})[0]
  assert np.isfinite(z).all()
  if n=='yolo':
   idx=np.random.default_rng(855).choice(z.size,2048,replace=False)
   np.save('checks/yolo_index.npy',idx)
   z=z.reshape(-1)[idx]
  np.save('checks/'+g+'_ref.npy',z)
  print(g,digest,z.shape,flush=True)
  del s;gc.collect()
