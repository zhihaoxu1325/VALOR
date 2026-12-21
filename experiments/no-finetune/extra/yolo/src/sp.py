import struct,subprocess as sp,os,sys,json,hashlib
from pathlib import Path
def measure(k,eta,n=32):
 lm=min(8,eta//4); vlen=eta*32//lm
 out=Path('results/spike');out.mkdir(exist_ok=True)
 elf=out/f'k{k}_m{lm}_n{n}.elf'
 flags=['zig','cc','-target','riscv64-freestanding-none','-mcpu=generic_rv64+m+a+f+d+c+v','-nostdlib','-T','src/link.ld','-DLM=m%d'%lm,'-DK=%d'%k,'-DREPEAT=%d'%n,'src/dot.S','-o',str(elf)]
 if not elf.exists() or elf.stat().st_mtime < Path('src/dot.S').stat().st_mtime:sp.run(flags,check=True)
 cmd=['spike','--disable-dtb','--pc=0x80000000','-m32',f'--isa=rv64gcv_zvl{vlen}b',str(elf)]
 b=sp.check_output(cmd,timeout=6)
 vl,inst,dot,rem,last=struct.unpack('<QQf4xQQ',b)
 assert vl==eta and rem==0 and dot==k*.75 and inst%n==0 and last==(k%eta or eta),(k,eta,vl,dot,inst,rem,last)
 item=dict(K=k,eta=eta,LMUL=lm,VLEN=vlen,vl=vl,last=last,dot=dot,n=n,inst=inst,perdot=inst//n,raw=b.hex(),compiler=flags,cmd=cmd)
 (out/f'{eta}_{k}_{n}.json').write_text(json.dumps(item))
 return item['perdot']
if __name__=='__main__':
 for e in [32,4,8,16,64,128,256]:
  for k in (e,e+1,147):
   a=measure(k,e); b=measure(k,e,1);print(e,k,a,b);assert a==b
