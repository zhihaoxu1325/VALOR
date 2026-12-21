from pathlib import Path
import subprocess,json,re,csv
rows=[]
for eta in [4,8,16,32,64,128,256]:
 for k in [eta,eta+1,147]:
  item=json.load(open(f'results/spike/{eta}_{k}_1.json'))
  cmd=item['cmd']
  r=subprocess.run(cmd[:-1]+['-l','--instructions='+str(item['perdot']+36),cmd[-1]],capture_output=True,timeout=10)
  log=r.stderr.decode();Path(f'logs/trace_{eta}_{k}.txt').write_text(log)
  part=log.split('>>>>  loop_start')[1].split('>>>>  loop_end')[0]
  executed=[l for l in part.splitlines() if '0x000000008' in l]
  assert len(executed)+1==item['perdot']
  assert any(f'e32, m{item["LMUL"]},' in l for l in executed)
  rows.append([eta,k,len(executed),item['perdot'],item['dot'],item['last']])
with open('results/trace_validation.csv','w') as f:
 w=csv.writer(f);w.writerow(['eta','K','body_trace_without_counter','minstret_delta','dot','last_vl']);w.writerows(rows)
print('21 independent Spike traces checked')
