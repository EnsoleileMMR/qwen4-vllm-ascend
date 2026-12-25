from bench import *
import subprocess
for _ in range(150):
 try:
  api(18110,'v1/models').read()
  break
 except Exception:time.sleep(2)
else:raise TimeoutError()
time.sleep(2)
for n,k,s,seed in [(2048,12,0,71),(16384,16,0,85),(117965,2,117964,86),(131072,16,117964,86)]:
 batch('a',n,k,s,seed)
with open('sameqa.txt','w') as f:subprocess.run([sys.executable,'qa2.py','a','now'],stdout=f,check=True)
with open('matched.jsonl','w') as f:subprocess.run([sys.executable,'-u','measure.py','a','201'],stdout=f,check=True)
