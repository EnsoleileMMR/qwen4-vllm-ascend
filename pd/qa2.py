from bench import *
from pathlib import Path
v=sys.argv[1]
port={'a':18110,'b':18220}[v]
if len(sys.argv)==2:
 for _ in range(640):
  if Path('qa'+v+'.txt').exists() and len(Path('qa'+v+'.txt').read_text().splitlines())==12:break
  time.sleep(2)
 else:raise TimeoutError()
queries=['The capital of France is','Two plus two equals',make(71*50+17,2048)]
for offset in (0,1,2):
 for i,q in enumerate(queries):
  try:
   data=dict(model='qwen4',prompt=q,temperature=0,max_tokens=8,ignore_eos=True,logprobs=1,return_token_ids=True)
   j=json.load(api(port+offset,'v1/completions',json.dumps(data).encode()))
   c=j['choices'][0]
   print(json.dumps([v,offset,i,c['text'],c.get('token_ids'),(c.get('logprobs') or {}).get('token_logprobs')]),flush=True)
  except Exception as e:print(repr(e)[:300],flush=True)
