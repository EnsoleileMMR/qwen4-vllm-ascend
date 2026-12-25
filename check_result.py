import json
from pathlib import Path
def rows(n):return [json.loads(l) for l in Path('run/'+n+'.txt').read_text().splitlines()]
a,b=map(rows,('qaa','qab'))
if len(a)==len(b)==12:
 for x,y in zip(a,b):
  assert x['query']==y['query']
  print(x['query'],x['trial'],x['sha']==y['sha'],repr(x['preview'][:38]),repr(y['preview'][:38]))
for p in ['controlb','sameqa']:
 if not Path('run/'+p+'.txt').exists():continue
 print('token ids vs original',p)
 for x,y in zip(rows('controla'),rows(p)):
  print(x[1:3],x[4]==y[4],x[5]==y[5],x[4],y[4])
