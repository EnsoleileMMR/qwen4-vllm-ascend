from bench import *
import os,pathlib
v=sys.argv[1]
port={'a':18110,'b':18220}[v]
p=pathlib.Path('main'+v+'.jsonl')
for _ in range(1200):
 if p.exists() and sum(json.loads(l)['k']==1024 for l in open(p))==6:break
 time.sleep(2)
else:raise TimeoutError()
for i in range(2):
 for query in ['The capital of France is','The first three letters of the English alphabet are','Two plus two equals','北京是哪个国家的首都？答案是']:
  print(json.dumps(dict(v=v,trial=i,query=query,**call(port,query,16)),ensure_ascii=False),flush=True)
 for n in [2048,16384]:
  ids=make((71 if n==2048 else 85)*50+17,n)
  print(json.dumps(dict(v=v,trial=i,query='random'+str(n),**call(port,ids,16)),ensure_ascii=False),flush=True)
