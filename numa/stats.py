import csv,statistics as st
from collections import defaultdict
rows=list(csv.DictReader(open('kv.csv')))
def group(keys,data):
 g=defaultdict(list)
 for x in data:g[tuple(x[k] for k in keys.split())].append(x)
 return g
def med(rr):return st.median(float(x['read_ms']) for x in rr)
for mode in ['first','replay','fixed']:
 data=[x for x in rows if x['mode']==mode]
 if not data:continue
 print(mode,len(data))
 for k,rr in sorted(group('tokens version',data).items()):
  print(*k,'node 0..3',[(n,len(g),round(med(g),3)) for (n,),g in sorted(group('node',rr).items())],'socket',[(n,len(g),round(med(g),3)) for (n,),g in sorted(group('socket',rr).items())])
 if mode=='first':
  for k,rr in sorted(group('round pair version',data).items()): print(*k, [round(med([x for x in rr if x['tokens']==n]),3) for n in ('16384','131072')])
  print('migrations',sum(x['core']!=x['end_core'] for x in data))
 if mode in ['replay','fixed']:
  for (n,),rr in group('tokens',data).items():
   by='round pair request' if mode=='replay' else 'round pair'
   diffs=[]
   for key,s in group(by,rr).items():
    a,b=[med([x for x in s if x['socket']==v]) for v in '01']
    diffs.append(round(100*(1-b/a),2))
   print(n,'paired socket 0 to 1 reduction %',diffs)
 if mode=='fixed':
  for (n,),rr in group('tokens',data).items():
   diffs=[]
   for key,s in group('pair core',rr).items():
    a,b=[med([x for x in s if x['version']==v]) for v in ['original','trimmed']]
    diffs.append(100*(1-b/a))
   print(n,'matched trim faster',sum(x>0 for x in diffs),'/',len(diffs),'median %',round(st.median(diffs),3))
for n in ['16384','131072']:
 for m in ('first','replay','fixed'):
  s=[x for x in rows if x['mode']==m and x['tokens']==n]
  a,b=[med([x for x in s if x['socket']==v]) for v in '01']
  print(n,m,'0 -> 1',round(a,3),round(b,3),round(100*(1-b/a),2))
  if m=='fixed':
   for key,ss in group('pair',s).items():
    p,q=[med([x for x in ss if x['version']==v]) for v in ('original','trimmed')]
    print(key,'A B',round(p,3),round(q,3),round(100*(1-q/p),2))
print('post max',max(float(x['post_ms']) for x in rows if x['post_ms']),'actions',set(x['actions'] for x in rows))
print('calling CPU / wall',st.median(float(x['thread_ms'])/float(x['read_ms']) for x in rows))
