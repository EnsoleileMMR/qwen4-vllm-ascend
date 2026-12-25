from bench import *
v=sys.argv[1]
for seed in map(int,sys.argv[2:]):
 for n in ([16384,131072] if seed%2 else [131072,16384]):
  s=117964 if n==131072 else 0
  if s:batch(v,s+1,2,s,seed)
  r=batch(v,n,1024,s,seed)
  p,d=r['p'],r['d']
  assert p['request_success_total']==d['request_success_total']==1
  assert d['external_prefix_cache_hits_total']==n-1
  assert p.get('prefix_cache_hits_total',0)==(117760 if s else 0)
  assert r['results'][0]['usage']['completion_tokens']==1024 and d['generation_tokens_total']==1024
  assert r['results'][0]['usage']['prompt_tokens']==n
