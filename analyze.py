from pathlib import Path
import json,re,statistics as st,csv,hashlib
R=Path('run'); E=Path('evidence')
rows=[]
for v in 'abc':
 data=[json.loads(l) for l in (R/('matched.jsonl' if v=='c' else f'main{v}.jsonl')).read_text().splitlines()]
 log=(E/('matched-d.transfers' if v=='c' else f'{v}d.transfers')).read_text(errors='replace')
 transfers=re.findall(r"KV cache transfer for requests \['cmpl-(\d{16})[^']*'\] took ([\d.]+) ms \((\d+) ranges, (\d+) bytes\)",log)
 for row in data:
  if row['k']!=1024:continue
  p=row['p'];d=row['d'];n=row['n'];q=row['results'][0];hit=p.get('prefix_cache_hits_total',0);actual=p['request_prefill_kv_computed_tokens_sum']
  assert n==q['usage']['prompt_tokens']==p['request_prompt_tokens_sum']==d['request_prompt_tokens_sum']
  assert q['usage']['completion_tokens']==d['generation_tokens_total']==1024
  assert p['request_success_total']==d['request_success_total']==p['generation_tokens_total']==1
  assert hit==n-actual==(0 if n==16384 else 117760)
  assert d['external_prefix_cache_hits_total']==n-1
  assert not p.get('num_preemptions_total',0) and not d.get('num_preemptions_total',0)
  t0=row['time']-row['wall']
  tr=[t for t in transfers if abs(int(t[0])/1e6-t0)<1.5]
  assert len(tr)==1,(tr,t0)
  pt=p['request_prefill_time_seconds_sum'];dt=d['request_decode_time_seconds_sum']
  rows.append(dict(version=v,seed=row['seed'],input_tokens=n,output_tokens=1024,hits=int(hit),compute=int(actual),P_ms=round(pt*1000,3),P_tps=round(actual/pt,3),D_s=round(dt,5),D_ms_per_token=round(dt*1000/1023,4),D_tps=round(1023/dt,5),TTFT_ms=round(1000*q['ttft'],3),E2E_s=round(q['elapsed'],4),remote_hits=n-1,KV_ms=float(tr[0][1]),KV_bytes=int(tr[0][3]),request_timestamp=tr[0][0],output_sha256=q['sha']))
with open(E/'PD-results.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for n in (16384,131072):
 print(n)
 groups=[[r for r in rows if r['version']==v and r['input_tokens']==n] for v in 'ab']
 print([len(g) for g in groups])
 for k in ['P_ms','P_tps','D_s','D_ms_per_token','D_tps','KV_ms','TTFT_ms','E2E_s']:
  x,y=[[r[k] for r in g] for g in groups]
  if not x or not y:continue
  m,b=map(st.median,(x,y))
  print(k,'%.4f %.4f %+.3f%%'%(m,b,100*(b/m-1)),x,y)
 print('hash agreement',sum(a['output_sha256']==b['output_sha256'] for a,b in zip(*groups)))
