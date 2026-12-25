import glob,json
for fn in sorted(glob.glob("*.jsonl")):
 for l in open(fn):
  j=json.loads(l);p=j['p'];d=j['d']
  print(fn,j['n'],j['k'],j['count'],round(j['wall'],3),int(p.get('prefix_cache_hits_total',0)),round(p.get('request_prefill_time_seconds_sum',0),4),round(d.get('request_decode_time_seconds_sum',0),4),int(d.get('external_prefix_cache_hits_total',0)),j['results'][0]['sha'][:9])
