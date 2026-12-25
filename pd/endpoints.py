import json,pathlib
r=json.load(open('/etc/hccl_rootinfo.json'))
t=json.load(open(r['topo_file_path']))
for a,b in [(0,1),(2,3)]:
 ranks=[next(row for row in r['rank_list'] if int(row['device_id'])==i) for i in (a,b)]
 la,lb=[x['local_id'] for x in ranks]
 edge=next(e for e in t['edge_list'] if e['local_a']==la and e['local_b']==lb and 'UB_CTP' in e['protocols'])
 levels=[next(s for s in row['level_list'] if s['net_layer']==edge['net_layer']) for row in ranks]
 ids=[next(x['addr'] for x in level['rank_addr_list'] if x['ports']==edge['local_'+side+'_ports']) for level,side in zip(levels,'ab')]
 for j,card in enumerate((a,b)):
  ep=dict(version='1.3',net_instance_id=levels[j]['net_instance_id'],endpoint_list=[dict(protocol='ub_ctp',comm_id=ids[j],dst_eid=ids[1-j],placement='device')])
  print(card,ep)
  pathlib.Path(f'ep/ub_endpoint_npu_{card}.json').write_text(json.dumps(ep))
