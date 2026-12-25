import time,random,json,sys,re,hashlib,urllib.request as u,urllib.error,concurrent.futures as cf
http=u.build_opener(u.ProxyHandler({}))
def api(port,path,data=None):
    req=u.Request(f"http://127.0.0.1:{port}/"+path,data,{"Content-Type":"application/json"})
    try:return http.open(req,timeout=900)
    except urllib.error.HTTPError as e:raise RuntimeError(e.code,e.read(700))
def metrics(port):
    vals={}
    for l in api(port,"metrics").read().decode().splitlines():
        m=re.match(r'^vllm:([a-z0-9_]+)(?:\{.*\})? (\S+)',l)
        if m and (m[1].endswith(('_sum','_count','_total')) and m[1].startswith(('request_','prompt_','generation_','prefix_','external_prefix','time_to_first','num_preempt','inter_token','e2e_'))):
            vals[m[1]]=vals.get(m[1],0)+float(m[2])
    return vals
def make(seed,n):return random.Random(seed).choices(range(400,19000),k=n)
def call(port,ids,k):
    body=json.dumps(dict(model='qwen4',prompt=ids,max_tokens=k,temperature=0,ignore_eos=True,stream=True,stream_options={'include_usage':True}),separators=(',',':')).encode()
    t=time.monotonic(); first=None; usage=None; out=[]
    with api(port,"v1/completions",body) as r:
        for l in r:
            if not l.startswith(b'data:'): continue
            s=l[5:].strip()
            if s==b'[DONE]':break
            j=json.loads(s)
            if 'error' in j:raise ValueError(str(j)[:400])
            if j.get('usage'):usage=j['usage']
            if j.get('choices'):
                if first is None:first=time.monotonic()-t
                out.append(j['choices'][0].get('text',''))
    return dict(ttft=first,elapsed=time.monotonic()-t,usage=usage,preview=''.join(out)[:100],sha=hashlib.sha256(''.join(out).encode()).hexdigest())
def batch(v,n,k,shared,seed,count=1):
    port={'a':18110,'b':18220}[v]
    prefix=make(seed,shared)
    before=[metrics(port+i) for i in (1,2)]
    ids=[prefix+make(seed*50+i+17+(999 if k<10 else 0),n-shared) for i in range(count)]
    with cf.ThreadPoolExecutor(count) as pool:
        start=time.monotonic()
        res=list(pool.map(lambda x:call(port,x,k),ids))
        wall=time.monotonic()-start
    for _ in range(20):
        after=[metrics(port+i) for i in (1,2)]
        delta=[{key:val-b.get(key,0) for key,val in a.items() if val!=b.get(key,0)} for a,b in zip(after,before)]
        if all(d.get('request_generation_tokens_count',0)>=count for d in delta):break
        time.sleep(.25)
    row=dict(v=v,n=n,k=k,shared=shared,seed=seed,count=count,wall=wall,results=res,p=delta[0],d=delta[1],time=time.time())
    print(json.dumps(row),flush=True)
    return row
if __name__=='__main__':batch(sys.argv[1],*map(int,sys.argv[2:]))
