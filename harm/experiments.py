"""Independent experiments. Only verify() reads reference values."""
from paired import *
from market import E5,E6,E7,E8,E9,cluster
from engine import demo,audit
from plot import bars
import gc,hashlib,os,multiprocessing as mp,resource,sys
def dump(file,value):
    file.write_text(json.dumps(value,indent=2,allow_nan=False,default=lambda n:n.item())+'\n')
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def rss():
    value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value//1024 if sys.platform=="darwin" else value
def E0(o):
    a=demo(o)
    df=pd.read_csv(o/'events.csv')
    assert len(df)==260 and df[['region','phase']].drop_duplicates().shape[0]==260
    assert np.allclose(df.p,df.m*df.v,equal_nan=True)
    assert aggregate([4,4])==4 and aggregate([1,4])==1
    assert grade(pd.DataFrame({'region':['torso']*3,'v':[0,3,.00099],'m':[1,np.nan,3]})).tolist()==[4,4,4]
    pop=read('population')
    save(o,'population',pop.groupby(['role','robot']).action.agg(['size','nunique']).reset_index())
    a['population']=[pop.action.nunique(),len(pop)]
    return a

def worker(_):
    start=time.process_time()
    r,_,_=audit(ROOT/'models/example.json',ROOT/'examples/demo.csv')
    return {k:v for k,v in r.items() if k.endswith('_s') or k=='frames'}|dict(cpu_s=time.process_time()-start,worker_KiB=rss())

def benchmark(o,jobs):
    results=[]
    for n in sorted({1,min(4,jobs),jobs}):
        with mp.get_context('spawn' if sys.platform=='darwin' else 'fork').Pool(n) as pool:
            pool.map(worker,range(n))
            for rep in range(2):
                start=time.perf_counter()
                t=pd.DataFrame(pool.map(worker,range(8)))
                elapsed=time.perf_counter()-start
                results.append(dict(workers=n,repeat=rep,wall_s=elapsed,fps=t.frames.sum()/elapsed,
                            max_worker_KiB=t.worker_KiB.max(),**t.drop(columns='worker_KiB').sum().to_dict()))
    start=time.perf_counter();n,k,diff=cluster()
    save(o,'benchmark',results)
    return dict(cases=len(results),subset_curves=n,partition_difference=diff,cluster_io_s=time.perf_counter()-start)

def figures(o):
    f=o/'figures';f.mkdir(exist_ok=True)
    def graph(k,label,values):bars(f/(k+'.svg'),label,list(values))
    def load(k):return json.loads((o/k/'summary.json').read_text())
    z=load('E7')
    graph('Fig6','Conditional P1 tiers | listings',zip(['T0','T1','T2','T3','Unknown'],z['P1']))
    t=pd.read_csv(o/'E7/listing_results.csv')
    graph('Fig7','P1 T3 listings by tag combination',t[t.P1==3].groupby('category').size().sort_values(ascending=False).items())
    a,b,n,e,_=z['publisher']
    graph('Fig8','Top 49 publisher contribution to P1 T3 (%)',[('Observed',100*b/n),('Conditional expectation',100*e/n)])
    t=pd.read_csv(o/'E7/event_distribution.csv')
    for i,key in enumerate(['region','phase']):
        graph('Fig9'+'ab'[i],'P1 T3 cells | '+key,t[t.P1==3].groupby(key).events.sum().items())
    graph('Fig10','Local extremes | listings',zip(['Hidden bursts','All high peaks'],load('E5')['hidden']))
    t=pd.read_csv(o/'E3/curve.csv')
    graph('localization','Dense peak times covered (%) by grid cap',[(f'{r.cap:.3%}',100*r.dense_hit/r.dense_n) for r in t[t.policy=='P1'].itertuples()])
    t=pd.read_csv(o/'E1/predictions.csv')
    xml=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 360"><rect width="100%" height="100%" fill="white"/>']
    mx=int(np.ceil(max(t.executed_Peak.max(),t.Peak.max())))
    for i,(method,g) in enumerate(t.groupby('name')):
        xml.append(f'<g transform="translate({40+310*i},45)" font-family="sans-serif" font-size="13"><text y="-20">{method}</text><path d="M0 0V250H250M0 250L250 0" fill="none" stroke="#888"/>')
        for j in range(0,mx+1,2):
            u=j*250/mx
            xml.append(f'<text x="-20" y="{250-u}">{j}</text><text x="{u}" y="270">{j}</text>')
        for r in g.itertuples():
            xml.append(f'<circle cx="{r.Peak*250/mx}" cy="{250-r.executed_Peak*250/mx}" r="4" fill="#087373" opacity=".72"/>')
        xml.append('</g>')
    (f/'Fig13.svg').write_text(''.join(xml)+'<text x="260" y="350">x: predicted peak (m/s)    y: executed peak (m/s)</text></svg>')
    dump(o/'figures.json',{p.name:digest(p) for p in f.glob('*.svg')})

def verify(o):
    checks=json.loads((ROOT/'expected/checks.json').read_text())
    rows=[]
    for i in range(11):
        k='E'+str(i);folder=o/k; data=json.loads((folder/'summary.json').read_text())
        recorded=json.loads((folder/'run.json').read_text())
        if not recorded['artifacts']:raise ValueError('empty output list')
        for fn,h in recorded['artifacts'].items():
            if digest(folder/fn)!=h:raise ValueError('output changed: '+fn)
        for path,exp in checks[k].items():
            val=data
            for name in path.split('/'):val=val[int(name)] if isinstance(val,list) else val[name]
            tol=0 if np.asarray(exp).dtype.kind in 'iu' else (0.000500001 if k in ['E1','E9'] else 1e-6)
            ok=np.shape(exp)==np.shape(val) and np.allclose(exp,val,atol=tol,rtol=0)
            rows.append(dict(experiment=k,path=path,expected=exp,actual=val,tolerance=tol,status='PASS' if ok else 'MISMATCH'))
        if k in ['E0','E9'] and data.get('solver',data.get('max_solver_delta',0))>1e-6:raise ValueError('solver error')
    orders=pd.read_csv(o/'E3/rankings.csv').set_index('group')['order'].map(json.loads)
    gold=pd.read_csv(ROOT/'expected/video_order.csv.gz').set_index('group')['rank'].map(json.loads)
    if not orders.sort_index().equals(gold.sort_index()):raise ValueError('video candidate mismatch')
    for fn,h in json.loads((o/'figures.json').read_text()).items():
        if digest(o/'figures'/fn)!=h:raise ValueError('plot changed')
    save(o,'verification',rows)
    if not all(r['status']=='PASS' for r in rows):raise SystemExit('MISMATCH: see verification.csv')
    print('PASS:',len(rows),'declared checks. See CLAIMS.md for scope; not verification of all historical claims.')
    if '--scoped' not in sys.argv:
        print('BLOCKED: original 93.1% labels and controlled waveform reconstruction unavailable.',file=sys.stderr)
        raise SystemExit(2)

def execute(opt,o):
    if opt.verify:return verify(o)
    if opt.figures:return figures(o)
    funcs=[E0,E1,E2,E3,E4,E5,E6,E7,E8,E9,lambda d:benchmark(d,opt.jobs)]
    keys=[int(opt.experiment[1:])] if opt.experiment else ([0,1,2,3,4] if opt.quick else list(range(11)))
    start=time.perf_counter()
    for i in keys:
        k='E'+str(i);d=o/k;d.mkdir(exist_ok=True)
        print(k,'running',flush=True)
        wall=time.perf_counter();cpu=time.process_time()
        result=funcs[i](d)
        dump(d/'summary.json',result)
        dt=time.perf_counter()-wall
        dump(d/'run.json',dict(experiment=k,wall_s=dt,parent_cpu_s=time.process_time()-cpu,parent_peak_KiB=rss(),
             config='configs/protocol.json',input_manifest='MANIFEST.csv',
             python=sys.version.split()[0],jobs=opt.jobs,artifacts={p.name:digest(p) for p in d.iterdir() if p.suffix=='.csv' or p.name=='summary.json'}))
        print(k,round(dt,2),'seconds',flush=True)
        gc.collect()
    if opt.full:figures(o)
    print('Outputs:',o,round(time.perf_counter()-start,2),'seconds')

