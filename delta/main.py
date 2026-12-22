"""Extension launcher. Expected artifacts are only opened in check.py."""
from pathlib import Path
import sys,os,subprocess,json,hashlib,time
import numpy as np,pandas as pd
import pc,budget,windows,cluster,mechanics

def chart(path,title,x,series):
    """Draw fractions vs budget; preserve actual axes."""
    colors=['#12644d','#a83726','#1952ad','#744698']
    s=['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="460" viewBox="0 0 760 460">',
       '<rect width="100%" height="100%" fill="white"/>','<g font-family="sans-serif" fill="#162427">',
       f'<text x="36" y="30" font-size="18">{title}</text>']
    for i in range(6):
        y=350-60*i
        s.append(f'<path d="M60 {y}H700" stroke="#ddd"/><text x="12" y="{y+5}">{20*i}%</text>')
        s.append(f'<text x="{50+i*128}" y="375">{x.max()*20*i:.1f}</text>')
    for (label,values),c in zip(series.items(),colors):
        pts=[(60+640*i/x.max(),350-300*j) for i,j in zip(x,values)]
        coord=' '.join(f'{a:.3f},{b:.3f}' for a,b in pts)
        s.append(f'<polyline points="{coord}" fill="none" stroke="{c}" stroke-width="2"/>')
        s.extend(f'<circle cx="{a}" cy="{b}" r="3" fill="{c}"/>' for a,b in pts)
        s.append(f'<text x="{25+180*list(series).index(label)}" y="438" fill="{c}">{label}</text>')
    s.append('<text x="270" y="407">Review budget (%)</text></g></svg>')
    path.write_text(''.join(s))

def historical(o):
    pc.score(o)
    b=pd.read_csv(o/'fig4b.csv')
    chart(o/'diagnostic.svg','PC cost vs replacement targets only (original y labels unavailable)',b.equal,
          {'majority':b.majority/29,'strongest':b.strongest/29,'dense':b.dense_hits/b.dense_n})
def revised(o):
    budget.score(o)
    a=pd.read_csv(o/'curve.csv').query("policy=='P1'")
    b=a[a.method=='source']
    chart(o/'budget.svg','Held-out 29: time coverage vs same-region P1 localization',b.cap,
          {'dense':b.dense_hit/b.dense_n,'P1 time':b.retained/b.refs,'P1 local':b.graded/b.refs,
           'uniform dense':a[a.method=='uniform'].dense_hit/b.dense_n.values})
def clusters(o):
    subprocess.run(['cc','-shared','-O3','-fPIC','dtw.c','-o','.band.so'],check=True)
    cluster.group(o)

if __name__=='__main__':
    if not __debug__:raise SystemExit('run without optimization')
    cmds={'E11':historical,'E12':revised,'E13':windows.score,'E14':clusters,'E15':mechanics.score}
    for name in sys.argv[1:] or cmds:
        start=time.monotonic()
        o=Path('results')/name
        o.mkdir(parents=True,exist_ok=True)
        cmds[name](o)
        hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(o.iterdir()) if p.suffix in ['.npy','.csv','.svg']}
        record=dict(files=hashes,seconds=time.monotonic()-start)
        (o/'run.json').write_text(json.dumps(record,indent=2))
        print(name,record['seconds'],'seconds',flush=True)
