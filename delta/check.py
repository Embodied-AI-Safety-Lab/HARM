from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
from xml.etree import ElementTree as ET
if not __debug__:raise SystemExit(1)
def get(i,k):
    return pd.read_csv(Path('results')/('E'+str(i))/(k+'.csv'))
def exact(v,w):
    np.testing.assert_array_equal(np.asarray(v),w)
for i in range(11,16):
    d=Path('results')/f'E{i}'
    f=json.loads((d/'run.json').read_text())['files']
    assert len(f)>0
    for k,h in f.items():
        assert hashlib.sha256((d/k).read_bytes()).hexdigest()==h,k
        if k.endswith('.svg'):ET.parse(d/k)
a=get(11,'table_iv')
exact(a.n,[29,29,29,25])
np.testing.assert_allclose(a[['rho','tau_b']],[[.872,.709],[.932,.778],[.674,.488],[.339,.224]],rtol=0,atol=.0005)
v=get(11,'video_pc')
exact(v[['n','pool','top1','top3']],[[307,498,155,250],[307,498,100,165]])
v0=pd.read_csv('expected/video_pc.csv.gz')
assert len(v0)==len(get(11,'video_rank'))==len(get(11,'video_rank').merge(v0,validate='1:1'))==1842
a=get(11,'fig4a')
for _,z in a.groupby('alignment'):
    exact(z.set_index('cue').loc[['sweep','translation','rotation'],['top1','top3']],[[20,29],[20,26],[19,28]])
b=get(11,'fig4b')
exact(b.cells,[73,115,156])
assert len(get(11,'peak_diagnostic'))==783 and get(11,'fig4b_units').group.nunique()==29
assert abs(b.weighted.iloc[-1]-.2715)<.00005
r=get(12,'ranking').query("method=='source'")
p=pd.read_csv('expected/plan.csv.gz')
assert len(r)==len(p)==3212
j=r.merge(p,on=['work','rank'],validate='1:1')
assert len(j)==3212 and abs(j.start_x-j.start_y).max()<1e-6
a=get(12,'curve')
assert len(a)==92 and len(get(12,'budgets'))==29*92
for _,f in a.groupby(['method','policy']):
    for k in ['seconds','dense_hit','retained','graded','exclusive']:assert f[k].is_monotonic_increasing
    assert (f.exclusive<=f.graded).all() and (f.graded<=f.same_region).all() and (f.same_region<=f.retained).all()
for cap,h,t,g,e,y in [(.269,3731,176,91,89,12),(35/74,4429,214,102,100,19),(1.,4745,228,102,100,19)]:
    q=a[(a.method=='source')&np.isclose(a.cap,cap)].sort_values('policy')
    exact(q[['dense_n','dense_hit','refs','retained','graded','exclusive']],[[4752,h,230,t,g,e],[4752,h,19,y,0,0]])
assert len(get(12,'outside'))==7 and len(get(12,'random100'))==100
n=get(12,'nearest61')
assert len(n)==495 and n.matched.sum()==139
exact(get(13,'archive_counts').iou05,[6,462,459,6,459])
s=get(13,'synthetic_cases')
assert len(s)==400 and (s.hits<=s.n).all() and s.union_fraction.between(0,1).all()
assert len(get(13,'synthetic_truth'))==56
assert (s[s.n==0].hits==0).all()
exact(get(13,'mechanism').query("endpoint=='iou50'").hits,[8,55,56,8,56])
def canonical(p):return pd.factorize(np.load(p,allow_pickle=False))[0]
exact(canonical('results/E14/partition.npy'),canonical('expected/partition.npy'))
c=get(14,'clusters')
assert c['size'].sum()==190550 and c['nunique'].sum()==62927 and len(get(14,'coarse'))==64
np.testing.assert_allclose(get(14,'sampling').query("kind=='archived_r2' and spec=='X2_LITE'").covered,[873,696,626.26],rtol=0,atol=1e-6)
assert len(get(15,'analytic'))==72
print('PASS E11-E15 scoped: PC support, 1842 video cells, native regions, costs, plan, local events, synthetic mechanism, all partitions and analytics')
