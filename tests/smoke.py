"""After install, run .venv/bin/python -B tests/smoke.py."""
from pathlib import Path
import sys,json,tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'harm'))
from engine import *
from paired import sets
from market import corpus
d=pd.read_csv(ROOT/'examples/demo.csv')
model=ROOT/'models/example.json'
p=audit(model,d)[0]
d.iloc[:,1:]*=.5
q=audit(model,d)[0]
assert .40<q['peak']/p['peak']<.60
try:audit(model,d.drop(columns=d.columns[2]))
except ValueError:pass
else:raise AssertionError('missing joint accepted')
d.iloc[:,1:]=0
assert audit(model,d)[0]['P1']==4
a,b=sets()
z,c=corpus()
assert len(z)>z.variant.nunique() and not set(z[z.pool.eq('calibration')].block)&set(z[z.pool.eq('evaluation')].block)
assert grade(c[c.variant.isin(z[z.spec=='A2_ULTRA'].variant)]).tolist()==[4]*520
print('PASS: perturbation, invalid layout, static U, family split, duplicated content, A2 U')
