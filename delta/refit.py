"""Optional scikit-learn retraining from processed channels (fixed fold settings)."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
H=Path(__file__).resolve().parent.parent
if not (H/'harm').exists():H=H/'HARM'
sys.path.insert(0,str(H/'harm'))
from vision import inputs,predict,order,read

def main():
    z,x,ok=inputs()
    ref=read('video_targets')
    assert not ref.duplicated(['group','region','phase']).any()
    pred=np.full(len(z),np.nan)
    for fold,leaves in enumerate([10,5,5,5,10]):
        train=z.fold.ne(fold)&ok
        test=z.fold.eq(fold)&ok
        assert not set(z.family[train])&set(z.family[test])
        a=ref[ref.group.isin(z.group[train])]
        peak=a.loc[a.groupby('group').v.idxmax()].set_index('group')
        t=z[train]
        y=t.region.eq(t.group.map(peak.region))&(t.phase_bin-t.group.map(peak.phase)).abs().le(2)&t.group.map(peak.v).ge(1.5)
        classifier=HistGradientBoostingClassifier(max_leaf_nodes=leaves,max_iter=60,learning_rate=.08,l2_regularization=2,early_stopping=False,random_state=20261213)
        classifier.fit(x[train],y)
        pred[test]=classifier.predict_proba(x[test])[:,1]
    out={i:order(pred[g.index]) for i,g in z.groupby('group')}
    baseline=predict()
    print('groups',len(out),'order differences',sum(out[j]!=baseline[j] for j in out))
    assert out==baseline
if __name__=='__main__':main()
