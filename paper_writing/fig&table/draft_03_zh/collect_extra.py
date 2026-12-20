from pathlib import Path
import pandas as pd
import json
o=Path(__file__).resolve().parent/'source'
d=o.parents[3]/'data'
hist=[];vals=[]
for fold in range(1,6):
    for m in ['M1','M2']:
        path=d/'thermal_v3'/('V3_2bbc2b3d7d8d' if fold<3 else 'paired_42_20261219/runs')/f'fold{fold}_{m}_42'
        t=json.loads((path/'threshold.json').read_text(encoding='utf-8-sig'))
        h=pd.read_csv(path/'history.csv')
        hist.append(h.assign(fold=fold,model=m,selected=t['epoch']))
        v=pd.read_csv(path/'predictions_val.csv',float_precision='round_trip')
        assert (v.p_undercut.ge(t['threshold'])==v.predicted).all()
        vals.append(v.assign(run=fold,model=m,threshold=t['threshold']))
pd.concat(hist).to_csv(o/'training.csv',index=False)
pd.concat(vals).to_csv(o/'validation.csv',index=False)
p=d/'thermal_v4/diagnostics/run_20261218_230734_647895/overfit'
pd.concat([pd.read_csv(p/f'{s}_windows.csv',usecols=['sample_id','label','best_p','last_p']).assign(split=s) for s in ['train','val']]).to_csv(o/'replay.csv',index=False)

