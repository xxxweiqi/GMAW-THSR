"""Read the original prediction files. No model loading or training."""
from pathlib import Path
import hashlib,json
import pandas as pd
import numpy as np
out=Path(__file__).resolve().parent
d=out.parents[2]/'data'
v2=d/'thermal_v2/mixed_42'
r=v2/'run_602800d60a8f64ea_1eeda668_imagenet'
v3=d/'thermal_v3/V3_2bbc2b3d7d8d'
extra=d/'thermal_v3/paired_42_20261219/runs'
hashes={}
def verified(p):
    hashes[p.relative_to(d.parent).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    return p
def read(p):return pd.read_csv(verified(p),float_precision='round_trip',encoding='utf-8-sig')
def cfg(p):return json.loads(verified(p).read_text(encoding='utf-8-sig'))
def norm(x):return x.set_index('sample_id').sort_index()
f=norm(read(v2/'training_manifest.csv'))
k=['seam_id','label','a','b']
sp=norm(read(v3/'split.csv'))
pd.testing.assert_frame_equal(sp,norm(read(extra/'split.csv')))
pd.testing.assert_frame_equal(f[k],sp[k])
assert len(sp)==2100 and sp.index.is_unique and (sp.b-sp.a).eq(10000).all()
assert f.groupby('split').seam_id.nunique().eq(15).all()
assert sp.filter(regex='fold_').eq('test').sum(axis=1).eq(1).all()
rows=[]
def collect(folder,protocol,run,model,test):
    c=cfg(folder/'config.json')
    assert c['group']==model and c['trainable']==13091814
    assert c['seed']==(42 if protocol=='V3' else run)
    if protocol=='V3':
        log=verified(folder/'experiment_log.yaml').read_text(encoding='utf-8-sig')
        assert all(t in log for t in ('completed_exploratory','test_results_seen_before_changes: true','next_independent_validation_required: true'))
        assert c['normalization']['feature']==model
        for role,ids in c['seams'].items():assert sorted(ids)==sorted(sp.loc[sp[f'fold_{run}']==role,'seam_id'].unique())
    th=cfg(folder/'threshold.json')
    assert th['split']=='val'
    def check(filename):
        x=norm(read(folder/filename))
        assert x.index.equals(test.index) and x.seam_id.equals(test.seam_id)
        assert (x.y==test.label.eq('Undercut')).all()
        assert (x.predicted==x.p_undercut.ge(th['threshold'])).all()
        return x
    x=check('predictions_test.csv')
    if protocol=='V3' and model=='M2':
        for a in ('H2','H3'):x[a]=check(f'diagnostic_{a}.csv').p_undercut
    rows.append(x.assign(protocol=protocol,run=run,model=model,threshold=th['threshold']).reset_index())
for seed in [17,42,73]:
    for m in ['M1','M2']:collect(r/f'{m}_{seed}','V2',seed,m,f[f.split=='test'])
for fold in range(1,6):
    key=f'fold_{fold}'
    assert sp.groupby('seam_id')[key].nunique().eq(1).all()
    assert sp.groupby(key).seam_id.nunique().to_dict()==dict(train=9,val=3,test=3)
    for m in ['M1','M2']:collect((v3 if fold<=2 else extra)/f'fold{fold}_{m}_42','V3',fold,m,sp[sp[key]=='test'])
z=pd.concat(rows,ignore_index=True)
print(z.groupby(['protocol','model']).y.agg(['size','sum']))
z.to_csv(out/'source/predictions.csv',index=False)
b=read(extra.parent/'analysis/bootstrap.csv')
assert len(b)==5000
b.to_csv(out/'source/bootstrap.csv',index=False)
sp.assign(v2=f.split).to_csv(out/'source/splits.csv')
ref=read(extra.parent/'analysis/fold_pairs.csv')
ref.to_csv(out/'source/reference_v3.csv',index=False)
read(r/'summary.csv').to_csv(out/'source/reference_v2.csv',index=False)
(out/'audit/original_sha256.json').write_text(json.dumps(hashes,indent=2),encoding='utf8')


