"""Independent checks on persisted tables. No training."""
import hashlib
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy.signal import sosfilt
from common import CFG, META, REP, SEQ, ELEC, SPLIT, save, dump, sha
from compute_thermal import channels, Z, RECT, SHORT, FEATURES


def independent(item):
    # Recompute with a second-order section in different block sizes. Direct
    # slicing checks rectangular and short powers independently of prefix sums.
    s,x=item
    cache=ELEC.parent/'checks'
    cache.mkdir(exist_ok=True)
    file=cache/(s+'.csv')
    record=file.with_suffix('.json')
    key=sha(Path(__file__))+hashlib.sha256(x[['frame_id','a','b']+FEATURES].to_numpy().tobytes()).hexdigest()
    for ch in ['current','voltage']:
        key+=sha(ELEC/f'{s}_{ch}.json')
    if record.exists() and file.exists():
        stored=json.loads(record.read_text())
        if stored['key']==key and stored['sha']==sha(file):
            return stored
    i,u=channels(s)
    n=len(i)
    a,b=x.a.to_numpy(),x.b.to_numpy()
    assert (a>=750000).all() and (b<=n).all() and (b-a==10000).all()
    expected=np.empty((len(x),13))
    windows=[]
    for j,(lo,hi) in enumerate(zip(a,b)):
        sig=np.stack([i[lo:hi],u[lo:hi]])
        windows.append(hashlib.sha256(sig).hexdigest())
        q=sig[0]*sig[1]
        expected[j,8]=q.mean()
        expected[j,9:]=q.reshape(4,-1).mean(1)
        p=i[lo-150000:lo]*u[lo-150000:lo]
        expected[j,4:8]=[p[-w:].mean() for w in (15000,35000,75000,150000)]
    for j,tau in enumerate((.15,.35,.75,1.5)):
        decay=np.exp(-1e-5/tau)
        coef=[[1-decay,0,0,1,-decay,0]]
        zi=np.array([[i[0]*u[0]*decay/12000,0.]])
        for k in range(0,n,786431):
            hi=min(n,k+786431)
            z,zi=sosfilt(coef,i[k:hi]*u[k:hi]/12000,zi=zi)
            idx=(a>k)&(a<=hi)
            expected[idx,j]=z[a[idx]-k-1]
    obtained=x[FEATURES].to_numpy(dtype=float)
    err=np.abs(expected-obtained)
    np.testing.assert_allclose(obtained,expected,rtol=2e-9,atol=2e-10)
    save(pd.DataFrame(dict(frame_id=x.frame_id,seam_id=s,signal_sha256=windows)),file)
    result=dict(key=key,sha=sha(file),seam=s,frames=len(x),max_z_error=float(err[:,:4].max()),
                max_W_error=float(err[:,4:].max()))
    dump(record,result)
    return result


def check_features(f):
    with ThreadPoolExecutor(3) as pool:
        errors=list(pool.map(independent,f[f.valid].groupby('seam_id')))
    windows=pd.concat([pd.read_csv(ELEC.parent/'checks'/(r['seam']+'.csv')) for r in errors])
    assert windows.frame_id.is_unique and set(windows.frame_id)==set(f.frame_id[f.valid])
    assert windows.groupby('signal_sha256').seam_id.nunique().max()==1
    return dict(checked=sum(r['frames'] for r in errors),max_z_error=max(r['max_z_error'] for r in errors),
                max_power_error_W=max(r['max_W_error'] for r in errors),cross_seam_signal_duplicates=0)


def validate():
    f=pd.read_csv(META/'frame_manifest.csv',low_memory=False)
    folds=pd.read_csv(META/'folds.csv').set_index('seam_id')
    signals=pd.read_csv(META/'signals.csv')
    v=f[f.valid]
    assert f.frame_id.tolist()==list(range(len(f))) and len(v)>0
    assert v.verification.eq('decoded_audit').all()
    assert v.image_ok.all() and v.indexed.all() and v.status.eq('detected').all()
    assert v.label.isin([0,1]).all() and not v.duplicate.any()
    assert np.isfinite(v[FEATURES].to_numpy()).all()
    assert v[FEATURES].ge(0).all().all()
    assert v.raw_label.map({'正常':0,'咬边':1,'咬边,咬边':1}).equals(v.label)
    for s,x in f[f.aligned].groupby('seam_id'):
        den=int(x.ms.max()-x.ms.min())
        num=(x.ms-x.ms.min())*(x.n-1)
        assert (x.b==(num+den-1)//den).all() and (x.b-x.a==10000).all()
        assert ((x.b-1)*den<num).all() and (num<=x.b*den).all()
        assert x.b.iloc[0]==0 and x.b.iloc[-1]==x.n.iloc[-1]-1
    for key in ['raw_pixel_sha256','crop_pixel_sha256','raw_sha256','crop_sha256','frame_path']:
        assert v[key].notna().all() and v.groupby(key).seam_id.nunique().max()==1,key
    assert signals.groupby('sha256').seam_id.nunique().max()==1
    checks=check_features(f)
    sets=[]
    for length in [1,4,8,16]:
        x=pd.read_csv(SEQ/f'sequence_L{length:02}.csv',dtype={'history_qc':str})
        assert len(x)>0 and x.anchor.is_unique
        ids=x.anchor.to_numpy()[:,None]+np.arange(1-length,1)
        assert (ids[:,0]==x['first']).all() and ids.min()>=0 and ids.max()<len(f)
        assert f.valid.to_numpy()[ids].all()
        for key in ['seam_id','segment_id']:
            assert (f[key].to_numpy()[ids]==x[key].to_numpy()[:,None]).all()
        dt=np.diff(f.ms.to_numpy()[ids],axis=1)
        assert ((dt>0)&(dt<=CFG['max_frame_gap_ms'])).all()
        assert (f.label.to_numpy()[ids[:,-1]]==x.label).all()
        assert (f.event_id.fillna('').to_numpy()[ids[:,-1]]==x.event_id.fillna('')).all()
        links=f.valid&f.dt_ms.between(1,CFG['max_frame_gap_ms'])
        expected=f.valid if length==1 else f.valid.shift(length-1,fill_value=False)&links.rolling(length-1).sum().eq(length-1)
        assert np.array_equal(np.flatnonzero(expected),x.anchor)
        sets.append(set(x.anchor))
        checks[f'L{length}']=len(x)
        if length==8:
            main=x
    shared=pd.read_csv(SEQ/'common_anchors.csv')
    assert len(shared)>0 and shared.frame_id.is_unique and set.intersection(*sets)==set(shared.frame_id)
    checks['common']=len(shared)
    test=[]
    for j in range(1,6):
        col=f'fold_{j}'
        unions=[]
        for role,size in [('train',9),('val',3),('test',3)]:
            x=pd.read_csv(SPLIT/col/(role+'.csv'),dtype={'history_qc':str})
            assert len(x)>0 and x.seam_id.nunique()==size
            assert x.seam_id.map(folds[col]).eq(role).all()
            pd.testing.assert_frame_equal(x,main[main.seam_id.map(folds[col])==role].reset_index(drop=True))
            unions.extend(x.sample_id)
            if role=='test':
                test.extend(x.sample_id)
        assert sorted(unions)==sorted(main.sample_id)
    assert sorted(test)==sorted(main.sample_id)
    events=pd.read_csv(META/'event_manifest.csv')
    onset=f.label.eq(1)&(f.label.shift().ne(1)|f.seam_id.ne(f.seam_id.shift()))
    assert onset.sum()==len(events) and events.frames.sum()==f.label.eq(1).sum()
    assert events.hits_8.sum()==main.label.sum()
    checks.update(status='passed',folds=5,cross_split_seams=0,cross_seam_duplicate_pixels=0,
                  cross_split_source_overlap=0,future_samples=0,invalid_windows=0,
                  max_rounding_us=float(v.rounding_us.max()),verified_welds=v.seam_id.nunique())
    return checks


if __name__=='__main__':
    import sys
    if not __debug__:
        raise RuntimeError('Validation requires assertions')
    if '--candidate' in sys.argv:
        print(check_features(pd.read_csv(META/'frame_manifest.csv',low_memory=False)))
    else:
        print(validate())
