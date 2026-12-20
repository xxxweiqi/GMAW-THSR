"""Read-only V3 checks. Scratch resampling data never enter the training tree."""
import sys, tempfile, json, csv, itertools
from pathlib import Path
here=Path(__file__).absolute().parent
sys.path[:0]=[str(here),str(Path(sys.prefix)/'Lib/site-packages')]
import numpy as np
import zipfile
sys.path.append(str(Path(sys.prefix).parent/'d2l/Lib/site-packages'))
from analysis_v3 import report,write,load
import native_features as native

def check_stats(folder):
    summary=[]
    for f,group,seed in itertools.product(range(1,6),['M2','M1'],[42,17]):
        scores=dict(ap=.5,auc=.5,fpr=.5,precision=.5,recall=.5,within_auc=.5,macro_f1=.5)
        summary.append(dict(fold=f,group=group,seed=seed,**scores))
        p=folder/('fold%d_%s_%d'%(f,group,seed))
        p.mkdir()
        write(p/'predictions_test.csv',[dict(sample_id=i,seam_id=i//2,y=int(i==1 or i==3),p_undercut=.5) for i in range(6)])
        write(p/'per_seam.csv',[dict(seam=i,**scores) for i in range(3)])
    write(folder/'summary.csv',summary)
    report(folder)
    pair=load(folder/'paired_summary.csv')[0]
    assert float(pair['ap_upper'])==float(pair['ap_lower'])==float(pair['ap'])==0.
    print('Matched 5-fold bootstrap with one negative-only weld per fold passed')

def check_filters():
    # Known step at 0.7 s before the first anchor, then one across a block boundary.
    x=np.r_[np.zeros(800000),np.ones(200000)]
    y=np.ones(600000)
    def chunks(name):
        for sig in (x,y):
            yield sig*12000 if name=='watts' else np.ones(len(sig))
    original=native.chunks
    try:
        native.chunks=chunks
        stops=np.array([900000,1000000,1010000,1500000])
        z,b,h=native.extract('watts','ones',stops,1600000)
        truth=1-np.exp(-(stops[:,None]-800000)/100000/np.array([.05,.1,3.]))
        np.testing.assert_allclose(z,truth,atol=1e-8)
        np.testing.assert_allclose(b,np.minimum(1,(stops[:,None]-800000)/np.array([30000,70000,150000,300000])))
        assert not h.any()
    finally:
        native.chunks=original
    print('Native controls: exact step and block boundary passed')

def check_run(root):
    state=json.loads((root/'status.json').read_text('utf8'))
    run=root/state['directory']
    rows=load(run/'split.csv')
    protocol=json.loads((run/'protocol.json').read_text('utf8'))
    assert len(protocol['jobs'])==len(set(map(tuple,protocol['jobs'])))
    print('Jobs:',len(protocol['jobs']),'Rows:',len(rows))
    for fold in range(1,6):
        k='fold_'+str(fold)
        ids=[{r['seam_id'] for r in rows if r[k]==s} for s in ['train','val','test']]
        assert list(map(len,ids))==[9,3,3] and len(set.union(*ids))==15
    p=run/('fold%d_%s_%d'%(state['fold'],state['group'],state['seed']))
    if (p/'last.pt').exists():
        with zipfile.ZipFile(p/'last.pt') as archive:
            assert archive.testzip() is None
            meta=archive.read(next(k for k in archive.namelist() if k.endswith('data.pkl')))
            assert all(k.encode() in meta for k in [protocol['identity'],'optimizer','amp','model','history'])
        print('Checkpoint CRC and identity passed:',p.name)
    print('Test and train welds disjoint in all folds')

if __name__=='__main__':
    for path in here.glob('*.py'):
        compile(path.read_text('utf8'),str(path),'exec')
    with tempfile.TemporaryDirectory(dir=str(here.parents[1]/'data/thermal_v3'),prefix='test_only_') as d:
        check_stats(Path(d))
    check_filters()
    check_run(here.parents[1]/'data/thermal_v3')
