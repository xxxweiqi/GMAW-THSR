"""Read-only verification of all ten selected V3 checkpoints on their held-out folds."""
import sys, json,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from launch import v, exp, torch, np
from runner_v3 import read,save_csv
root=v.ROOT/'data/thermal_v3'
src=root/'V3_2bbc2b3d7d8d'
out=root/'paired_42_20261219'
new=out/'runs'
@torch.no_grad()
def verify():
    assert read(out/'status.json')['phase']=='complete'
    rows,base,data=exp.read_data()
    records=[]
    for f in range(1,6):
        rr,ids=exp.split(rows,f)
        for m in ('M1','M2'):
            folder=(src if f<3 else new)/f'fold{f}_{m}_42'
            meta=read(folder/'config.json')
            best=torch.load(str(folder/'best.pt'),map_location='cpu')
            assert best['config']==meta and best['epoch']==read(folder/'complete.json')['best_epoch']
            x,mode,norm=exp.inputs(rr,base,data,m,42)
            assert meta['normalization']==norm
            net,_,_=exp.model(m,mode,42,None)
            net.load_state_dict(best['model'],strict=True)
            net.eval()
            for part in ('val','test'):
                pred=v.predict(net,x,ids[part],mode).sigmoid().numpy()
                with (folder/f'predictions_{part}.csv').open(encoding='utf-8-sig') as fh:
                    orig=list(csv.DictReader(fh))
                assert [r['sample_id'] for r in orig]==[rr[i]['sample_id'] for i in ids[part].tolist()]
                a=np.array([float(r['p_undercut']) for r in orig])
                cutoff=read(folder/'threshold.json')['threshold']
                rec=dict(fold=f,model=m,part=part,n=len(a),epoch=best['epoch'],max_abs=float(abs(pred-a).max()),
                    flips=int(((pred.astype(float)>=cutoff)!=(a>=cutoff)).sum()))
                print(rec,flush=True)
                records.append(rec)
            del net,best,x
    save_csv(out/'replay.csv',records)
if __name__=='__main__':
    with v.exclusive(root/'v3.lock'):
        verify()

