"""Resample validation welds as clusters. Conditional on trained weights and fixed thresholds."""
import sys
from pathlib import Path
sys.path[:0]=[str(Path(__file__).absolute().parent),str(Path(sys.prefix)/'Lib/site-packages')]
from sample80_report import ROOT,read,table,save
import numpy as np

def weighted_metrics(y,p,z,w):
    order=np.argsort(-p,kind='stable')
    ends=np.r_[p[order][1:]!=p[order][:-1],True]
    ap=[]
    f=[]
    for i in range(0,len(w),250):
        weight=w[i:i+250]
        ranks=weight[:,order]
        hit=(ranks*y[order]).cumsum(1)[:,ends]
        mass=ranks.cumsum(1)[:,ends]
        prec=hit/np.maximum(mass,1)
        ap.append((prec*np.diff(hit,axis=1,prepend=0)).sum(1)/hit[:,-1])
        tp=(weight*(y*z)).sum(1)
        tn=(weight*((1-y)*(1-z))).sum(1)
        err=weight.sum(1)-tp-tn
        f.append(tp/(2*tp+err)+tn/(2*tn+err))
    return np.concatenate(ap),np.concatenate(f)

def intervals(root):
    summary=table(root/'summary.csv')
    seeds=sorted({r['seed'] for r in summary})
    out=[]
    for seed in seeds:
        samples={}
        keys=None
        for r in summary:
            if r['seed']!=seed:
                continue
            g=r['group']
            preds=table(root/(g+'_'+seed)/'predictions_val.csv')
            k=[(q['sample_id'],q['seam_id'],int(q['y'])) for q in preds]
            if keys is None:
                keys=k
                y=np.array([q[2] for q in k])
                seams,idx=np.unique([q[1] for q in k],return_inverse=True)
                assert len(seams)==15
                random=np.random.default_rng(42)
                counts=random.multinomial(len(seams),np.full(len(seams),1/len(seams)),size=5000)
                w=np.vstack((np.ones(len(y),int),counts[:,idx]))
                w=w[(w*y).sum(1)>0]
            assert k==keys
            p=np.array([float(q['p_undercut']) for q in preds])
            z=np.array([int(q['predicted']) for q in preds])
            vals=weighted_metrics(y,p,z,w)
            assert abs(vals[0][0]-float(r['ap']))<1e-7 and abs(vals[1][0]-float(r['macro_f1']))<1e-7
            samples[g]=vals
        for g in ('M1','M3','M0'):
            if g not in samples or 'M2' not in samples:
                continue
            for i,metric in enumerate(['AP','Macro-F1']):
                d=100*(samples['M2'][i]-samples[g][i])
                lo,hi=np.percentile(d[1:],[2.5,97.5])
                out.append(dict(contrast='M2 - '+g,seed=seed,metric=metric,delta_pp=d[0],
                                lower_pp=lo,upper_pp=hi,valid_draws=len(d)-1,unit='validation weld'))
                print(g,metric,'delta %.3f pp, paired cluster interval [%.3f, %.3f]'%(d[0],lo,hi))
    save(root/'validation_intervals.csv',out)

if __name__=='__main__':
    intervals(ROOT/read(ROOT/'status.json')['directory'])
