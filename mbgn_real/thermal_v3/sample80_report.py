"""Audit predictions and compute paired validation metrics. Python 3 standard library only."""
import csv, json, math, hashlib, itertools, statistics
from collections import Counter, defaultdict
from pathlib import Path
ROOT=Path(__file__).absolute().parents[2]/'data/thermal_v3/sample80'

def read(p):
    return json.loads(p.read_text(encoding='utf8'))

def table(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def save(p,rows):
    if not rows:
        return
    tmp=p.with_suffix('.partial')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(p)

def ranks(rows):
    # Score ties share precision at the tied block's end and half the AUROC credit.
    t=0
    seen=0
    ap=0.
    wins=0.
    prob=lambda r:float(r['p_undercut'])
    for p,vals in itertools.groupby(sorted(rows,key=prob,reverse=True),key=prob):
        chunk=list(vals)
        positive=sum(int(r['y']) for r in chunk)
        wins+=(len(chunk)-positive)*(t+positive*.5)
        seen+=len(chunk)
        t+=positive
        ap+=positive*t/seen
    return ap/t if t else None,wins,t*(seen-t)

def scores(rows):
    conf=Counter((int(r['y']),int(r['predicted'])) for r in rows)
    tn,fp,fn,tp=[conf[key] for key in ((0,0),(0,1),(1,0),(1,1))]
    ap,wins,pairs=ranks(rows)
    grouped=defaultdict(list)
    for r in rows:
        grouped[r['seam_id']].append(r)
    by=[ranks(g) for g in grouped.values()]
    return dict(n=len(rows),positive=tp+fn,ap=ap,auc=wins/pairs,
                within_auc=sum(a[1] for a in by)/sum(a[2] for a in by),
                macro_f1=tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn),accuracy=(tp+tn)/len(rows),
                recall=tp/(tp+fn),precision=tp/max(tp+fp,1),fpr=fp/(fp+tn),
                tp=tp,fp=fp,fn=fn,tn=tn)

def audit(run):
    split=table(run/'split.csv')
    conf=read(run/'protocol.json')
    assert hashlib.sha256((run/'split.csv').read_bytes()).hexdigest()==conf['split_hash']
    assert len(split)==len({r['sample_id'] for r in split})==2100
    train=[r for r in split if r['split']=='train']
    val=[r for r in split if r['split']=='val']
    assert len(train)==1680 and len(val)==420
    assert {r['seam_id'] for r in train}=={r['seam_id'] for r in val}
    overlap={r['sample_id'] for r in val if any(
        q['seam_id']==r['seam_id'] and min(int(r['b']),int(q['b']))>max(int(r['a']),int(q['a'])) for q in train)}
    assert overlap=={r['sample_id'] for r in table(run/'overlap.csv') if int(r['shared_points'])}
    print('Train / validation / overlapping:',len(train),len(val),len(overlap))
    stats=[]
    evidence={}
    for metric in table(run/'summary.csv'):
        g,s=metric['group'],metric['seed']
        folder=run/(g+'_'+s)
        assert read(folder/'config.json')['identity']==conf['identity']
        assert (folder/'best.pt').is_file() and (folder/'experiment_log.yaml').is_file()
        assert not (folder/'predictions_test.csv').exists()
        preds=table(folder/'predictions_val.csv')
        assert [(p['sample_id'],p['seam_id'],int(p['y'])) for p in preds]==[
                (r['sample_id'],r['seam_id'],int(r['label']=='Undercut')) for r in val]
        cut=float(metric['threshold'])
        assert all(0<=float(p['p_undercut'])<=1 and int(p['predicted'])==int(float(p['p_undercut'])>=cut) for p in preds)
        history=table(folder/'history.csv')
        assert int(metric['best_epoch'])==int(min(history,key=lambda r:float(r['val_loss']))['epoch'])
        for subset,rows in [('all',preds),('no_short_overlap',[p for p in preds if p['sample_id'] not in overlap])]:
            res=scores(rows)
            if subset=='all':
                for k in ('ap','auc','macro_f1','accuracy','precision','recall','within_auc','fpr'):
                    assert math.isclose(res[k],float(metric[k]),abs_tol=1e-7),(k,res[k],metric[k])
            stats.append(dict(group=g,seed=s,subset=subset,best_epoch=metric['best_epoch'],threshold=cut,**res))
            evidence[g,s,subset]=res
            print(g,s,subset,'AP %.4f F1 %.4f ACC %.4f Recall %.4f FPR %.4f'%(res['ap'],res['macro_f1'],res['accuracy'],res['recall'],res['fpr']))
    save(run/'validation_audit.csv',stats)
    deltas=[]
    for (g,s,sub),a in evidence.items():
        if g=='M2':
            for baseline in ('M1','M3','M0'):
                b=evidence.get((baseline,s,sub))
                if b:
                    deltas.append(dict(contrast='M2 - '+baseline,seed=s,subset=sub,
                                       **{k:a[k]-b[k] for k in a if k not in ('n','positive')}))
    save(run/'paired_deltas.csv',deltas)
    return stats

if __name__=='__main__':
    audit(ROOT/read(ROOT/'status.json')['directory'])
