"""Scores use fixed, unweighted samples. Undefined values are JSON null."""
import numpy as np
import pandas as pd


def divide(a,b):
    return float(a/b) if b else None


def curves(y,p):
    y = np.asarray(y)
    p = np.asarray(p,dtype=float)
    if not len(y) or not np.isin(y,[0,1]).all() or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError('Invalid predictions')
    ix = np.argsort(-p,kind='stable')
    end = np.flatnonzero(np.r_[np.diff(p[ix])!=0,True])
    tp = np.cumsum(y[ix])[end]
    fp = end+1-tp
    pos,neg = tp[-1],fp[-1]
    precision = tp/(end+1)
    recall = tp/pos if pos else np.full(len(tp),np.nan)
    fpr = fp/neg if neg else np.full(len(fp),np.nan)
    return pd.DataFrame(dict(threshold=p[ix][end],precision=precision,recall=recall,
                             fpr=fpr,f1=2*tp/(end+1+pos)))


def validation_threshold(frame):
    if set(frame.role) != {'val'} or frame.label.nunique()!=2:
        raise ValueError('Threshold selection needs both validation classes')
    c = curves(frame.label,frame.probability)
    # Descending thresholds: conservative tie break.
    return float(c.threshold.iloc[np.argmax(c.f1.to_numpy())])


def scores(y,p,threshold):
    y,p = np.asarray(y),np.asarray(p)
    c = curves(y,p)
    pred = p>=threshold
    tn,fp,fn,tp = [int(k) for k in np.bincount(2*y.astype(int)+pred,minlength=4)]
    both = bool(tp+fn and tn+fp)
    f1 = divide(2*tp,2*tp+fp+fn) if tp+fn else None
    macro = (f1+divide(2*tn,2*tn+fp+fn))/2 if both else None
    auc = None
    if both:
        r = np.r_[0.,c.recall]
        auc = float(np.dot(np.diff(np.r_[0.,c.fpr]),(r[:-1]+r[1:])/2))
    return dict(n=len(y),threshold=float(threshold),accuracy=(tn+tp)/len(y),
                precision=divide(tp,tp+fp),recall=divide(tp,tp+fn),undercut_f1=f1,macro_f1=macro,
                specificity=divide(tn,tn+fp),fpr=divide(fp,tn+fp),auroc=auc,
                ap=float(np.dot(c.precision,np.diff(np.r_[0.,c.recall]))) if tp+fn else None,
                brier=float(np.mean((p-y)**2)),confusion=[[tn,fp],[fn,tp]])


def frame_report(df,threshold):
    def pair(x):
        return {k:scores(x.label,x.probability,t) for k,t in [('fixed',.5),('selected',threshold)]}
    return dict(overall=pair(df),by_seam={s:pair(x) for s,x in df.groupby('seam_id')})
