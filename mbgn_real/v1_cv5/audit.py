"""Fail on selection, event, token, cross-fold or payload inconsistencies."""
from collections import Counter
import hashlib
import json

import numpy as np
import pandas as pd

from .dataset import V1Fold
from .prepare import PLAN, Z, require, save, dump, sha, HERE
from .sample import samples


def read(path):
    return pd.read_csv(path, keep_default_na=False, float_precision="round_trip")


def event_audit(f, x):
    # Reconstruct identities on the ORIGINAL timeline, before removing any frames.
    pos = f.label.eq(1)
    prior = pos.groupby(f.seam_id).shift(fill_value=False)
    no = (pos & ~prior).groupby(f.seam_id).cumsum()
    expected = (f.seam_id + "_E" + no.astype(str).str.zfill(3)).where(pos,"")
    require(f.event_id.eq(expected).all(),"event numbering")
    hits = x[x.label==1].event_id.value_counts()
    e = f[pos].groupby(["group","seam_id","event_id"]).agg(
        first=("timestamp","first"),last=("timestamp","last"),
        raw_positive=("label","size"),eligible=("eligible","sum")).reset_index()
    e["selected"] = e.event_id.map(hits).fillna(0).astype(int)
    e["coverage_raw"] = np.select([e.selected==0, e.selected==e.raw_positive],
                                  ["none","full"],"partial")
    e["coverage_eligible"] = np.select([e.eligible==0,e.selected==0,e.selected==e.eligible],
                                          ["unavailable","missed","full"],"partial")
    require(len(e)==120 and (e.eligible>0).sum()==94 and
            ((e.eligible>0)==(e.selected>0)).all() and (e.selected<=e.eligible).all(),
            "lost or invented event")
    return e


def audit(out, write=False):
    def report(df, name):
        if write:
            save(df,out/name)
        else:
            pd.testing.assert_frame_equal(df.reset_index(drop=True),read(out/name),check_dtype=False)
    f = read(out/"timeline.csv")
    x = read(out/"samples.csv")
    wf = read(out/"weld_folds.csv")
    pd.testing.assert_frame_equal(wf[PLAN.columns], PLAN)
    require(f.frame_id.is_unique and f.name.is_unique and x.sample_id.is_unique and
            set(f.seam_id)==set(PLAN.seam_id) and f.group.eq(f.seam_id.map(PLAN.set_index("seam_id").group)).all(),
            "seam and frame identity")
    # Independent check using raw camera gap flags and the mapped 7.5 s warmup.
    for s, rows in f.groupby("seam_id"):
        dt = np.diff(rows.ms)
        require((dt>0).all() and (np.diff(rows.frame_id)==1).all(), s)
        gaps = np.r_[0, np.cumsum(dt>200)]
        ok = (rows.label.isin([0,1]) & rows.status.eq("detected") & rows.mapped_s.ge(7.5)
              & rows.mapped_s.shift(15).ge(.125)).to_numpy()
        ok[:15] = False
        ok[15:] &= gaps[15:]==gaps[:-15]
        require(np.array_equal(ok,rows.eligible), "eligibility "+s)
    c = f[f.eligible]
    require(c.label.value_counts().to_dict()=={0:57798,1:691}, "candidate population")
    pd.testing.assert_frame_equal(samples(f),x,check_exact=True)
    e = event_audit(f,x)
    report(e,"events.csv")
    by_weld = []
    for r in PLAN.itertuples():
        a,b = c[c.seam_id==r.seam_id],x[x.seam_id==r.seam_id]
        counts = ((b.label==0).sum(),(b.label==1).sum())
        require(counts==(r.normal,r.undercut),r.seam_id+" quota")
        by_weld.append([r.group,r.seam_id,len(a)-a.label.sum(),a.label.sum(),*counts,len(b),
                        b[b.label==1].event_id.nunique()])
    report(pd.DataFrame(by_weld,columns="group seam_id available_normal available_undercut normal undercut total events".split()),
           "by_weld.csv")
    normal = x[x.label==0].groupby(["group","seam_id","stage","heat_band"]).size()
    report(normal.reset_index(name="selected"),"normal_strata.csv")

    tok = read(out/"tokens.csv")
    arrays = {}
    shapes = dict(history=(1375,16),image=(1375,3,128,128),power=(len(tok),1),
                  thermal=(len(tok),4), signal=(len(tok),2,10000))
    for key,shape in shapes.items():
        arr = np.load(out/"arrays"/(key+".npy"), mmap_mode="r",allow_pickle=False)
        require(arr.shape==shape and arr.dtype==dict(history=np.int32,image=np.uint8).get(key,np.float32),key)
        for start in range(0,len(arr),128):
            require(np.isfinite(arr[start:start+128]).all(), key+" nonfinite")
        arrays[key] = arr
    hist = arrays["history"]
    require(np.array_equal(np.unique(hist),np.arange(len(tok))),"unused/missing tokens")
    require(np.array_equal(tok.frame_id.to_numpy()[hist],
                           x.frame_id.to_numpy()[:,None]-np.arange(15,-1,-1)), "token identity")
    source = f.set_index("frame_id",drop=False).loc[tok.frame_id].reset_index(drop=True)
    pd.testing.assert_frame_equal(source[tok.columns[1:]],tok.iloc[:,1:],check_exact=True)
    require((tok.seam_id.to_numpy()[hist]==x.seam_id.to_numpy()[:,None]).all(),"history crosses seam")
    times = tok.mapped_s.to_numpy()[hist]
    require((np.diff(times,axis=1)>0).all() and (np.diff(times,axis=1)<=.20).all()
            and times[:,0].min()>=.125 and times[:,-1].min()>=7.5, "history support")
    require(np.array_equal(arrays["thermal"],source[Z].to_numpy(np.float32)) and
            np.array_equal(arrays["power"],source[["power"]].to_numpy(np.float32)), "history features")
    pixel_hash = [hashlib.sha256(pic.tobytes()).hexdigest() for pic in arrays["image"]]
    results, memberships, coverage = [], [], []
    exposure = {"train":Counter(),"val":Counter()}
    for j,g in enumerate("ABCDE",1):
        sets = {}
        for role, multiplier in (("train",4),("val",1)):
            ds = V1Fold(out,j,role)
            y = read(out/f"fold_{j}"/(role+".csv"))
            intended = set(wf.loc[wf[f"fold_{j}"]==role,"seam_id"])
            require(set(y.seam_id)==intended and (y.group.eq(g)==(role=="val")).all(), "fold membership")
            pd.testing.assert_frame_equal(x[x.seam_id.isin(intended)].reset_index(drop=True),y,check_exact=True)
            n,p = (y.label==0).sum(),(y.label==1).sum()
            require((n,p,len(y),len(intended))==(165*multiplier,110*multiplier,275*multiplier,3*multiplier)
                    and 2*n==3*p, "class balance")
            exposure[role].update(y.sample_id)
            ids = set(y.loc[y.label==1,"event_id"])
            ev = e[e.seam_id.isin(intended)]
            require(ids==set(ev.loc[ev.eligible>0,"event_id"]), "event support")
            coverage.append([j,role,len(ev),sum(ev.eligible>0),len(ids),sum(ev.coverage_raw=="full"),
                             sum(ev.coverage_raw=="partial"),sum(ev.coverage_raw=="none")])
            memberships.append([j,role,",".join(sorted(set(y.group))),len(intended),n,p,len(y),
                                y.loc[y.label==1,"seam_id"].nunique(),len(ids)])
            sets[role] = [intended,set(y.sample_id),set(hist[y.row_id].ravel()),ids,
                          set(y.crop_sha256),{pixel_hash[i] for i in y.row_id}]
            for label in [0,1]:
                k = int(y.index[y.label==label][0])
                batch = ds[k]
                require(batch["y_hard"]==label and batch["signal"].shape==(16,2,10000)
                        and batch["image"].shape==(3,128,128) and batch["thermal"].shape==(16,4)
                        and batch["power"].shape==(16,1), "loader")
        overlap = [len(a&b) for a,b in zip(sets["train"],sets["val"])]
        require(not any(overlap),f"fold {j} leakage: {overlap}")
        require(len(sets["train"][1])==4*len(sets["val"][1]), "train/val ratio")
        results.append([j,g,*overlap])
    require(exposure["train"]==Counter(dict.fromkeys(x.sample_id,4)) and
            exposure["val"]==Counter(x.sample_id), "incomplete out-of-fold coverage")
    report(pd.DataFrame(memberships,columns="fold split groups seams normal undercut samples positive_seams events".split()),
           "fold_summary.csv")
    report(pd.DataFrame(results,columns="fold val_group seams samples history_frames events image_hashes pixels".split()),
           "intersections.csv")
    report(pd.DataFrame(coverage,columns="fold split raw_events eligible_events represented full_raw partial_raw missing_raw".split()),
           "event_coverage.csv")
    result = dict(status="PASS",folds=5,unique_samples=len(x),unique_tokens=len(tok),
                  normal=825,undercut=550,train_uses=4,val_uses=1,unique_seams=15,
                  raw_events=len(e),eligible_events=int((e.eligible>0).sum()),
                  represented_events=int((e.selected>0).sum()),raw_coverage=e.coverage_raw.value_counts().to_dict(),
                  eligible_coverage=e.coverage_eligible.value_counts().to_dict(),
                  current_images_sha_verified=len(x),all_folds_disjoint=True,
                  sample_ratios="4:1",class_ratios="3:2",seed=42,
                  training=False,test_split=False)
    if write:
        dump(out/"validation.json",result)
    else:
        require(result==json.loads((out/"validation.json").read_text(encoding="utf8")), "validation report")
    print(json.dumps(result,indent=2))
    return result


def hashes(out, write=False):
    path = out/"checksums.json"
    files = {p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob("*"))
             if p.is_file() and p!=path}
    if write:
        dump(path,files)
    else:
        require(files==json.loads(path.read_text(encoding="utf8")),"output digest mismatch")
