"""Select once, then rotate whole groups without shuffling memberships."""
import hashlib

import numpy as np
import pandas as pd

from .prepare import PLAN, SEED, require, save


def priority(key):
    return hashlib.sha256(f"{SEED}|{key}".encode("utf8")).digest()


def quotas(sizes, n, key, equal=False):
    """Reserve representation, then allocate by deficit within remaining capacity."""
    require(0 <= n <= sum(sizes.values()), "quota exceeds available frames")
    weights = {k: 1 if equal else v for k,v in sizes.items()}
    order = sorted(sizes, key=lambda k: priority((key,k)))
    counts = dict.fromkeys(order, 0)
    for j in range(n):
        options = [k for k in order if counts[k]<sizes[k]]
        if j<len(order):
            options = [k for k in options if counts[k]==0]
        total = sum(weights.values())
        best = max(options, key=lambda k: n*weights[k]-total*counts[k])
        counts[best] += 1
    return counts


def positives(x,n):
    if not n:
        require(len(x)==0, "unrepresented positive weld")
        return []
    events = x.groupby("event_id")
    sizes = events.size().to_dict()
    require("" not in sizes and n>=len(sizes), "insufficient event budget")
    counts = quotas(sizes,n,x.seam_id.iloc[0],equal=True)
    ids = []
    for event, rows in events:
        # Cover both ends and the interior of each visible event.
        k = counts[event]
        loc = np.rint(np.linspace(0,len(rows)-1,k)).astype(int) if k>1 else [len(rows)//2]
        ids.extend(rows.index[loc])
    return ids


def negatives(x,n):
    """Allocate across stages and thermal strata, scatter samples in time."""
    seam = x.seam_id.iloc[0]
    stages = x.groupby("stage")
    stage_n = quotas(stages.size().to_dict(),n,seam)
    ids = []
    for stage, rows in stages:
        bands = rows.groupby("heat_band")
        band_n = quotas(bands.size().to_dict(),stage_n[stage],(seam,stage))
        for band, candidates in bands:
            k = band_n[band]
            if k:
                for chunk in np.array_split(candidates.index.to_numpy(), k):
                    ids.append(min(chunk, key=lambda idx:priority(x.at[idx,"name"])))
    return ids


def choose(f):
    selected = []
    eligible = f.loc[f.eligible]
    for r in PLAN.itertuples():
        weld = eligible.loc[eligible.seam_id==r.seam_id]
        selected.extend(positives(weld[weld.label==1],r.undercut))
        selected.extend(negatives(weld[weld.label==0],r.normal))
    require(len(set(selected))==len(selected)==1375, "repeated selection")
    return np.sort(selected)


def samples(f):
    x = f.loc[choose(f)].copy().sort_values("frame_id").reset_index(drop=True)
    x.insert(0,"sample_id","V1_"+x.name.str[:-4])
    x.insert(1,"row_id",np.arange(len(x),dtype=np.int64))
    x["first_frame_id"] = x.frame_id-15
    x["history_ms"] = x.ms.to_numpy()-f.set_index("frame_id").loc[x.first_frame_id,"ms"].to_numpy()
    return x[["sample_id","row_id","group","seam_id","label","event_id","first_frame_id",
              "frame_id","timestamp","mapped_s","history_ms","name","crop_sha256","stage","heat_band"]]


def split(out,x):
    save(x,out/"samples.csv")
    plan = PLAN.copy()
    for j, group in enumerate("ABCDE",1):
        folder = out/f"fold_{j}"
        folder.mkdir(exist_ok=True)
        plan[f"fold_{j}"] = np.where(plan.group.eq(group),"val","train")
        for role, mask in (("val",x.group.eq(group)), ("train",x.group.ne(group))):
            save(x[mask],folder/f"{role}.csv")
    save(plan,out/"weld_folds.csv")
