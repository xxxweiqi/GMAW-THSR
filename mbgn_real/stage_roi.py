"""Copy only paired ROI references and the frozen eligible downstream images."""
from pathlib import Path
from collections import Counter
import argparse, csv, json, shutil, hashlib
from source import ROOT, INV, digest, read_csv, save_csv, difference, SPLIT

AUDIT=ROOT/"data/mbgn_runs/audit_20261214_123424_169404"
LOCAL=ROOT/"data/roi_v1"
REF="LC1700225003"


def plan():
    LOCAL.mkdir(parents=True, exist_ok=True)
    audit=json.loads((AUDIT/"audit.json").read_text("utf8"))
    if digest(SPLIT)!=audit["split_sha256"]:
        raise ValueError("Frozen weld split changed")
    rows=list(read_csv(AUDIT/"selection.csv"))
    keep=[r for r in rows if not r["excluded"]]
    if len(keep)!=1515 or len(set(r["sample_id"] for r in keep))!=1515 or any(r["seam_id"]==REF for r in keep):
        raise ValueError("Invalid frozen selection")
    bydir={d:{} for d in ("img","Origin_"+REF,"pool_image_"+REF)}
    for r in read_csv(INV/"file_inventory.csv"):
        parts=r["relative_path"].split("/")
        if len(parts)==3 and parts[0]=="weld_img" and parts[1] in bydir:
            key=Path(parts[2]).stem
            if key in bydir[parts[1]]:
                raise ValueError("Ambiguous source key "+key)
            bydir[parts[1]][key]=r
    tasks=[]
    def add(group,key,folder):
        r=bydir[folder][key]
        tasks.append(dict(group=group,sample_id=key,source=r["relative_path"],
                          local=group+"/"+Path(r["relative_path"]).name,bytes=int(r["bytes"])))
    for key in sorted(bydir["pool_image_"+REF]):
        add("manual",key,"pool_image_"+REF)
        add("origin",key,"Origin_"+REF)
    for r in keep:
        add("targets",r["sample_id"],"img")
    save_csv(LOCAL/"selected.csv",keep)
    save_csv(LOCAL/"copy_plan.csv",tasks)
    print("Selection:",Counter(r["split"] for r in keep), "paired references:",len(bydir["pool_image_"+REF]))
    print("Total bytes:",sum(t["bytes"] for t in tasks))
    return tasks,audit


def stage(src):
    tasks,audit=plan()
    _,summary=difference(src)
    if summary["list_sha256"]!=audit["list_sha256"]:
        raise ValueError("Label lists changed since the frozen audit. Rerun Check_MBGN.cmd first.")
    log=[]
    for i,t in enumerate(tasks,1):
        p=src/t["source"]
        q=LOCAL/t["local"]
        q.parent.mkdir(exist_ok=True)
        if p.stat().st_size!=t["bytes"]:
            raise ValueError("Changed source size: "+str(p))
        if not q.exists():
            partial=q.with_suffix(".partial")
            shutil.copyfile(p,partial)
            if partial.stat().st_size!=t["bytes"]:
                raise IOError(str(p))
            partial.rename(q)
        elif digest(q)!=digest(p):
            raise ValueError("Local file differs: "+str(q))
        log.append(dict(**t,sha256=digest(q)))
        if i%50==0 or i==len(tasks):
            print(i,"/",len(tasks),flush=True)
    save_csv(LOCAL/"copied.csv",log)
    print("Ready:",LOCAL)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--source",type=Path,default=Path(r"F:\Data_GMAW"))
    a.add_argument("--plan",action="store_true")
    args=a.parse_args()
    if args.plan: plan()
    else: stage(args.source)
