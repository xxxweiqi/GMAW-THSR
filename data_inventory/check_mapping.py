"""Check coordinate direction and recoverable sample keys; no fitted parameters."""
from collections import Counter
import csv, json
from pathlib import Path
from scan import ROOT, OUT
import numpy as np

def read(p):
    b=p.read_bytes()
    try: return b.decode("utf-8-sig").splitlines()
    except UnicodeDecodeError: return b.decode("gb18030").splitlines()
def tm(v):
    h,m,s,ms=map(int,v.split("_"));return ((h*60+m)*60+s)*1000+ms
def labels(file):
    return {tuple(k[:2]):" ".join(k[2:]) for k in (line.split() for line in read(ROOT/file)) if len(k)>=2}
sets={p:labels(p) for p in ["all_data_1.txt","all_data_2.txt","weld_img/all_data_1.txt","weld_img/all_data.txt","weld_img/remaining_normal.txt"]}
one,two,dup,pairs,rem=sets.values()
frames={}
for r in csv.DictReader(read(ROOT/"image_data.csv")):
    frames.setdefault(r["Container_name"],[]).append(r["Time_stamp"][:-4])
rows=[]
for r in csv.DictReader(read(ROOT/"weld_info.csv")):
    s=r["Container_name"]; a,b=tm(r["Time_start"]),tm(r["Time_end"]);length=float(r["weld_length"])
    ts=frames[s]; keys=[(s,t) for t in ts]; y=np.array([one.get(k)=="Undercut" for k in keys])
    known=np.array([k in one for k in keys]); pos=np.array([(tm(t)-a)*length/(b-a) for t in ts])
    row=dict(seam=s,frames=len(ts),all1_known=int(known.sum()),all1_undercut=int(y.sum()),all2_known=sum(k in two for k in keys))
    data=list(csv.DictReader(read(ROOT/"defect_result"/(s+"_results.txt")),delimiter="\t"))
    for mode,x in [("forward",pos),("reverse",length-pos)]:
        inside=np.zeros(len(x),bool)
        for e in data:
            if e["缺陷名称"]=="咬边" and e["状态"]=="成功":
                inside |= (x>=10*float(e["起点(cm)"])) & (x<=10*float(e["终点(cm)"]))
        for tag,mask in [("both",y&inside),("rt_only_known",inside&known&~y),("label_only",y&~inside),("rt_unknown",inside&~known)]:
            row[mode+"_"+tag]=int(mask.sum())
    rows.append(row)
with (OUT/"registration_check.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
cand=two.keys()-rem.keys()
ev={"frames_by_id":{s:len(ts) for s,ts in frames.items()},"all2_equals_weld_img_all1":two==dup,"all2_keys_equal_pair_list":two.keys()==pairs.keys(),"remaining_not_normal_or_missing":sum(two.get(k)!="Normal" for k in rem),"candidate_supervised":dict(Counter(two[k] for k in cand)), "candidate_seams":dict(Counter(k[0] for k in cand)), "remaining_extra":len(rem.keys()-two.keys())}
for d in ["weld_img/img","voltage/images","weld_img/weld_cut_img"]:
    counts=Counter(p.name.split("_")[0] for p in (ROOT/d).glob("*.jpg"))
    ev[d]=dict(counts)
p=next((ROOT/"runs").rglob("config.json"))
conf=json.loads(p.read_text(encoding="utf-8-sig"));ev["config_keys"]=sorted(conf)
ev["historical_manifests"]={k:Path(str(v)).name for k,v in conf.items() if "MANIFEST" in k}
ev["RT_tables_equal_bytes"]=sum((ROOT/"defect_result"/(r["seam"]+"_results.txt")).read_bytes()==(ROOT/"image"/r["seam"]/(r["seam"]+"_results.txt")).read_bytes() for r in rows)
(OUT/"mapping_evidence.json").write_text(json.dumps(ev,ensure_ascii=False,indent=2),encoding="utf-8")

with (OUT/"candidate_supervised_keys.csv").open("w",encoding="utf-8-sig",newline="") as f:
    writer=csv.writer(f)
    writer.writerow(["seam","time_token","five_class_label","in_weld_cut_img"])
    for s,t in sorted(cand):
        writer.writerow([s,t,two[s,t],(ROOT/"weld_img/weld_cut_img"/(s+"_"+t+".jpg")).is_file()])
