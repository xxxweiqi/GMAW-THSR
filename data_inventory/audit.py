"""Read-only metadata audit and bounded sampling. Run after scan.py."""
import csv
import hashlib
import itertools
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile, is_zipfile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy.signal import welch
from openpyxl import load_workbook
from scan import ROOT, OUT

FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)
sid = "LC0250125017"
def lines(p):
    raw = p.read_bytes()
    for enc in ("utf-8-sig", "gb18030", "utf-16"):
        try:
            return raw.decode(enc).splitlines()
        except UnicodeError:
            pass
    raise ValueError(p)

def stamp(s):
    h,m,sec,ms = map(int, s.removesuffix(".jpg").split("_"))
    return ((h*60+m)*60+sec)*1000+ms

def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=160)
    plt.close()

def table(path, sep=","):
    return list(csv.DictReader(lines(path), delimiter=sep))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

ev = {}
welds = table(ROOT / "weld_info.csv")
book = load_workbook(ROOT / "weld_info.xlsx", read_only=True, data_only=True)
ev["xlsx"] = {sh.title: [list(row) for row in sh.values][:20] for sh in book}
book.close()
inv = list(csv.DictReader((OUT/"file_inventory.csv").open(encoding="utf-8-sig")))
ev["files"] = len(inv)
ev["bytes"] = sum(int(r["bytes"]) for r in inv)
ev["zero"] = [r["relative_path"] for r in inv if int(r["bytes"])==0]
ev["ids"] = dict(Counter(r["seam_id_candidate"] for r in inv))
folders = defaultdict(set)
for r in inv:
    p = Path(r["relative_path"])
    folders[p.parent.as_posix()].add(p.name)
fr = table(ROOT / "image_data.csv")
frames = defaultdict(list)
bad = 0
for row in fr:
    s,t = row["Container_name"], row["Time_stamp"].removesuffix(".jpg")
    frames[s].append(t)
    bad += row["Image Name"] != f"{s}_{t}.jpg"
names = {r["Image Name"] for r in fr}
ev["frame_table"] = [len(fr),len(names),bad]
ev["image_dirs"] = {d:[len(folders[d]),len(names-folders[d]),len(folders[d]-names)] for d in ("voltage/images","weld_img/img","weld_img/weld_cut_img")}
labels = {}
allkeys = {(s,t) for s,ts in frames.items() for t in ts}
for file in ("all_data_1.txt","all_data_2.txt","label/merged_data.txt","weld_img/all_data_1.txt","weld_img/all_data.txt","weld_img/remaining_normal.txt"):
    data = defaultdict(set)
    cnt = Counter()
    malformed = 0
    for ln in lines(ROOT / file):
        parts = ln.split()
        if len(parts)<2:
            malformed += 1
            continue
        a,b,*c = parts
        cls = " ".join(c)
        data[a,b].add(cls)
        cnt[cls] += 1
    labels[file] = data
    ev[file] = dict(counts=cnt, keys=len(data), missing=len(allkeys-data.keys()), extra=len(data.keys()-allkeys), conflict=sum(len(v)>1 for v in data.values()),malformed=malformed)
base = labels["all_data_1.txt"]
ev["vs_all1"] = {file:Counter(str(sorted(base[k]))+" / "+str(sorted(v)) for k,v in data.items() if k in base) for file,data in labels.items() if file in ("all_data_2.txt","label/merged_data.txt")}
ev["xml_objects"] = Counter()
ev["xml_bounds_invalid"] = 0
ev["xml_missing_target"] = 0
ev["xml_dimensions"] = Counter()
for p in (ROOT/"image").glob("*/*.xml"):
    tree = ET.parse(p)
    W,H = (int(tree.findtext("size/"+v)) for v in ("width","height"))
    ev["xml_dimensions"][f"{W}x{H}"] += 1
    ev["xml_missing_target"] += not (p.parent/tree.findtext("filename")).is_file()
    for obj in tree.findall("object"):
        ev["xml_objects"][obj.findtext("name")] += 1
        x1,y1,x2,y2 = (float(obj.findtext("bndbox/"+v)) for v in ("xmin","ymin","xmax","ymax"))
        ev["xml_bounds_invalid"] += not(0<=x1<x2<=W and 0<=y1<y2<=H)
ev["format_examples"]={}
for name in ("label/label/LC0250125017/A1-01.txt","label/1/LC0250125017_results.txt"):
    ev["format_examples"][name] = lines(ROOT/name)[:4]
for p in (ROOT/"runs").rglob("*.json"):
    obj=json.loads(p.read_text(encoding="utf-8-sig"))
    ev["format_examples"][p.name]=list(obj)[:20] if isinstance(obj,dict) else type(obj).__name__
    if p.name=="config.json":
        ev["run_config"]={k:v for k,v in obj.items() if isinstance(v,(float,int,bool)) or k in ("model","classes","class_names")}
for p in (ROOT/"runs").rglob("*.yaml"):
    ev["format_examples"][p.relative_to(ROOT).as_posix()]=[l for l in lines(p) if l.startswith(("task:","mode:","model:","imgsz:"))]
pt=next((ROOT/"runs").rglob("*.pt"))
ev["pt_sample"]=[pt.name,is_zipfile(pt)]
if is_zipfile(pt):
    with ZipFile(pt) as z:
        ev["pt_sample"].append(z.namelist()[:4])
ev["rt"] = Counter()
ev["status"] = Counter()
ev["interval_anomalies"] = Counter()
ev["image_headers"] = {}
ev["wave_samples"] = {}
ev["per_seam"] = []
events_by_seam={}
for weld in welds:
    s=weld["Container_name"]
    ts=np.array([stamp(t) for t in frames[s]])
    dif=np.diff(ts)
    a,b=stamp(weld["Time_start"]),stamp(weld["Time_end"])
    events=table(ROOT/"defect_result"/(s+"_results.txt"),"\t")
    events_by_seam[s]=events
    cnt=Counter(e["缺陷名称"] for e in events)
    ev["rt"].update(cnt)
    ev["status"].update(e["状态"] for e in events)
    mm=float(weld["weld_length"])
    uc=[e for e in events if e["缺陷名称"]=="咬边" and e["状态"]=="成功"]
    ranges=[]
    for e in events:
        try:
            lo,hi=10*float(e["起点(cm)"]),10*float(e["终点(cm)"])
        except ValueError:
            ev["interval_anomalies"]["nonnumeric"]+=1
            continue
        if not (0<=lo<hi<=mm): ev["interval_anomalies"]["outside_or_reversed_if_mm"]+=1
        if e in uc: ranges.append((lo,hi))
    pos=(ts-a)*mm/(b-a)
    test=np.zeros(len(ts),bool)
    for lo,hi in ranges: test |= (pos>=lo)&(pos<=hi)
    target=np.array(["Undercut" in base.get((s,t),set()) for t in frames[s]])
    u=ROOT/"voltage"/(s+".txt")
    i=ROOT/"voltage/current"/(s+".txt")
    for p in (u,i):
        sample=[]
        with p.open("rb") as f:
            for fraction in (0,.5,.99):
                f.seek(int(p.stat().st_size*fraction))
                if fraction: f.readline()
                vals = np.array([float(v) for v in itertools.islice(f,1024)])
                sample.append([len(vals),int(np.isfinite(vals).sum()),float(np.nanmin(vals)),float(np.nanmax(vals))])
        ev["wave_samples"][p.relative_to(ROOT).as_posix()]=sample
    ev["per_seam"].append(dict(seam=s,length_raw=mm,span_s=(b-a)/1000,frames=len(ts),median_ms=float(np.median(dif)),min_ms=int(dif.min()),max_ms=int(dif.max()),gaps_gt250=int(sum(dif>250)),nonincreasing=int(sum(dif<=0)),first_minus_start_ms=int(ts[0]-a),last_minus_end_ms=int(ts[-1]-b),rt_rows=len(events),rt_undercut=cnt["咬边"],frame_undercut=int(sum(target)),linear_intersection=int(sum(target&test)),linear_only=int(sum(test&~target)),label_only=int(sum(target&~test))))
    for folder in ("voltage/images","weld_img/img","weld_img/weld_cut_img"):
        matches=sorted(n for n in folders[folder] if n.startswith(s+"_"))
        if matches:
            p=ROOT/folder/matches[len(matches)//2]
            with Image.open(p) as im:
                im.load()
                ev["image_headers"][p.relative_to(ROOT).as_posix()]=[im.format,im.size,im.mode]
ev["image_hash_examples"]={}
for s in (sid,welds[0]["Container_name"],welds[-1]["Container_name"]):
    common=sorted(n for n in names & folders["weld_img/img"] & folders["voltage/images"] if n.startswith(s+"_"))
    if common:
        name=common[len(common)//2]
        ev["image_hash_examples"][name]=[digest(ROOT/folder/name) for folder in ("weld_img/img","voltage/images")]
with (OUT/"seam_summary.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(ev["per_seam"][0]))
    w.writeheader();w.writerows(ev["per_seam"])
(OUT/"evidence.json").write_text(json.dumps(ev,indent=2,ensure_ascii=False,default=str),encoding="utf-8")

# Figures use native sample index and normalized frequency. Physical time requires DAQ calibration.
def wave(folder):
    with (ROOT/folder/(sid+".txt")).open("rb") as f:
        return np.array([float(v) for v in itertools.islice(f,32768)])
U,I=wave("voltage"),wave("voltage/current")
fig,axes=plt.subplots(3,1,figsize=(10,6),sharex=True)
for ax,v,lab in zip(axes,[I,U,I*U],["Current (A*)","Voltage (V*)","Power proxy (W*)"]):
    ax.plot(v[:2000],lw=.7);ax.set_ylabel(lab);ax.grid(alpha=.2)
axes[-1].set_xlabel("Row index from file start (zero-based)")
fig.suptitle(sid+" | *paper units; product assumes matching channel rows")
savefig("waveforms.png")
fig,axes=plt.subplots(2,1,figsize=(9,5),sharex=True)
for ax,v in zip(axes,(I,U)):
    freq,power=welch(v,fs=1,nperseg=2048)
    ax.semilogy(freq,power);ax.set_ylabel("PSD / (cycle/sample)")
axes[0].set_title(sid+" | current (top), voltage (bottom), first 32,768 rows")
axes[-1].set_xlabel("Frequency (cycles/sample)")
savefig("spectra.png")
ts=frames[sid]
start=len(ts)//2
fig,axes=plt.subplots(1,4,figsize=(12,3.6))
for ax,t in zip(axes,ts[start:start+4]):
    with Image.open(ROOT/"weld_img/img"/(sid+"_"+t+".jpg")) as im:
        im.thumbnail((420,360));ax.imshow(im,cmap="gray")
    ax.set_title(t,fontsize=9);ax.axis("off")
fig.suptitle(sid+" | consecutive indexed process frames")
savefig("pool_sequence.png")
stem="A1-04"
p=ROOT/"image"/sid/(stem+".tif")
if not p.exists(): p=p.with_suffix(".png")
tree=ET.parse(p.with_suffix(".xml"))
with Image.open(p) as im:
    orig=im.size
    if orig!=tuple(int(tree.findtext("size/"+n)) for n in ("width","height")): raise ValueError("RT shape mismatch")
    arr=np.asarray(im)
    ev["rt_example"]=[p.relative_to(ROOT).as_posix(),list(orig),im.mode,str(arr.dtype)]
    fig,ax=plt.subplots(figsize=(10,7))
    ax.imshow(arr,cmap="gray",vmin=np.percentile(arr,1),vmax=np.percentile(arr,99))
    for obj in tree.findall("object"):
        x,y,X,Y=[int(obj.findtext("bndbox/"+k)) for k in ("xmin","ymin","xmax","ymax")]
        cls=obj.findtext("name")
        if cls not in ("咬边","圆孔","夹渣","纵向裂纹"):continue
        ax.add_patch(plt.Rectangle((x,y),X-x,Y-y,fill=False,color="red",lw=1.5))
        ax.text(x,y-10,{"咬边":"Undercut","圆孔":"Round hole","夹渣":"Slag","纵向裂纹":"L-crack"}[cls],color="red",fontsize=8)
    ax.set_title(sid+" / "+stem+" | XML boxes (pixel coordinates)");ax.set_xlabel("x (px)");ax.set_ylabel("y (px)")
    savefig("rt_boxes.png")
fig,ax=plt.subplots(figsize=(10,4))
cats=sorted(set(e["缺陷名称"] for e in events_by_seam[sid]))
for e in events_by_seam[sid]:
    try: x,y=float(e["起点(cm)"]),float(e["终点(cm)"])
    except ValueError: continue
    j=cats.index(e["缺陷名称"])
    ax.plot([x,y],[j,j],lw=4,color="teal" if e["状态"]=="成功" else "orange",marker="|")
ax.set_yticks(range(len(cats)),[{"圆孔":"Round hole","夹渣":"Slag","咬边":"Undercut","纵向裂纹":"L-crack"}.get(c,c) for c in cats])
ax.set_xlabel("Position in RT result table (cm)");ax.set_title(sid+" | RT intervals; orange = calibration status flagged")
savefig("rt_space.png")
fig,ax=plt.subplots(figsize=(10,3.5))
a=stamp(next(r for r in welds if r["Container_name"]==sid)["Time_start"])
x=np.array([stamp(t)-a for t in ts])/1000
ax.scatter(x,np.ones(len(ts)),s=.5,label="Camera index")
und=[(stamp(t)-a)/1000 for t in ts if "Undercut" in base.get((sid,t),set())]
ax.scatter(und,np.zeros(len(und)),marker="|",label="Frame labels: Undercut")
ax.set_yticks([0,1],["Frame labels","Camera"]);ax.set_xlabel("Seconds from weld_info start");ax.set_title(sid+" | indexed timestamps; DAQ origin unverified")
savefig("timeline.png")
(OUT/"evidence.json").write_text(json.dumps(ev,indent=2,ensure_ascii=False,default=str),encoding="utf-8")
# Native clock comparison uses two local zeroes; no common origin or offset is implied.
length_file = OUT/"signal_lengths.csv"
if length_file.exists():
    records = table(length_file)
    n=int(next(r for r in records if r["seam"]==sid and r["channel_directory"]=="voltage")["lines"])
    fig,axes=plt.subplots(2,1,figsize=(10,5))
    axes[0].scatter(x,np.ones(len(x)),s=1)
    axes[0].scatter(und,np.zeros(len(und)),s=12,marker="|",color="darkorange")
    axes[0].set_yticks([0,1],["Undercut frame","Camera frame"])
    axes[0].set_ylim(-.45,1.45)
    axes[0].set_xlabel("Camera-local seconds from first indexed frame")
    axes[1].plot([0,n/100000],[1,1],lw=3)
    axes[1].plot([0,n/100000],[0,0],lw=3)
    axes[1].set_yticks([0,1],["Voltage file","Current file"])
    axes[1].set_ylim(-.45,1.45)
    axes[1].set_xlabel("DAQ-local nominal seconds from first row (paper rate 100 kHz)")
    fig.suptitle(sid+" | separate clock origins; relative offset unknown")
    savefig("timeline.png")
