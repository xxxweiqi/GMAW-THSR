from pathlib import Path
import csv,json,re
from collections import Counter
from PIL import Image
from scan import ROOT, OUT
ev={}
def read(p):
    b=p.read_bytes()
    try: return b.decode("utf-8-sig").splitlines()
    except UnicodeDecodeError: return b.decode("gb18030").splitlines()
ev["documents"]= {}
for p in [ROOT/"１.txt"]:
    ev["documents"][p.name]={token: sum(token.lower() in l.lower() for l in read(p)) for token in ["MBGN","DAQ","timestamp","100000","BiFPN","offset","manifest","resnet","YOLO"]}
ev["rt_image_samples"]={}
for d in ["image","label/image"]:
    for seam,stem in [("LC0250125017","A1-04"),("LC0250125018","A1-02")]:
        p=ROOT/d/seam/(stem+".png")
        with Image.open(p) as im:
            im.load();ev["rt_image_samples"][p.relative_to(ROOT).as_posix()]=[im.format,im.size,im.mode]
ev["interval_issues"]=[]
ev["overlaps"]=[]
for r in csv.DictReader(read(ROOT/"weld_info.csv")):
    s=r["Container_name"]
    uc=[]
    for e in csv.DictReader(read(ROOT/"defect_result"/(s+"_results.txt")),delimiter="\t"):
        lo,hi=float(e["起点(cm)"]),float(e["终点(cm)"])
        if e["状态"]!="成功" or not 0<=lo<hi<=float(r["weld_length"])/10:
            ev["interval_issues"].append([s,e])
        if e["状态"]=="成功" and e["缺陷名称"]=="咬边":
            for a,b,source in uc:
                if min(b,hi)>max(a,lo):ev["overlaps"].append([s,source,e["来源文件"],a,b,lo,hi])
            uc.append((lo,hi,e["来源文件"]))
(OUT/"interval_checks.json").write_text(json.dumps(ev,ensure_ascii=False,indent=2),encoding="utf-8")
