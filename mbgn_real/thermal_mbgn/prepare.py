"""Stage only real, hash-verified windows and historical states. Safe to restart."""
import os, sys, json, hashlib, time, argparse
from pathlib import Path
import torch
if sys.version_info[:2]==(3,8) and Path(sys.prefix).name=="pytorch":
    sys.path.append(str(Path(sys.prefix).parent/"d2l/Lib/site-packages"))
import numpy as np
from inputs import ROOT, PAIRS, HASHES, ROI, index_rows, read_rows, features

HERE = Path(__file__).absolute().parent
DATA = ROOT/"data/thermal_mbgn"
SPANS = PAIRS.with_name("clock_spans.csv")
SPLIT = ROOT/"data_inventory/milestone_20261205/delivery_v1/weld_split_v1.csv"
WEIGHT = DATA/"resnet18-f37072fd.pth"

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(2**20),b""):
            h.update(chunk)
    return h.hexdigest()

def write_json(path,obj):
    tmp=path.with_suffix("."+str(os.getpid())+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(path)

def clock(t):
    h,m,s,ms=map(int,t.split("_"))
    return ((h*60+m)*60+s)*1000+ms

def audit():
    rows=index_rows()
    spans={r["seam_id"]:r for r in read_rows(SPANS)}
    split={r["seam_id"]:r["split"] for r in read_rows(SPLIT)}
    sig=json.loads(HASHES.read_text("utf8"))
    if [sum(x["split"]==s for x in rows) for s in ("train","val","test")]!=[929,331,255]:
        raise ValueError("Unexpected sample counts")
    if len({x["sha256"] for x in rows})!=len(rows):
        raise ValueError("Duplicate images")
    for r in rows:
        k=r["seam_id"]
        m=spans[k]
        n=int(m["rows"])
        dt=clock(r["camera_time"])-clock(m["first_image"])
        span=clock(m["last_image"])-clock(m["first_image"])
        if not (split[k]==m["split"]==r["split"] and 0<dt<=span and
                n==sig[k]["current"]["rows"]==sig[k]["voltage"]["rows"] and
                (r["b"]-1)*span < dt*(n-1) <= r["b"]*span and r["a"]>=750000):
            raise ValueError("Clock, split or warmup mismatch: "+r["sample_id"])
    return rows

def cache_dir():
    sources=[PAIRS,SPANS,HASHES,SPLIT,ROI/"training_manifest.csv",HERE/"inputs.py",HERE/"model.py"]
    key=hashlib.sha256("".join(digest(p) for p in sources).encode()).hexdigest()[:16]
    return DATA/("samples_"+key)

def valid(path,rows):
    try:
        if digest(path)!=path.with_suffix(".sha256").read_text().strip():
            return False
        with np.load(path,allow_pickle=False) as d:
            return (d["keys"].tolist()==[r["sample_id"] for r in rows] and
                    all(d[k].shape==((len(rows),2,10000) if k=="signal" else (len(rows),4))
                    and np.isfinite(d[k]).all() for k in ("signal","history","short_power","box")))
    except (OSError,KeyError,ValueError):
        return False

def pretrain():
    path=Path(torch.hub.get_dir())/"checkpoints"/WEIGHT.name
    for p in (WEIGHT,path):
        if p.is_file() and digest(p).startswith("f37072fd"):
            return p
    return None

def prepare(source,local=False,download=False):
    rows=audit()
    folder=cache_dir()
    folder.mkdir(exist_ok=True,parents=True)
    status=folder/("local.json" if local else "stage.json")
    groups={s:[r for r in rows if r["seam_id"]==s] for s in sorted(set(r["seam_id"] for r in rows))}
    from report import publish
    ready={s for s,g in groups.items() if valid(folder/(s+".npz"),g)}
    def notify(phase,msg):
        publish(dict(phase=phase,count=len(ready),n=sum(len(groups[k]) for k in ready),
                     note=msg,total=9,done=0,runs=[],history=[]))
    notify("extract","正在核查电流、电压文件和模型初始化方式。")
    if not local:
        for seam in sorted(set(groups)-ready):
            for sub in ("current",""):
                file=source/"voltage"/sub/(seam+".txt")
                try:
                    present=file.is_file()
                except PermissionError:
                    notify("waiting","当前会话无法读取 F 盘。请在本机双击 Run_Thermal_MBGN.cmd，保留本页观察进度。")
                    raise
                if not present:
                    notify("waiting","尚未读取 "+str(file)+" 。请在连接 F 盘的电脑上运行 Run_Thermal_MBGN.cmd。")
                    raise FileNotFoundError(file)
    if download and not pretrain():
        import socket
        prev=socket.getdefaulttimeout()
        try:
            socket.setdefaulttimeout(25)
            print("Requesting official ImageNet ResNet-18 weights (45 MB).")
            torch.hub.download_url_to_file("https://download.pytorch.org/models/"+WEIGHT.name,
                  str(WEIGHT),hash_prefix="f37072fd",progress=False)
        except Exception as e:
            print("ImageNet weights unavailable:",str(e)[:200])
        finally:
            socket.setdefaulttimeout(prev)
    print("Cache:",folder,flush=True)
    start=time.monotonic()
    for i,(s,g) in enumerate(groups.items(),1):
        out=folder/(s+".npz")
        if valid(out,g):
            print(f"[{i}/15] {s} verified cache",flush=True)
            continue
        base=ROOT/"data" if local else source/"voltage"
        current=base/"current"/(s+".txt")
        voltage=(base/"voltage" if local else base)/(s+".txt")
        if local and not (current.is_file() and voltage.is_file()):
            continue
        t=time.monotonic()
        print(f"[{i}/15] {s} reading {len(g)} real windows",flush=True)
        write_json(status,dict(phase="extract",seam=s,index=i,elapsed=time.monotonic()-start))
        notify("extract","正在核验 "+s+" 的原始波形并提取当前窗功率、历史均值和四尺度热状态。")
        try:
            arrays=features(g,current,voltage)
        except Exception as e:
            notify("stopped","读取失败 "+s+" / "+str(e)[:160])
            raise
        tmp=folder/(s+f".{os.getpid()}.tmp.npz")
        np.savez(tmp,keys=[r["sample_id"] for r in g],**arrays)
        tmp.replace(out)
        out.with_suffix(".sha256").write_text(digest(out))
        if not valid(out,g):
            raise ValueError("Cache check failed: "+s)
        ready.add(s)
        print(f"{s} staged in {time.monotonic()-t:.1f} s",flush=True)
    missing=[s for s,g in groups.items() if not valid(folder/(s+".npz"),g)]
    write_json(status,dict(phase="ready" if not missing else "partial",missing=missing,
                elapsed=time.monotonic()-start,pretrained=str(pretrain())))
    print(f"Verified {len(groups)-len(missing)}/{len(groups)} welds. Elapsed {time.monotonic()-start:.1f}s")
    notify("waiting" if missing else "ready",
           ("待接入 "+str(len(missing))+" 条焊缝。已核验的缓存可复用。") if missing else "真实数据已准备完成，正在启动训练。")
    if missing and not local:
        raise RuntimeError("Missing paired signals: "+str(missing))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",default=Path("F:/Data_GMAW"),type=Path)
    p.add_argument("--local",action="store_true")
    p.add_argument("--download",action="store_true")
    args=p.parse_args()
    prepare(args.source,args.local,args.download)

