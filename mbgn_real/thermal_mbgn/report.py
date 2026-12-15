"""Local offline report, no telemetry or HTTP server."""
from pathlib import Path
import json, os, datetime
from prepare import DATA,HERE

def publish(state,folder=None):
    template=(HERE/"dashboard.html").read_text(encoding="utf8")
    state["updated"]=datetime.datetime.now().isoformat(timespec="seconds")
    content=template.replace("/*STATE*/{}",json.dumps(state,ensure_ascii=False,allow_nan=False).replace("</","<\\/"))
    for directory in ([DATA,folder] if folder else [DATA]):
        dst=directory/"dashboard.html"
        temp=dst.with_suffix("."+str(os.getpid())+".tmp")
        try:
            temp.write_text(content,encoding="utf8")
            temp.replace(dst)
        except PermissionError:
            # A previewer may briefly hold the page. Retry at the next epoch.
            print("Dashboard busy:",dst,flush=True)

