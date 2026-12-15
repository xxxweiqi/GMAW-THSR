"""Human-readable lists from an actual F-drive inventory. No source files modified."""
from collections import Counter
from pathlib import Path
from source import read_csv, save_csv


def export(out):
    sel = list(read_csv(out/"selection.csv"))
    missing = [r for r in sel if r["cut"]=="False" and not r["excluded"]]
    if not missing:
        return
    names = {"train":"训练","val":"验证","test":"测试"}
    classes = {"Normal":"正常","Undercut":"咬边"}
    save_csv(out/"required_crops.csv", [
        {"焊缝编号":r["seam_id"], "用途":names[r["split"]], "类别":classes[r["label"]],
         "所需裁剪图文件名":r["sample_id"]+".jpg", "原始帧键":r["sample_id"],
         "相机时刻":r["sample_id"].split("_",1)[1]} for r in missing])
    rows = []
    for split in names:
        for seam in sorted({r["seam_id"] for r in sel if r["split"]==split}):
            group = [r for r in sel if r["seam_id"]==seam]
            valid = [r for r in group if not r["excluded"]]
            gaps = Counter(r["label"] for r in valid if r["cut"]=="False")
            rows.append({"用途":names[split],"焊缝编号":seam,"差集帧数":len(group),
                "符合要求":len(valid),"已有合格裁剪图":len(valid)-sum(gaps.values()),
                "缺正常":gaps["Normal"],"缺咬边":gaps["Undercut"],"需补总数":sum(gaps.values())})
    save_csv(out/"gaps_by_weld.csv", rows)
    if sum(r["需补总数"] for r in rows) != len(missing):
        raise ValueError("Inconsistent gap report")


if __name__=="__main__":
    import sys
    export(Path(sys.argv[1]))

