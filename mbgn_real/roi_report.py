"""Build a reproducible crop preview and audit report from verified local files."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
import cv2
from source import read_csv,save_csv,digest
from stage_roi import LOCAL
from roi_pairs import decode,write_image


def preview(root,run,examples,name):
    lines=[]
    for item in examples:
        key=item["sample_id"]
        original=decode(root/"targets"/(key+".jpg"))
        for p,color in (("crop",(28,172,255)),("box",(92,245,111))):
            l,t,r,b=[int(item[p+"_"+s]) for s in ("x1","y1","x2","y2")]
            cv2.rectangle(original,(l,t),(r-1,b-1),color,5,cv2.LINE_AA)
        left=cv2.resize(original,(480,384),interpolation=cv2.INTER_AREA)
        right=cv2.resize(decode(run/item["file"]),(512,384),interpolation=cv2.INTER_AREA)
        line=np.full((438,1024,3),(38,32,25),dtype=np.uint8)
        line[40:424,10:490]=left
        line[40:424,502:1014]=right
        cv2.putText(line,key,(13,26),cv2.FONT_HERSHEY_SIMPLEX,.61,(237,232,222),1,cv2.LINE_AA)
        cv2.putText(line,"640 x 480    /    "+item["split"]+"    /    score %.3f"%float(item["confidence"]),
                    (505,26),cv2.FONT_HERSHEY_SIMPLEX,.60,(237,232,222),1,cv2.LINE_AA)
        lines.append(line)
    write_image(run/name,np.vstack(lines))


def report(root,run):
    read=lambda name:json.loads((run/name).read_text("utf8"))
    config=read("detector_config.json")
    val=read("validation.json")
    qc=read("qc.json")
    summary=read("summary.json")
    assert digest(run/"yolov8n_pool.pt")==summary["detector_sha256"]
    rows=list(read_csv(run/"boxes.csv"))
    originals={r["sample_id"]:r["sha256"] for r in read_csv(root/"copied.csv") if r["group"]=="targets"}
    assert len(originals)==len(rows)==qc["verified"]
    covered={r["sample_id"]:r for r in read_csv(run/"coverage.csv")}
    example=[]
    for s in ("train","val","test"):
        group=sorted([r for r in rows if r["split"]==s],key=lambda r:float(r["confidence"]))
        example.append(group[len(group)//2])
    preview(root,run,example,"preview.jpg")
    priority=[r for r in rows if covered[r["sample_id"]]["priority_review"]]
    if priority:
        preview(root,run,sorted(priority,key=lambda r:int(covered[r["sample_id"]]["peak_margin"]))[:5],
                "priority_examples.jpg")
    manifest=[dict(sample_id=r["sample_id"],seam_id=r["seam_id"],split=r["split"],label=r["label"],
        image_path=r["file"],sha256=r["sha256"],source_sha256=originals[r["sample_id"]],
        confidence=r["confidence"],priority_review=covered[r["sample_id"]]["priority_review"],
        touches_edge=covered[r["sample_id"]]["touches_edge"]) for r in rows]
    save_csv(run/"training_manifest.csv",manifest)
    counts=Counter((r["split"],r["label"]) for r in rows)
    manual=list(read_csv(root/"manual_boxes.csv"))
    reg=[float(r["correlation"]) for r in manual]
    md=f"""# 熔池与电弧区域裁剪记录

已逐张校验 {qc['verified']:,} 张训练用 PNG。可用 [训练输入清单](training_manifest.csv) 按原帧键和相机时刻关联电流、电压。图像存放在 [weld_cut_img](weld_cut_img/) 下，另存[原像素裁剪图](native_crops/)。未改写 F 盘原图和旧裁剪。

| 分组 | 正常 | 咬边 | 合计 |
| --- | ---: | ---: | ---: |
"""
    for name,s in (("训练","train"),("验证","val"),("测试","test")):
        md+=f"| {name} | {counts[s,'Normal']} | {counts[s,'Undercut']} | {qc['by_split'][s]} |\n"
    md+=f"""
## 取样和检测器

沿用 12 月 5 日的焊缝划分，先取两份英文清单的差集，再应用正常与咬边二分类、中文标签一致性和连续历史条件。由 2,166 个候选帧键筛出 1,515 个，覆盖 15 条焊缝。所有入选图像均从原图重新裁剪，旧裁剪图不混入训练输入。

单独使用 LC1700225003 作为检测器的标注来源。按同名匹配人工裁剪图和原图，恢复 {len(manual)} 个框，归一化相关系数最小 {min(reg):.4f}，平均 {np.mean(reg):.4f}。该系数只反映图像配准一致性。[人工框坐标](../manual_boxes.csv) · [原图配对示例](../manual_preview.jpg)

按时间先后使用 {config['train']} 帧训练、7 帧隔离、{config['validation']} 帧验证。单类别 YOLOv8n 为本项目 PyTorch 实现，训练采用随机初始化，输入 320 × 256，批量 {config['batch']}，共 {config['epochs']} 轮，设备 {config['device']}。以验证平均 IoU 选择第 {val['epoch']} 轮权重。验证集每张取最高置信度框，平均 IoU 为 {val['mean_iou']:.4f}，其中 {round(val['top1_iou50']*config['validation'])}/{config['validation']} 帧的 IoU ≥ 0.5。这是单缝内部验证，不能据此推断新焊缝上的 mAP 或缺陷检出率。

## 裁剪与核查

将框映射到 1280 × 1024 原图，向外取整后每边加 50 像素，越界截至原图边界。原像素裁剪宽、高的中位数为 {qc['median_native_wh'][0]:g} × {qc['median_native_wh'][1]:g}。训练图按原比例缩放并居中补灰边到 640 × 480。已复核每个框的外扩坐标、原图与裁剪图对应区域的像素一致性、缩放结果、文件哈希及分组。训练图有 {qc['unique_training_hashes']:,} 个不同哈希。

- {qc['border_clipped']:,} 张外扩框触及图像边界，受原图可见范围限制。[逐帧坐标](boxes.csv) 与 [按焊缝抽查](review_by_seam.jpg) 可供检查。
- {qc['low_confidence']} 张检测分数低于 0.25。优先复核集合另包括最亮区域落在框外、距边缘不足 25 像素或面积异常者，去重后共 {qc['priority_review']} 张。
- 对 320 × 256 灰度图计算 9 × 9 局部均值，最亮位置落在外扩范围内的有 {qc['peak_inside']:,}/{qc['verified']:,} 张。此项仅用于发现可能裁偏的图像，不能证明熔池完整覆盖。详情见 [逐缝核对](qc_by_seam.csv) 和 [逐帧复核](coverage.csv)。

绿色为预测框，橙色为外扩后裁剪框。下图依次为训练、验证和测试分组中分数居中的样本。

![裁剪对照](preview.jpg)
"""
    (run/"裁剪记录.md").write_text(md,encoding="utf8")
    print(qc)


if __name__=="__main__":
    import sys
    report(LOCAL,Path(sys.argv[1]))

