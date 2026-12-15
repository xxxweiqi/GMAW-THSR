# 熔池与电弧裁剪

在项目根目录依次执行以下命令。第一步筛选并复制原图，第二步恢复人工框、训练单类别 YOLOv8n 检测器，并完成检测框外扩与裁剪。第一步成功后再执行第二步。已有本地副本可以复用。两步都不会启动下游缺陷分类训练。

```powershell
python -B -u mbgn_real/stage_roi.py
python -B -u mbgn_real/roi_crop.py
```

## 清单和分组

本次使用 2026 年 12 月 14 日 F 盘核对生成的 selection.csv。按两份名单的差集、正常和咬边二分类、原中文标签一致性、16 帧历史和电信号覆盖规则筛选。1,515 帧里训练 929、验证 331、测试 255。三个分组各自保留完整焊缝身份。所有入选帧均使用同一检测器重新裁剪，包括旧目录中已有的 178 张，不与旧裁剪混用。

- data/roi_v1/selected.csv 记录下游帧键、类别与分组。cut 字段仅反映此前的裁剪覆盖。
- data/roi_v1/copy_plan.csv 列出 1,515 张原图和 147 对人工裁剪样例，预计 1.52 GB。复制后 copied.csv 记录各文件 SHA-256。
- 仅使用 LC1700225003 的配对样例训练和验证检测器。该焊缝没有进入下游分类数据。原图与人工裁剪图按同名匹配，先尝试平移匹配，必要时用 SIFT 与稳健仿射估计恢复缩放，拒绝不可靠的配对。检查 manual_boxes.csv、manual_preview.jpg 和可能生成的 registration_review.csv。
- 按时序前 110 对用于训练，接下来的 7 对作为间隔，最后 30 对用于验证。匹配失败的帧不参与拟合和评价。该验证只代表同一焊缝另一时间段，不能说明所有目标焊缝的定位精度。

## 训练与裁剪

使用 [YOLOv8 的公开网络配置](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/v8/yolov8.yaml) 对应的 n 规模结构，由项目内 PyTorch 代码实现，单类别为熔池与电弧联合区域。从随机权重开始训练，默认 45 轮，批量 4，检测输入 320 × 256。采用 C2f、SPPF、三尺度解耦检测头、任务对齐分配、CIoU 和分布焦点损失。验证集以最高置信框的平均 IoU 选择权重。没有使用原论文的权重，亦不引用其 mAP 作为本次成绩。默认 CPU，以避开本机旧版 CUDA 环境的显存及系统内存压力。

每帧保留得分最高的一处联合区域。框映射回原图，左上坐标向下取整、右下向上取整，四边各向外增加 50 个原图像素，越界处截断。原尺寸裁剪图和等比缩放至 640 × 480 并居中补灰边的训练图均以无损 PNG 单独保存。框坐标采用左闭右开规则。裁剪结果在 data/roi_v1/run_日期_时间/ 下，每次运行使用新目录。

| 文件 | 用途 |
| --- | --- |
| yolov8n_pool.pt | 当前训练的最佳验证权重 |
| detector_history.csv、validation.json、validation_boxes.csv | 各轮损失和验证集定位结果 |
| boxes.csv | 每帧的原图坐标、扩框坐标、置信度、补边、分组和输出指纹 |
| native_crops/ | 原分辨率外扩裁剪结果 |
| weld_cut_img/ | 下游 640 × 480 输入 |
| review_by_seam.jpg | 各焊缝置信度最低样本的原图标框和裁剪结果 |
| review.csv | 置信度低于 0.25、触边、原始检测面积占比小于等于 4% 或大于等于 80% 的待复核图像，仅在有标记时生成 |
| summary.json | 检测分组计数和需复核数量 |

[本次裁剪记录](../data/roi_v1/run_20261214_pool/裁剪记录.md) 给出具体计数和示例。qc.json 是裁剪结果完成逐张校验的标记。training_manifest.csv 保留每张训练输入对应的分组、原图和裁剪图指纹。

## 使用结果

训练前先查看 manual_preview.jpg、review_by_seam.jpg 以及 review.csv 中的样本，确认没有漏掉电弧和熔池或检测到其他强光。低置信度框也保留在输出中，需复核，不能把检测器的置信度当作真实覆盖率。请勿按测试缝的缺陷标签调整检测器。

确认使用某次结果后，可在项目根目录的 PowerShell 执行以下命令，将 run_日期_时间 换为对应文件夹名。

```powershell
python -B -u mbgn_real/run.py --audit --crops ".\data\roi_v1\run_日期_时间\weld_cut_img"
python -B -u mbgn_real/run.py --crops ".\data\roi_v1\run_日期_时间\weld_cut_img"
```

未加 --crops 时，原入口仍检查 F 盘原有的 weld_cut_img 文件夹。
