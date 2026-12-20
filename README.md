# GMAW-THSR · 热历史与时空配准约束下的 GMAW 多模态缺陷事件识别

[中文论文 PDF](paper_writing/draft_03_zh.pdf) · [English manuscript](paper_writing/draft_03.pdf) · [汇报 PPT｜贡献与验证版](slides/GMAW_热历史与时空配准_贡献与验证版.pptx) · [实验结果](#实验结果) · [运行说明](#运行说明)

**当熔池图像和最近 100 ms 的电流、电压都很相似时，更早的功率历史能否帮助定位咬边？** 本项目研究熔化极气体保护焊（GMAW）过程中的这一问题。输入为熔池图像、电流和电压，输出为咬边概率及合并后的报警区段。

> **当前结论（2026-12-20）**　单帧实验中，历史功率让已见焊缝的平均精确率（AP）提高了 0.0256，但在整条焊缝留出的五折实验中平均下降了 0.0108。八帧模型冻结视觉主干后多检出 8 个候选事件，同时多出 68 次未匹配报警。现有结果尚未证明热历史能改善新焊缝上的事件检出。

## 研究背景

焊后检查关注咬边出现在焊缝的哪一段。过程传感器记录的却是某一时刻的电信号和熔池外观。即使瞬时功率接近，前一段时间的能量输入也可能不同。要判断这段历史是否有用，需要回答三个问题。

- **历史信息**　固定图像、短窗波形和模型参数量，只替换功率特征，咬边帧能否排得更靠前？
- **时空配准**　相机时刻、电信号采样点和焊后缺陷位置能否对应到同一段焊缝？
- **报警代价**　连续阳性帧合并为报警后，多检出的事件伴随多少次误报？

当前任务为弱正常（Normal）与咬边（Undercut）二分类。弱正常表示现有标注未指示咬边，不能据此排除其他缺陷。相机与电信号的时间对应仍依赖离线估计，焊后位置映射和事件边界还需独立核验。详见[数据字典](data_inventory/data_dictionary.md)和[模态对应关系](data_inventory/modality_mapping.md)。

## 研究方法

### 单帧对照如何分离功率历史的作用

以估计拍摄时刻为锚点，取此前 100 ms 的电流和电压。两个 Thermal-MBGN 模型共享相同的输入形式和网络结构，门控分支都接收四个数，区别在于它们取自哪段时间。

| 模型 | 门控分支输入 | 取样范围 |
| --- | --- | --- |
| M1 短窗功率 | 四段平均功率 | 最近 100 ms，每段 25 ms |
| M2 历史功率 | 四个时间尺度的指数加权功率状态 | 截止于上述短窗开始之前 |

![单帧模型的取样区间与四尺度功率历史](paper_writing/fig&table/draft_03_zh/png/Fig1.png)

### 八帧模型如何形成报警

1. **构造热历史**。V4 以电功率 $P_k=U_k I_k$ 驱动一阶递推，参考功率为 12,000 W，时间常数分别为 0.15、0.35、0.75 和 1.50 s。每帧读取短窗开始前的状态，避免短窗和历史重复计入同一批采样点。

$$
z_k^{(\tau)}=\alpha_k z_{k-1}^{(\tau)}+(1-\alpha_k)\frac{P_k}{P_{\mathrm{ref}}},\qquad
\alpha_k=\exp(-\Delta t_k/\tau)
$$

2. **融合八帧观测**。ResNet-18 编码灰度熔池图像，一维残差卷积编码电流、电压，因果时序卷积提取各自的变化。逐帧加入四尺度热历史、短窗功率与帧间隔，将注意力汇总特征与末帧特征拼接，预测末帧咬边概率。
3. **合并与匹配**。固定阈值为 0.5，仅合并同一片段内序号连续且时间间隔不超过 200 ms 的阳性末帧。在实际可评时间范围内，以时间交并比（IoU）至少 0.1 为条件，将报警与候选事件一对一匹配。

热历史状态是无量纲的功率历史代理量，不能直接解释为熔池温度或实际储热量。参见 [V4 网络与配置](mbgn_real/thermal_v4/README.md)、[事件匹配实现](mbgn_real/thermal_v4/event_metrics.py)和[汇报第 3 页](slides/GMAW_热历史与时空配准_贡献与验证版.pptx)。

## 实验结果

### 单帧模型在已见焊缝与新焊缝上的表现

两种划分使用同一批 15 条工业焊缝的 2,100 帧，其中弱正常 1,172 帧、咬边 928 帧。AP 以咬边为正类，差值按未舍入的 M2 减 M1 计算。

| 评价条件 | 训练 / 验证 / 测试 | 汇总方式 | M1 AP | M2 AP | ΔAP |
| --- | --- | --- | ---: | ---: | ---: |
| V2 按帧混合，测试焊缝已见 | 1,303 / 427 / 370 帧 | 同一划分，3 个训练种子均值 | 0.6340 | 0.6596 | **+0.0256** |
| V3 整缝留出，测试焊缝未见 | 每折 9 / 3 / 3 条焊缝 | 5 折算术均值 | 0.5346 | 0.5238 | **−0.0108** |

![按训练种子和焊缝留出折次配对比较短窗与历史功率](paper_writing/fig&table/draft_03_zh/png/Fig4.png)

V2 的三个种子均有提升，V3 的五折均未提高。V3 中 M2 的平均总体 AUROC 为 0.6206，限制为同一条焊缝内的正负帧配对后为 0.4888。总体排序包含不同焊缝之间的比较，因此还需单独检查模型能否在一条焊缝内定位异常。

[逐次运行结果](paper_writing/fig&table/draft_03/tables/by_run.csv) · [均值与同缝指标](paper_writing/fig&table/draft_03/tables/means.csv) · [同缝与跨缝排序图](paper_writing/fig&table/draft_03_zh/png/Fig8.png)

### 八帧模型的事件检出与报警代价

V4 使用 [mixed_41_L8 划分](mbgn_real/mixed_v4/README.md)。训练和验证来自同一批 15 条焊缝，按片段隔离，互不共用原始帧。训练集有 1,688 个窗口，验证集有 422 个窗口，覆盖 21 个候选咬边事件。以下均为**验证集**结果，三组均保留热历史。

| 训练方式 | 末帧 AP | 检出事件 | 事件召回率 | 未匹配报警 | 事件 F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| R0 微调视觉主干最后两个残差阶段 | 0.5438 | 9 / 21 | 42.9% | 53 | 0.2169 |
| R1 冻结视觉主干 | 0.5341 | 17 / 21 | 81.0% | 121 | 0.2138 |
| R2 在 R0 基础上按事件加权 | 0.5259 | 9 / 21 | 42.9% | 54 | 0.2143 |

冻结视觉主干提高了召回率，但事件 F1 未提高。按事件加权后检出的仍是基线找到的 9 个事件。未匹配报警按次数统计，当前没有足够的长度标定依据将其换算为每米误报数。

[论文事件结果表](paper_writing/fig&table/draft_03_zh/T3.tex) · [训练与验证诊断图](paper_writing/fig&table/draft_03_zh/png/Fig11.png) · [报警分段示例](paper_writing/fig&table/draft_03_zh/png/Fig12.png)

**下一步验证**　在整缝留出条件下固定八帧网络、训练预算和评价区间，比较正确配对的功率历史、同缝打乱的历史和去掉历史三种条件。完成时间与焊长标定后，在相近的每米误报水平下比较新焊缝的事件召回率。

## 项目目录

| 路径 | 内容与用途 |
| --- | --- |
| [GMAW_Physics_Event_Research_Pack_v1/gmaw_phys_event_v1](GMAW_Physics_Event_Research_Pack_v1/gmaw_phys_event_v1/) | 合成数据、数据格式、参考模型、训练与事件评价脚本 |
| [data_inventory](data_inventory/) | 数据审计、标注与配准检查、[咬边事件统计](data_inventory/undercut_events/)、[V2 图表](data_inventory/figures/Thermal_MBGN_V2/) |
| [mbgn_real/thermal_v2](mbgn_real/thermal_v2/) · [thermal_v3](mbgn_real/thermal_v3/) | 单帧模型、混合划分与整缝留出实验 |
| [mbgn_real/sequence_dataset_v4](mbgn_real/sequence_dataset_v4/) · [mixed_v4](mbgn_real/mixed_v4/) | 完整帧索引、熔池区域筛选、序列构造与当前片段划分 |
| [mbgn_real/thermal_v4](mbgn_real/thermal_v4/) | 八帧模型、[实验配置](mbgn_real/thermal_v4/configs/)、训练、预测和事件评价 |
| [paper_writing](paper_writing/) | 论文、参考文献、[图表源码与汇总表](paper_writing/fig&table/) |
| [slides](slides/) | 贡献与验证版汇报 PPT |

## 运行说明

以下命令在 Windows PowerShell 中执行。各节均从仓库根目录开始。

```powershell
git clone https://github.com/xxxweiqi/GMAW-THSR.git
cd GMAW-THSR
```

### 1. 用公开合成数据跑通流程

研究包提供 9 条合成焊缝，适合检查数据读取、训练、事件评价和绘图。参考环境为 Python 3.12、PyTorch 2.6.0，可使用 CPU。以下命令使用独立虚拟环境，无需激活。

```powershell
py -3.12 -m venv .venv
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
Push-Location GMAW_Physics_Event_Research_Pack_v1/gmaw_phys_event_v1
& $py -m pip install -r requirements.txt
& $py scripts/validate_data.py --data dataset_demo
& $py run_demo.py --device cpu --epochs 1 --out results/readme_demo
Pop-Location
```

校验通过时输出 `"ok": true` 和 `"synthetic": true`。演示写入研究包内的 `results/readme_demo/`，再次运行需更换输出目录。合成结果仅用于验证软件流程。详见[研究包说明](GMAW_Physics_Event_Research_Pack_v1/gmaw_phys_event_v1/README.md)和[数据格式](GMAW_Physics_Event_Research_Pack_v1/gmaw_phys_event_v1/docs/data_contract.md)。

### 2. 查看 V4 实验计划并运行真实数据实验

真实实验使用独立的 PyTorch 环境。公开仓库提供模型代码、配置和汇总结果，原始工业记录、逐帧标签和预测明细、预处理缓存及权重保留在本地。仅克隆仓库无法重训论文模型。

1. 依照[序列数据说明](mbgn_real/sequence_dataset_v4/README.md)核对图像、波形、时间索引和有效熔池区域，按[混合划分说明](mbgn_real/mixed_v4/README.md)准备 `data/sequence_dataset_v4/mixed_41/{train,val}.csv` 及其引用的数据。
2. 对照[基础配置](mbgn_real/thermal_v4/configs/base.yaml)检查本地路径、计算设备和 ResNet-18 权重 `data/thermal_mbgn/resnet18-f37072fd.pth`。在已配置的 V4 环境中先查看计划。

```powershell
python -s -B -X utf8 -m mbgn_real.thermal_v4.train --experiment E6 --seed 42
```

确认输出协议为 `mixed_41_L8`，末尾应显示 `PLAN ONLY`。数据、权重和运行环境就绪后，如需执行一轮训练检查，可运行下列命令。单轮检查不等同于完整实验。

```powershell
python -s -B -X utf8 -m mbgn_real.thermal_v4.train --experiment E6 --seed 42 --epochs 1 --execute-train
```

完整训练、断点恢复和冻结后评价见 [V4 运行说明](mbgn_real/thermal_v4/README.md)。单帧实验请分别使用 [V2 数据准备与训练](mbgn_real/thermal_v2/README.md)和 [V3 整缝留出实验](mbgn_real/thermal_v3/README.md)的入口。

## 论文与汇报

| 材料 | 在线阅读与下载 | 配套文件 |
| --- | --- | --- |
| 中文论文第三稿 | [PDF](paper_writing/draft_03_zh.pdf) | [LaTeX](paper_writing/draft_03_zh.tex) · [BibTeX](paper_writing/draft_03_zh.bib) · [中文图表](paper_writing/fig&table/draft_03_zh/) |
| English manuscript, draft 3 | [PDF](paper_writing/draft_03.pdf) | [LaTeX](paper_writing/draft_03.tex) · [BibTeX](paper_writing/draft_03.bib) · [Figures and tables](paper_writing/fig&table/draft_03/) |
| 热历史与时空配准 · 贡献与验证版 | [查看 PPTX](slides/GMAW_热历史与时空配准_贡献与验证版.pptx) · [下载 PPTX](https://github.com/xxxweiqi/GMAW-THSR/raw/refs/heads/main/slides/GMAW_热历史与时空配准_贡献与验证版.pptx) | 第 3 页介绍模型，第 4 页比较实验，第 5 页列出验证计划 |
| 早期单帧实验 | [第二稿修订版 PDF](paper_writing/draft_02_revised.pdf) | [修订版源码包](paper_writing/draft_02_revised_source.zip) · [V2 中文图集](data_inventory/figures/Thermal_MBGN_V2/Figures_CN.pdf) |

论文为研究草稿。编译第三稿时保留 `paper_writing/fig&table/` 的相对路径，参见[中文图件与复现说明](paper_writing/fig&table/draft_03_zh/README.md)。部分图件的重新生成依赖本地逐帧数据，可直接查看已归档的 PDF、PNG 和汇总表。
