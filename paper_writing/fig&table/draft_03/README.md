# draft_03 ｜ 复现与证据索引

2026-12-20。内部研究稿。源表含工业数据的衍生预测及焊缝标识，未确认对外发布授权。未重新训练。请保留 fig&table/draft_03 目录结构。

## 从快照重建

在 paper_writing 中使用有 Arial 的 Python 环境。requirements.txt 记录本机版本。图表从 source 下的 CSV 生成，不需要访问原始工业记录。使用 XeLaTeX、BibTeX 编译。

~~~powershell
python -m pip install -r "fig&table/draft_03/requirements.txt"
python "fig&table/draft_03/figures.py"
xelatex -halt-on-error draft_03.tex
bibtex draft_03
xelatex -halt-on-error draft_03.tex
xelatex -halt-on-error draft_03.tex
~~~

figures.py 自动运行 analyse.py 和 tables.py。pdf 为印刷矢量，svg 保留文字，png 为 300 dpi 检查图。T1–T3.tex 为原生可编辑表格。表题及图注在正文。check.png 和 pages.png 是检查用缩略图。audit.txt 为复算及画布审计，audit 下有画像与原始文件 SHA-256。复制到不同系统后需重新核对字体。

仅在原仓库需要刷新主对照或帧对分析时，在运行 figures.py 之前依次运行同目录 extract.py 和 pairs.py。前者复核预测、划分与端点，后者读取本地裁图和缓存生成同缝帧对汇总。没有重新训练、随机模拟或生成信号。bootstrap.csv 保存原分析的 5,000 个差值，只重算百分位。配对代码源自 slides/evidence，适配了目录深度。nature_style.py 来自 Alto-R/nature-figure-craft 的 nature-figure-production，保留原作者 Churui Huang 与 MIT 标识。选图参考 chart-type-chooser（CC BY 4.0）。

## 模板重排版 · 图表索引

正文按 paper_template.tex 的六个一级标题和七个方法、数据与实验设计子标题组织。图件本身宽 180 mm，置于 A4 宽度中央。正文页边距 25 mm。采用英文，署名和单位取自模板。全部图文均从本目录快照复现。使用原仓库重新收集训练日志及 E6 回放时，先运行 collect_extra.py。figures.py 自动运行 extra.py、event_case.py、tables.py 和 analyse.py。部分源表为现有实验结果快照，不依赖在线数据库。文件名 Fig1 至 Fig12 对应正文顺序。T0 至 T3 分别对应表 1 至表 4。

|图|证据、单位与绘制方式|
|---|---|
|1|M1 四个 25 ms 窗口与 M2 历史状态的时间支持示意、指数核解析曲线。核曲线不是温度测量。|
|2|根据 mbgn_real/thermal_mbgn/model.py 的 forward 及 BiFPN 实现绘制，单独展示历史条件与特征金字塔。|
|3|splits.csv 和 weld_key.csv 的焊缝角色矩阵及分区总数，明细见 tables/class_counts.csv。|
|4|主结果。V2 三种子、V3 五折全部配对，按各自协议计算平均差。|
|5|V3 十份 history.csv，五折均值和最小至最大范围。不同 BCE 坐标轴已在图注说明。|
|6|V3 M1/M2 分别汇总验证与折外测试，均按每折验证阈值。表内记录 2,100 帧每阶段各一次。没有伪造训练集逐帧预测。|
|7|相似帧对的逐缝分组差异及时间间隔敏感性。|
|8|V3 折内总体与同缝、异缝 AUROC，三条单类缝保留 NA。|
|9|单缝亮度和功率的偏移扫描，与冻结模型历史置换分开展示。|
|10|序列长度、间隔门限与事件覆盖，另列混合验证报警。|
|11|E6 R0 训练/验证第 1、11 轮固定权重回放。0.5 阈值。两套矩阵均以真实类为行、预测类为列。tables/confusion.csv 保留原始计数。|
|12|data_inventory/milestone_20261205/delivery_v1/industrial_validation_case.csv 和 industrial_validation_check.json 中的实际影像侧案例，位置是名义值。|

色盲友好蓝圆和朱红菱形编码 M1/M2。混淆矩阵统一按行比例使用蓝色单向色阶及文字双重编码。纸面 Arial 6.5–7 pt，面板字母 8.5 pt，PDF 嵌入字体和 SVG 文字由脚本断言。12 张图单独 PNG 供查验。审计结果见 audit.txt。图表来自既有记录，未训练新模型。导出应遵守工业数据授权。

## 对应原件（路径相对仓库根）

- 首先区分 data_inventory/milestone_20261205/delivery_v1/交付清单.md 的 RT 候选、图像验证和演示流程。137 个 RT 候选与 120 个标签事件无已验证一一映射。未使用合成性能。
- 表 3 和图 9a 分别来自 data/mbgn_analysis/suite_20261214_135206_496844/{metrics_by_seed,posthoc_adjacency}.csv 与 timing_20261214_160519_418782/offset_profiles.csv。前者 24 次网络、1 次线性。后者单缝，805 行含五个尺度。
- 早期门控来自 data/thermal_mbgn/run_8d299083da1eecdf_a65f2ac9_imagenet/summary.csv。灰度 B2/B3 见 data/v1_b2_b3_cv5/diagnostics_run_20261219_174643_205820/report.md。V2 直接短窗重叠敏感性沿用 paper_writing/draft_02_revised.tex，未在本包重算该子集。
- 图 4、8、9b 和表 2 见 data/thermal_v2/mixed_42、data/thermal_v3/V3_2bbc2b3d7d8d 及 paired_42_20261219/runs。前两折及后三折分别读取。按未舍入逐缝值复算改善 5/12，旧报告的 4/12 未采用。sample80 和 fold1 M0/M3 均单列。容量对照来自 data/thermal_v3/R3_M1_lite130_42_20261219/analysis/summary.csv。焊缝代码见 tables/weld_key.csv。
- 图 7 新增事后描述分析。data/thermal_v2/mixed_42/training_manifest.csv 与 samples_602800d60a8f64ea/*.npz 提供图像路径、信号及历史。source/pairs.csv 为 15 缝×2 间隔×4 比例×3 分组。中心正方形只用于距离分析，未改训练裁图。历史差异和时间距离有混杂。
- 图 10 与表 4 来自 data/sequence_dataset_v4/metadata 的正式核验表及 data/thermal_v4/diagnostics/R2_event_bce_20261219_121341/comparison.csv。130 行事件中 10 行组外。V4 首折、balanced_411 的单轮试跑用于流程核验。mixed_41 诊断另见 run_20261218_230734_647895/overfit/E6_diagnosis.md。V4 的 R1/R2 编号与 V3 不同。R0/1/2 的阈值均固定 0.5，另含验证集选阈结果但未作为独立测试。
- 正式定稿前需确认单位、通讯信息、作者贡献、经费、利益冲突与数据许可，新增独立焊缝、硬件同步、行走轨迹、焊趾位置及焊后边界复测。没有据当前数据推算连续工业误报率。

