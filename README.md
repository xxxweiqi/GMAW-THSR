# GMAW-THSR

**Electrical power history for multimodal undercut classification in gas metal arc welding**

本次实验使用同一熔池图像和图像估计时刻前 100 ms 的电流、电压，比较门控分支引入更早的功率历史后，咬边识别表现如何变化。

[论文 PDF](paper_writing/draft_02.pdf) · [LaTeX 主文件](paper_writing/draft_02.tex) · [完整论文源码包](paper_writing/draft_02_source.zip) · [中文汇报图集](data_inventory/figures/Thermal_MBGN_V2/Figures_CN.pdf) · [英文图表和图注](data_inventory/figures/Thermal_MBGN_V2/Paper_figures.pdf)

## 实验设计与结果

15 条焊缝共 2,100 帧，正常 1,172 帧、咬边 928 帧。按帧标签分层随机划分，训练、验证、测试分别为 1,303、427、370 帧。划分种子为 42，三个模型各用 42、17 和 73 三个训练种子。表中为三次测试均值，咬边为正类。

|模型|门控条件|参数量|AP|焊缝内 AUROC|总体 AUROC|Macro-F1|
|---|---|---:|---:|---:|---:|---:|
|M0|无额外条件|13,757,830|0.6365|0.6188|0.7326|0.6688|
|M1|100 ms 短窗内四段平均功率|13,774,886|0.6340|0.6142|0.7351|0.6753|
|M2|短窗之前的四个指数加权功率|13,774,886|0.6596|0.6340|0.7374|0.6792|

M2 的 AP 在三个种子下均高于 M1。移除与训练短窗重叠的 28 个测试帧后，M2 和 M1 的 Macro-F1 分别为 0.6663 和 0.6666。剔除的帧全部为咬边，类别比例也发生了变化。

**适用范围**　训练、验证、测试均包含同一批焊缝。当前结果衡量已观测焊缝上的逐帧分类。跨焊缝泛化、事件级定位和硬件同步仍需验证。时间匹配使用图像时间编号和整段记录时长进行离线估计。电功率历史是热历史的代理量。

## 如何核对论文

|内容|代码与记录|
|---|---|
|图像裁剪及时间映射|[检测器](mbgn_real/yolov8_pool.py) · [原图外扩](mbgn_real/thermal_v2/crops_v2.py) · [时间和样本筛选](mbgn_real/thermal_v2/plan_v2.py)|
|热历史及网络|[信号与热历史](mbgn_real/thermal_mbgn/inputs.py) · [融合网络](mbgn_real/thermal_mbgn/model.py) · [矩形输入适配](mbgn_real/thermal_v2/engine_v2.py)|
|训练与评估|[混合划分](mbgn_real/thermal_v2/mixed_split.py) · [训练入口](mbgn_real/thermal_v2/runner_v2.py) · [实验配置](data_inventory/figures/Thermal_MBGN_V2/results/protocol.json)|
|逐轮记录和测试表现|[110 条训练记录](data_inventory/figures/Thermal_MBGN_V2/tables/04_history.csv) · [9 次结果与混淆计数](data_inventory/figures/Thermal_MBGN_V2/tables/05_runs.csv) · [各次配置和阈值](data_inventory/figures/Thermal_MBGN_V2/results)|
|对照与诊断|[配对差值](data_inventory/figures/Thermal_MBGN_V2/tables/05_M2_minus_M1.csv) · [逐焊缝结果](data_inventory/figures/Thermal_MBGN_V2/tables/07_by_weld_means.csv) · [时间重叠分析](data_inventory/figures/Thermal_MBGN_V2/tables/08_subset_means.csv)|
|论文图表|[9 张插图及 4 张表格](paper_writing/fig&table) · [中英文图表目录](data_inventory/figures/Thermal_MBGN_V2) · [制图脚本](data_inventory/figures/Thermal_MBGN_V2/source)|

## 编译与复现

在 `paper_writing` 中使用 XeLaTeX 和 BibTeX，可执行 `latexmk -xelatex draft_02.tex`。单独编译时保留 `draft_02.bib` 和 `fig&table` 相对路径。编译论文无需训练数据。

[数据准备说明](mbgn_real/thermal_v2/README.md)及[绘图说明](data_inventory/figures/Thermal_MBGN_V2/README.md)中部分路径指向本机档案。重新训练或从逐帧数据重绘需要原始工业记录、数据索引、预处理缓存及相应权重。在具备这些文件的 Windows 实验环境中，激活训练所用的 Python 环境，在项目根目录依次执行以下命令。

```powershell
python -B -u mbgn_real/thermal_v2/stage_v2.py
python -I -S -X utf8 -B -u mbgn_real/thermal_v2/offline_train.py
```

正式实验归档标识为 `mixed_42/run_602800d60a8f64ea_1eeda668_imagenet`。

仓库收录论文中的示例图与统计结果。原始数据目录、单帧标签和预测清单、波形采样表、模型权重及缓存保留在本地。早期研究包中的合成演示结果与本次真实数据实验分开管理。
