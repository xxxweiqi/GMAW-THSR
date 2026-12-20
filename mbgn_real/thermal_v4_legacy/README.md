# 旧五折兼容归档

仅用于核对旧运行。严禁与新划分混用。

# GMAW 热历史多模态时序识别 V4

本目录为独立的 PyTorch 实验实现，任务是利用窗口截止时可获得的熔池灰度图、电流、电压及电功率代理量，预测末帧的咬边标签。它借鉴 MBGN、Mobaraki 等人的时间加权和 V1 研究包。没有声称复现论文原网络。当前仅完成无训练接口检查，未产生模型性能。

## 1. 从哪里开始

在 **Git 仓库根目录** 使用 PowerShell。示例均为模块入口，保留 `-s -B -X utf8`。不要调用 V3 的启动或检查脚本。

```powershell
$py = 'D:/100_research/110_tools/Anaconda/envs/pytorch/python.exe'
$cpu = 'D:/100_research/110_tools/Anaconda/envs/d2l/python.exe'

# 环境、计划与无训练检查
& $py -s -B -X utf8 -m mbgn_real.thermal_v4_legacy.check_environment
& $py -s -B -X utf8 -m mbgn_real.thermal_v4_legacy.train --experiment E6 --fold 1 --seed 42
& $py -s -B -X utf8 -m mbgn_real.thermal_v4_legacy.run_experiments --experiments E5 E6 --folds 1 2 3 4 5
& $py -s -B -X utf8 -m mbgn_real.thermal_v4_legacy.check_model --device cuda --random-only
& $cpu -s -B -X utf8 -m mbgn_real.thermal_v4_legacy.check_model --device cpu --random-only
```

不加 `--random-only` 的 check_model 在 F 盘可用时额外读取第 1 折固定训练清单的**一个**真实批次，由 E6 做 eval、no_grad 前向。这个接口探针只用固定量纲除数，检查形状及有限性，不拟合归一化、不输出分类分数。F 盘离线时记录跳过真实批次。检查不会实例化优化器。检查 JSON 位于本代码目录，真实批次核验见 checks_cuda.json，扩展变体随机张量检查见 checks_cuda_random.json、checks_cpu_random.json。

本机情况

- 旧训练环境为 Python 3.8.20、torch 1.10.1、torchvision 0.11.2、CUDA 构建 11.3、RTX 4060 Laptop GPU 8188 MiB。实测 GPU 无梯度及 AMP 前向。不能从该峰值推定反向、优化器状态和长时运行需要的显存。
- 直接导入旧环境的 pandas 会受到用户包路径和 six 缺失影响。包入口先加载本环境 torch，再在 Python 3.8 进程内短时追加相邻 d2l 的 site-packages，用于 six、dateutil、PyYAML 等纯 Python 依赖，随后移除。没有写入环境。不要把另一个环境整体前置到 PYTHONPATH。
- 旧环境绘图依赖不完整。绘图单独交给 d2l 的 Python 3.9.25、Matplotlib 3.7.2。其 torch 2.0.0+cpu、torchvision 0.15.1+cpu 可作接口检查。迁移时调整 base.yaml 的 plot_python，需本地 torch、torchvision、Pillow、pandas、numpy、scipy、PyYAML 和可用的 Matplotlib。模型权重只读本地文件。

## 2. 文件与配置

| 位置 | 职责 |
| --- | --- |
| configs/base.yaml | 设备、种子、路径、训练超参数、时间编码、损失与事件规则 |
| configs/experiments.yaml | E0–E7 和两个单模态基线的允许输入 |
| configs/ablations.yaml | 热尺度、时间长度、模态、融合与损失的覆盖项 |
| utils.py、check_environment.py | 配置检查、哈希、种子、设备与本机版本 |
| data_adapter.py | 固定成员核对、跨长度对齐、预计算矩形功率、热历史对照、训练折归一化 |
| models/encoders.py | 共享灰度 ResNet、共享波形残差 CNN、功率、时间差、热状态编码 |
| models/temporal.py | 因果 TCN、可切换单向 GRU/LSTM、注意力和均值池化 |
| models/fusion.py、models/multimodal_model.py | 拼接、门控、跨模态注意力、分支开关、统一分类器和特征导出 |
| losses.py、trainer.py | 损失、实际权重分母累积、训练、验证、断点、权重和阈值冻结 |
| train.py、run_experiments.py | 单项和顺序批量入口，无显式授权只打印计划 |
| predict.py、evaluate.py | 冻结模型推理、逐帧输出、独立测试入口 |
| metrics.py、event_metrics.py | 帧级曲线与指标、候选事件一对一匹配 |
| plot_results.py | 仅从已完成实验绘制 PNG、可编辑文字 PDF 与对比图 |
| check_model.py | 禁用梯度的接口、因果性、损失、评价及成员核验 |

加载顺序为 base、命名实验、单个 variant，最后显式 fold 和 seed 生效。需要组合消融时可在 ablations.yaml 新增一行，例如 `L8_mix: {length: 8, common: true, heat: mix}` 并配合 E5。保持同一比较组其他参数与数据支持范围一致。通用接口为 `build_model(config('E6'))`，模型默认返回原始 logits；`explain=True` 额外返回中间特征字典。

## 3. 输入与因果约束

- 只读取 data/sequence_dataset_v4。主实验每折训练仅调用已有 `make_train_loader(dynamic=False)`，以 train_2to1/fold_N/train.csv 核对成员。原接口内部可能创建采样器对象，但固定路径不会迭代动态采样器。V4 新加载器只打乱已选清单的顺序。验证和测试按 splits/fold_N/val.csv、test.csv 的自然分布逐项核对。不合并各折，不改原文件。
- 以固定训练清单的 validation.json、原 V4 的 checksums.json 对三份清单做 SHA-256 校验。核对折角色、末帧、事件和标签。测试清单身份检查不读取测试批次。E0/E2 从同一窗口取末帧图像。E0、电信号当前帧对照仅取末帧短窗。
- 模型仅接收启用的 images、signals、thermal、power、delta_t。label 和 loss_weight 只用于损失与计算指标，meta 只供导出和事件对齐。历史标签、焊缝号、路径、事件信息和位置不作为网络特征。
- 相机与电信号的对应关系沿用 V4 完整记录跨度的离线估计。100 kHz 电窗口为 [a,b)，10000 点，z 截止到 a 之前，至少 7.5 s 预热。因果性相对已估计时轴成立，未验证硬件同步或真实在线时钟。
- 训练开始后才从当前固定训练子集拟合电流、电压各通道的均值和标准差，按窗口出现次数计入重叠帧，当前模式只计末帧。功率和各尺度同理。冻结后写 normalization.json 并应用于验证和测试。保留跨样本绝对幅值差异。图像使用固定灰度常数。delta_t 保留秒，首位为 0。验证和测试不使用增强，训练可启用整段一致的水平翻转。

### 主实验和共同末帧的实际身份检查

表中为正常 / 咬边窗口数。共同列取原固定清单或自然清单和 common_anchors 的交集，并按 anchor 连接相应长度的原索引，保持原末帧顺序。跨长度比较使用原始 frame_id，sample_id 前缀会随长度改变。交集没有重新平衡。

| 折 | 主实验训练 | 共同训练 | 共同验证 | 共同测试 | 共同训练焊缝数 |
| --- | --- | --- | --- | --- | --- |
| 1 | 752 / 376 | 602 / 336 | 6243 / 107 | 10949 / 175 | 9 |
| 2 | 896 / 448 | 785 / 407 | 8953 / 104 | 6243 / 107 | 8 |
| 3 | 884 / 442 | 737 / 387 | 11525 / 127 | 8953 / 104 | 7 |
| 4 | 884 / 442 | 727 / 386 | 9143 / 105 | 11525 / 127 | 8 |
| 5 | 802 / 401 | 619 / 338 | 10949 / 175 | 9143 / 105 | 8 |

所有主实验每折 9 / 3 / 3 条焊缝。共同集合第 1 折测试、第 5 折验证只剩 2 条有效焊缝。评价时仍按原分组列出无窗口焊缝，候选事件按当前可评价末帧再统计。主实验 8 帧和 variant L8 对应不同样本支持，不混合比较。

## 4. 网络与物理变量

| 模块 | 输入 | 输出 |
| --- | --- | --- |
| 共享灰度 ResNet-18，移除 fc | B × L × 224 × 224 → BL × 1 × 224 × 224 | B × L × 512 |
| 线性投影、LayerNorm、GELU、Dropout | B × L × 512 | B × L × 128 |
| 视觉因果 TCN | B × L × 128 | B × L × 128 |
| 电流与电压共享 1D-CNN | B × L × 2 × 10000 | B × L × 128 |
| 电信号因果 TCN | B × L × 128 | B × L × 128 |
| 100 ms 平均电功率 MLP | B × L × 1 | B × L × 16 |
| 四尺度热历史 MLP | B × L × 4 | B × L × 32 |
| 帧间隔 MLP | B × L | B × L × 8 |
| 全分支拼接、投影 | B × L × 312 | B × L × 256 |
| 时间打分与池化 | B × L × 256 | B × L 权重、B × 256 上下文 |
| 末帧与上下文拼接 | 两个 B × 256 | B × 512 |
| 分类头 | 512 → 128 → 1 | B 个 logits |

灰度 ResNet 使用本地 data/thermal_mbgn/resnet18-f37072fd.pth，校验完整 SHA-256 后严格加载。第一层三个通道卷积核沿通道求和。对于同一份标准化灰度输入，这与复制成三个相同通道的首层卷积响应等价。固定灰度均值 0.449、标准差 0.226 取自常见三通道归一化常数的近似平均值，不声称等同于逐通道 RGB 标准化。fine_tune 选 frozen、late 或 full，默认 late，仅开放 stage 3、4 和新增模块。所有主干 BN 运行统计保持 eval，解冻层仿射参数可训练。

波形分支直接复用 thermal_mbgn.model.Residual1D。卷积下采样后经过 32、64、128 通道残差层和自适应平均池化，GroupNorm 限定在每一帧的已观测短窗内。两个 temporal 分支各自实例化。TCN 每层使用卷积核 3，膨胀率 1、2、4，左填充、逐时刻 LayerNorm 与残差，理论感受野 15 帧。L16 的末步 TCN 只覆盖最后 15 帧，池化仍使用 16 个时间步。visual_time 和 electrical_time 可独立改为 gru、lstm、none。加入 3D-CNN 可在 branches['images'] 替换视觉编码器，保持输入和 128 维输出，同时关闭重复时序模块，确保时间维左填充。

**热历史进入模型的具体路径**。已有 z_0.15、z_0.35、z_0.75、z_1.5 对应 z←d z+(1−d)P/12000，d=exp(−Δt/τ)。V4 模型直接读取这些无量纲电功率历史代理量，没有重新计算功率或热状态，也没有温度标定。默认独立保留四项并经训练折逐列归一化，随后 Linear(4,32)、LayerNorm、GELU、Linear(32,32)，逐帧加入融合向量。功率单独来自已有 power_W。变体包括：

- mix 学习全局 softmax 权重，混合归一化后的尺度，再用 1→32→32 编码，权重可导出。
- tau015、tau035、tau075、tau150 仅保留一个尺度。drop015、drop035、drop075、drop150 各移除一个尺度。
- E7 按 frame_id 在 frame_manifest 查 rect_W_0.15 等四列，按折标准化后以相同维数替换热状态。
- shuffle 使用同折、同角色、同焊缝的真实历史窗口，随机借用结束于当前窗口首帧之前的热序列。最早没有可用前序窗口时保留原值，记录 heat_anchor。严格只向过去取值时无法对所有时刻做非平凡的一一置换，因此采用可重复抽取的过去窗口对照。图像、电波形和当前功率保持不动。

默认 concat，gated 对各模态产生逐时刻 softmax 门，cross 仅在同一时刻各模态间执行多头注意力。关闭分支时不创建该编码器，融合输入宽度随之缩小，输出始终为 256。E2 只在最后一个融合位置放当前图像特征，历史位置留零，禁止把末帧图像广播进历史。时间注意力用 256→128→1 对每步打分，在一个已观测窗口上归一化，只输出末帧预测。无注意力时均匀平均。不能把完整窗口权重当作更早帧在线得到的权重。

## 5. 实验矩阵与实测参数

| 实验 | 输入和对照 | 总参数 | 可训练参数 |
| --- | --- | ---: | ---: |
| B_image | 当前图像 | 11,335,745 | 10,658,945 |
| B_signal | 仅连续电波形和电 TCN | 491,201 | 491,201 |
| E0 | 当前图像与当前波形，无时序 | 11,611,521 | 10,934,721 |
| E1 | 连续视觉与实际时间差 | 11,486,489 | 10,809,689 |
| E2 | 当前图像、连续电波形与时间差 | 11,762,265 | 11,085,465 |
| E3 | 连续视觉与电波形、双 TCN、时间差 | 11,910,873 | 11,234,073 |
| E4 | E3 加显式功率 | 11,915,273 | 11,238,473 |
| E5 | E4 加四尺度指数热状态 | 11,924,745 | 11,247,945 |
| E6 | E5 将均值池化改为时间注意力 | 11,957,770 | 11,280,970 |
| E7 | E5 的四尺度矩形功率对照 | 11,924,745 | 11,247,945 |

E3−E2 检验视觉历史贡献。E3−E1 检验加入整个电信号分支，包含当前和历史波形。要专门检验当前 100 ms 之外的电历史，比较 E3 与 E3 + current_signal。E4−E3、E5−E4、E5−E7、E6−E5 分别检验显式功率、热历史、指数与矩形时间核、注意力。L1/L4/L8/L16 用于时间尺度控制，五折与多种子用于稳定性。E1 保留时间差作为时钟协变量，若只需要像素可指定 no_delta。

## 6. 训练与恢复设计

默认 batch 4，累积 4 组，有效批量上限 16。每次按该组实际样本数或事件权重和归一化，包括最后的不足组。AdamW 视觉主干 3e−5，其余 2e−4，权重衰减 1e−4，Dropout 0.2。3 轮线性预热，余弦调度，最多 50 轮，验证 AP 连续 10 轮未提高停止。CUDA AMP 先解除梯度缩放，再裁剪范数至 1。num_workers 默认 0。未采用 SMOTE。固定 Python、NumPy、Torch、CUDA 和 DataLoader 随机状态，关闭 cuDNN benchmark，环境与算子改变时仍可能有浮点差异。

默认 bce 直接对 logits 使用 BCEWithLogits，pos_weight=1。event 以已有 loss_weight 加权并除以实际权重和。focal 以 (1−p_t)^γ 调制，γ=2。验证和测试分类指标始终按原始样本计数。训练日志包含优化过程的在线指标与自然验证集差值，两者具有不同先验、增强与参数时刻，不能单凭差值判断过拟合。

最佳选择仅用验证 AP，严格提高才保存。早停后加载最佳权重，最大化验证集 Undercut F1 选阈值，并列取较大阈值。Sigmoid 仅在概率输出时使用。calibration 默认为恒等的 logit 温度与截距接口，若后续标定，参数须在独立校准或验证数据上确定并在测试前冻结。未经校准的欠采样模型分数不保证代表工业发生率。

每次运行独立写入 data/thermal_v4/实验/fold_N/seed_N/run_时间戳/。日志包括 config.yaml、experiment_log.yaml、membership.json、model_summary.txt、model_parameters.json、normalization.json、history.csv、status.json、best.pt、last.pt 和 threshold.json。last.pt 保存模型、优化器、调度器、AMP、已完成轮、早停、归一化、历史和随机状态。断点按完整轮恢复，未完成轮从上一轮末状态重做。已冻结运行不允许续训。仅加载本项目可信的本地检查点。

## 7. 评价口径及输出

测试须显式授权，且校验最佳权重、配置、输入成员、归一化、代码与验证预测的冻结版本。默认训练完成仅冻结并保存验证预测。传入 --execute-test 才启动独立评价。已生成 metrics.json 的运行禁止重复测试。

- 帧级同时报告固定 0.5 和验证选定阈值。整体及逐缝含 Accuracy、Precision、Recall、Undercut F1、Macro-F1、Specificity、FPR、AUROC、AP、Brier、混淆矩阵 [[TN,FP],[FN,TP]]。按不同分数分组处理并列，AP 采用阶梯积分。无阳性时 AP、Recall、正类 F1 等未定义值写 null，单一类别时无 AUROC。曲线保存于 curves_val.csv、curves_test.csv。
- 按焊缝、原始相机时间排序，切缝、segment 改变、anchor 不连续、非正间隔或超过上限即重置 EMA 与事件。默认 max_gap_ms=200，min_frames=1，ema_alpha=1，hysteresis=0。高阈值启动，低阈值为高阈值减滞回宽度并截到 0。连续达到最低帧数的时刻为确认时刻。
- 事件以原始 event_id 为身份，评价分母为本次至少有一帧可评的候选事件。全体 15 缝的主实验入组 120 个，覆盖 91 个，其中完整 72、部分 19、未覆盖 29。每折只计算本折焊缝。原始覆盖不能当作检出。完整、部分、无覆盖分别统计，未覆盖的召回为 null。
- 在实际可评末帧上计算加权时间 IoU。每帧两侧各取邻帧间隔的一半，单侧上限 62.5 ms，端点亦以上限计，缺失期间不铺满。沿用 V1 先最大化达标匹配数、再最大化总 IoU 的匈牙利匹配，默认 min_iou=0.1。用原始候选首末相机时间计算有符号定位误差、起终点 MAE 和确认时刻减原始起点的有符号延迟。部分覆盖导致的截断偏差须单列。碎片数为一个候选与多少个预测区间重叠，额外碎片按 max(0,n−1) 累计。候选事件仍需焊后原件确认。不输出未经标定的每米误报。
- 导出 metrics.json、predictions_val.csv、predictions_test.csv、event_predictions.csv、event_matches.csv、attention_weights.csv。门控和混合权重在相应变体下导出。export_features=true 另以带 sample_id 的分批 NPZ 输出各分支、融合、分类前特征和可用权重。注意力权重仅供解释性检查。
- figures 下生成训练与验证损失、AP、Precision、Recall、F1、学习率、混淆矩阵、ROC、PR、标签与概率时间序列、候选及预测区间、时间权重 PNG 和 PDF。比较多个运行时要求相同折次和种子支持，均值为运行级平均。

## 8. 后续明确授权后才运行的命令

以下命令仅作说明，本轮没有执行。先按第 1 节设置 $py、$cpu。

```powershell
# 单项训练，冻结后停止
& $py -s -B -X utf8 -m mbgn_real.thermal_v4_legacy.train --experiment E6 --fold 1 --seed 42 --execute-train

# 五折串行，暂不执行测试
& $py -s -B -X utf8 -m mbgn_real.thermal_v4_legacy.run_experiments --experiments E6 --folds 1 2 3 4 5 --seeds 42 --execute-train

# 预先确定实验矩阵后，串行训练并在每次冻结后独立测试
& $py -s -B -X utf8 -m mbgn_real.thermal_v4_legacy.run_experiments --experiments B_image B_signal E0 E1 E2 E3 E4 E5 E6 E7 --folds 1 2 3 4 5 --seeds 42 43 44 --execute-train --execute-test

# 时间尺度、热尺度和当前电信号对照
& $py -s -B -X utf8 -m mbgn_real.thermal_v4_legacy.run_experiments --experiments E6 --variants L1 L4 L8 L16 --folds 1 2 3 4 5 --execute-train
& $py -s -B -X utf8 -m mbgn_real.thermal_v4_legacy.run_experiments --experiments E5 --variants mix shuffle tau015 tau035 tau075 tau150 drop015 drop035 drop075 drop150 --execute-train
& $py -s -B -X utf8 -m mbgn_real.thermal_v4_legacy.train --experiment E3 --variant current_signal --execute-train

# 把下面的运行目录替换为实际路径。断点恢复和独立测试适用于不同运行状态
$run = 'data/thermal_v4/E6/fold_1/seed_42/run_实际时间戳'
& $py -s -B -X utf8 -m mbgn_real.thermal_v4_legacy.train --resume $run --execute-train
& $py -s -B -X utf8 -m mbgn_real.thermal_v4_legacy.evaluate $run --execute-test

# 已有评价结果时离线重绘或比较
& $cpu -s -B -X utf8 mbgn_real/thermal_v4_legacy/plot_results.py $run
& $cpu -s -B -X utf8 mbgn_real/thermal_v4_legacy/plot_results.py $runA $runB --compare data/thermal_v4/comparison
```

训练、反向、优化器、断点实际恢复、正式验证及独立测试、结果绘图均未在本轮实跑。仅语法、导入、配置、固定成员、无梯度前向与损失和指标单元测试有实测依据。不得从接口检查推断精度、最佳模型或正式训练显存。
