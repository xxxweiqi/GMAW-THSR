# GMAW 连续时序数据集 V4

只构建数据和质检报告。原始数据只读。所有下游结果在仓库根目录的 `data/sequence_dataset_v4/`，不复制图像。不要把本目录与 V2 混合划分的 2,100 条索引拼接。

## 本机复现

在仓库根目录运行 PowerShell。F 盘使用 `F:/Data_GMAW/weld_img/{img,cut_img}`，D 盘原始 TXT 使用 `data/data_original/{current,voltage}`。标签、日志和其他选项见 [config.yaml](config.yaml)。不要同时启动两次构建。

```powershell
$env:PYTHONIOENCODING = "utf-8"
$py = "D:/100_research/110_tools/Anaconda/python.exe"
& $py -B mbgn_real/sequence_dataset_v4/run_pipeline.py
& $py -B mbgn_real/sequence_dataset_v4/verify_hashes.py outputs
```

- 默认复查路径、字节数和修改时间，已有信号二进制缓存还会重算 SHA-256。图像每 500 个提交 SQLite 断点，信号按文件、热状态按缝提交。中断后原命令重跑。最终报告、索引和校验表会重新生成。按最初输入规模，电信号缓存占约 20.5 GB，需额外预留索引和临时空间。
- 需要核对原始内容是否发生变化时，先运行 `verify_hashes.py all` 或 `inputs`。同大小同时间的外部改动不会触发快速模式。加 `--full` 会重新读取、解码并建立当前版本的哈希。切换图像根路径、解码器或有意更新快照后应使用全量模式。同名文件必须来自同一采集版本。
- F 盘离线时给主脚本加 `--candidate`。该模式按本地索引和日志生成独立的 `candidates/`，统一标记为未验证，只供预检查，不运行正式 DataLoader、报告或图像验证。恢复连接后运行默认命令。候选与正式流程共享按输入识别的电信号、热状态缓存。
- 构建使用本机 Python 3.13，NumPy 2.4.1，pandas 3.0.1，SciPy 1.17.0，OpenCV 4.13，Matplotlib 3.10.8，PyYAML、Pillow、openpyxl（工作簿只读回查）。中文图表使用微软雅黑。工作簿由 `tables.py` 调用 `workbook.mjs`，依赖用户目录下 Codex 主运行时的 Node 和 @oai/artifact-tool。训练接口单独使用 config.yaml 中 d2l 环境的 Python 3.9、PyTorch 2.0.0+cpu、NumPy 1.23.5、pandas 2.0.3 和 Pillow 11.3.0。在其他机器需相应调整路径和环境。
- 只读回查可用 `python -B mbgn_real/sequence_dataset_v4/validate_dataset.py`。完整运行以 `reports/validation_results.json` 中 passed 和 `reports/checksums.json` 校验成功为准。不要用 `python -O`，它会禁用检查。

## 口径与可追溯字段

1. `split_dataset.py` 先校验 V2 的焊缝组与五折角色，忽略旧帧计数。按索引、日志、主标签、盘上文件的键并集排序。相机文件名为同一日的毫秒时刻。跨日或与 weld_info 首尾不一致的记录需单独核实。严格 ROI 要求 detected，成功 retry 保留。其他缺陷、混合、标签空缺、重复时刻、损坏缺失、ROI 无效和预热不足均不能跨越。
2. `parse_labels.py` 按纯咬边连续出现分配原始事件。时间间隔不拆事件。事件跨越长空档时不推断空档中的状态。事件跨度为末减首，邻次间隔为本次首减上次末。窗口覆盖是按**末帧**计数。原始正常为弱标签。标记仅说明候选事件，仍需焊后复核。
3. `align_signals.py` 直接复用 `../daq_clock.py` 的 duration_clock。完整相机序列首末时刻与信号 [0,N−1] 线性对应，按整数分子分母计算上取整。frame_manifest 中 k 是连续下标，mapped_s 是估计电时刻，a、b 是零基半开边界，first_row、last_row 是一基闭区间。负 a 仅保留供审计，未配准以 aligned=False 标记。舍入误差和记录跨度修正均不能标定同步误差。未来信号检查仅在这条估计时轴成立。
4. 读取方法沿用 `../native.py` 的分块解析。每通道缓存一次小端 float64，按缝只读内存映射。热状态沿用 `../thermal_mbgn/inputs.py` 的原采样率递推和首功率初始化，矩形功率参考 `../thermal_v3/native_features.py`，物理含义参照 V1 physics.py。z_* 为 [0,a) 的 4 个状态，rect_W_* 与 tau 同宽，power_W 和 quarter_W_0…3 为 [a,b) 整窗和四段功率。只保留 a≥750000 的帧。无已确认停焊标志，默认同缝电记录连续。若有停焊证据须先切分记录并重新配准和预热。
5. `sequences/` 每行由 first 到 anchor（闭区间）引用 frame_id，含历史标签字符串 history_qc，只供质检。CSV 中应按字符串读取以保留前导零。split 目录直接给出主配置 15 个索引。其他长度与共同末帧均按同一份 metadata/folds.csv 选缝。各事件损失为多原因关联计数，筛选表 flow 才是互斥的逐步损失。
6. `validate_dataset.py` 独立复算整数时轴、全量窗口、跨集合哈希和热状态（不同分块的二阶节滤波与直接功率均值）。同一缝内短窗可重叠。禁止同一折跨集合共享源焊缝。哈希检查涵盖完整信号文件、有效帧对应的双通道窗口、原图和裁图的字节与解码像素。数据源不同但画面近似的情况需人工判断。

## PyTorch 加载

在项目根目录用上述 d2l 环境运行。Windows 多进程时将入口放进 main 保护块。

```python
from mbgn_real.sequence_dataset_v4.dataset import make_loader, set_epoch, INPUTS

if __name__ == "__main__":
    loader = make_loader(fold=1, role="train", length=8, batch_size=4,
                         ratio=2, seed=42, workers=0, augment=True)
    set_epoch(loader, 0)
    batch = next(iter(loader))
    model_inputs = {name: batch[name] for name in INPUTS}
    print({name: tuple(t.shape) for name, t in model_inputs.items()})
    print(batch["label"], batch["loss_weight"], batch["meta"][0])
    val = make_loader(fold=1, role="val", common=True, length=16)
```

- 图像只用单通道灰度，单样本 [L,224,224]，批次 [B,L,224,224]。L 是时间维。送入单通道二维卷积前可将 B、L 合并为 [B×L,1,224,224]。等比缩放、居中补黑至 224 方形，除以 255。可选训练增强为同一窗口一致水平翻转，默认关闭。信号依次为电流 A、电压 V。热状态无量纲，power 为 W，delta_t 为秒，首位 0。元数据可通过 metadata=False 关闭。历史标签、事件、质量标记、权重与 ID 不作为模型输入。
- 不拟合全局参数。如后续做 z-score，限定当前折训练数据拟合后固定应用于验证和测试，消融时保持相同口径。
- 每个 epoch 调用 set_epoch(loader, epoch)。默认训练保留全部阳性，按咬边前 1 秒、结束后 1 秒、其余正常三层轮流无放回抽样。前后重叠取较近事件，等距归恢复。边界为首尾阳性与紧邻外侧帧。分层时间和边界为操作性定义，未校准物理不确定度。ratio=None 恢复训练全量。验证测试始终保持自然分布。
- 正样本 loss_weight 为平均事件帧数除以本事件有效阳性数，正常为 1。后续对逐样本损失乘权后除以权重和，才能平衡长事件。此处没有模型和优化器。common=True 将各长度限制为共同末帧，按自然分布比较。
