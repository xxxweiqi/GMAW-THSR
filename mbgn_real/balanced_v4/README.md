# V4 灰度 8 帧固定划分

2026-12-18。新协议名为 `balanced_411_L8`。在仓库根目录下运行，输出在 `data/sequence_dataset_v4/balanced_411/`。只保存索引，图像、波形和热历史仍引用原始 V4。既有五折与断点保持原样。

| 用途 | 焊缝 | 正常 | 咬边 | 合计 | 正常 / 咬边 | 覆盖的咬边事件 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 训练 | 9 | 934 | 470 | 1,404 | 1.9872 | 65 |
| 验证 | 3 | 235 | 116 | 351 | 2.0259 | 5 |
| 测试 | 3 | 234 | 117 | 351 | 2.0000 | 21 |
| 合计 | 15 | 1,403 | 703 | 2,106 | 1.9957 | 91 |

## 划分依据

1. 从已校验的 `sequences/sequence_L08.csv` 出发。保留全部 703 个咬边窗口。精确 2∶1 需 2,109 个窗口，无法按 4∶1∶1 分成整数。最接近的 6 的倍数有 2,106 和 2,112，等距时选择较小值。
2. 将每条焊缝完整分到唯一集合。枚举各 3 条焊缝的两个互斥留出集，剩余 9 条训练。先最小化三集正常与咬边数量比对 2 的最大绝对偏差，再比较偏差总和、两个留出集较小的事件数、原始窗口规模差和焊缝标识。将覆盖事件较多的一组留作测试。全程未使用模型预测。
3. 正常样本按焊缝和阶段（pre、recovery、stable）分层，每个非空层至少一个，剩余名额按余量比例用最大余数法分配。按 SHA-256(seed|sample_id) 排序无放回选取，seed 为 42。各清单按 anchor 排序。原 group 列保留历史来源，新角色以清单和 by_weld.csv 为准。
4. 三集均有真实的完整 8 帧窗口。跨集检查覆盖全部输入帧、焊缝、事件和样本 ID，同一集合内允许滑窗重叠。筛选后相邻清单行可能在时间上不连续。

## 生成及复核

```powershell
$py = 'D:/100_research/110_tools/Anaconda/envs/pytorch/python.exe'
& $py -s -B -X utf8 -m mbgn_real.balanced_v4.build
& $py -s -B -X utf8 -m mbgn_real.balanced_v4.build --verify
& $py -s -B -X utf8 -m mbgn_real.balanced_v4.check
```

已有输出时，构建器只在临时目录重建并核对 SHA-256，发现差异即报错。check 仅检查加载器并写 batch_check.json，读取真实图像需 F 盘在线。train.csv、val.csv、test.csv 为固定样本，summary.csv 和 by_weld.csv 可用于汇总，validation.json 保存输入与输出摘要。common_summary.csv 仅报告与 L1/4/8/16 共有末帧相交后的计数，交集不补样，比例仅对主 L8 清单成立。

## 使用 PyTorch 数据接口

```python
from mbgn_real.balanced_v4.adapter import loader
from mbgn_real.thermal_v4.utils import config

c = config('E6', seed=42)
train, val, test = [loader(c, role) for role in ('train', 'val', 'test')]
print([len(d.dataset) for d in (train, val, test)])  # [1404, 351, 351]
```

只打乱训练顺序。数据接口直接读取新清单，不使用配置里的旧 fold 编号。仅用新训练集拟合归一化。现有 mbgn_real.thermal_v4.train、run_experiments、evaluate 已切换至新协议，运行目录为 data/thermal_v4/balanced_411_L8/。原五折入口归档于 mbgn_real/thermal_v4_legacy/。详见 ../thermal_v4/README.md。

**独立性限制**　旧 E6 Fold 1 训练集包含新验证集的全部 3 条焊缝和新测试集中的 LC0250125018，分别有 124 和 104 个相同窗口。新协议须从初始模型独立训练，禁止将旧断点用于新协议的独立评价。

**评价范围**　验证集中 116 个咬边窗口来自 5 个事件，99 个窗口集中在 LC0190125011。应同时报告分焊缝结果。验证和测试均已欠采样，适合比较固定样本上的分类表现。自然流行率下的精确率、AP、事件连续性和单位焊长误报应另用新角色对应的完整焊缝序列评价，不能直接套用原五折的角色或拼接抽样后的相邻行。
