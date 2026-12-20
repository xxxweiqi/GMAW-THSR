import json
import pandas as pd
from common import META, REP, SEQ, CFG, save
from tables import workbook,read,STEPS,SPLIT
from figures import overview,examples


def table(df,names):
    rows=[' | '.join(names.split()),' | '.join(['---']*len(df.columns))]
    for row in df.astype(object).where(df.notna(),'—').values.tolist():
        rows.append(' | '.join(str(x).replace('|','、') for x in row))
    return '\n'.join('| '+r+' |' for r in rows)


def report():
    f=read('frame_manifest')
    w=read('weld_summary')
    e=read('event_manifest')
    s=read('signals')
    x=f[f.group.notna()]
    v=f[f.valid]
    a=w[w.group.notna()]
    m=pd.read_csv(SEQ/'sequence_L08.csv',dtype={'history_qc':str})
    gaps=read('gap_summary')
    gaps.per_valid_frame=gaps.per_valid_frame.map('{:.2%}'.format)
    losses=read('event_losses')
    losses.cause=losses.cause.map(dict(time_gap='间隔超限',roi='ROI 失效',image='图像或索引',
        history='预热不足',record_start='记录起点',excluded_label='非二分类或缺标签'))
    split=read('split_summary')
    split.role=split.role.map(SPLIT)
    flow=read('flow')
    flow.step=STEPS
    q=read('segment_summary')
    spans=q[q.frames>=8]
    checks=json.loads((REP/'validation_results.json').read_text())
    main=read('length_summary').set_index('L').loc[8]
    target=e[e.group.notna()]
    over=f.loc[(f.label>=0)&f.alt_1.notna()&f.label_type.ne(f.alt_1)] if 'alt_1' in f else f.iloc[:0]
    save(over[['name','raw_label','label']+[k for k in f if k.startswith('alt_')]],META/'label_conflicts.csv')
    codecs='，'.join(f'{k[0]} {k[1]} {n:,} 张' for k,n in read('images').groupby(['kind','codec']).size().items())
    for col in ['fps','median_ms','max_ms','span_adjustment_ms']:
        w[col]=w[col].round(3)
    shrink=a[(a.events>0)&(a.covered==0)]
    figs=['原始帧与窗口','间隔与持续时间','时间尺度与连续性','五折自然分布','筛选损失',
          '稳定正常','咬边开始','咬边持续','咬边末帧','恢复正常']
    from check_grayscale import audit_gray
    gray=audit_gray()
    overview(f)
    examples(f)
    charts='\n\n'.join(f'![{caption}](figures/{p.name})\n\n[编辑 {caption} 的 SVG](figures/{p.stem}.svg)'
                          for caption,p in zip(figs,sorted((REP/'figures').glob('[0-9]*.png'))))
    workbook()
    text=f"""# GMAW 连续时序二分类数据集 V4

## 主实验覆盖

按指定的 15 条焊缝分组，{m.seam_id.nunique()} 条实际贡献窗口。相邻间隔上限 {CFG['max_frame_gap_ms']} ms，步长 1。{len(v):,} 帧满足单帧条件，共形成 {len(q):,} 段，其中 {len(spans):,} 段至少 8 帧，含 {spans.frames.sum():,} 张不同图像。可用 8 帧窗口 **{len(m):,}** 个，正常 {main.normal:,}，咬边 {main.undercut:,}，阳性占 {m.label.mean():.2%}。首末帧跨度中位数 {m.span_ms.median():.0f} ms，范围 {m.span_ms.min()}–{m.span_ms.max()} ms。

入组的 {len(target)} 个候选事件有 {main.covered} 个至少保留一个阳性末帧，覆盖率 {main.covered/len(target):.2%}。其中完整 {main.full}、部分 {main.partial}、无覆盖 {main.missed}。这是**可评估性**，没有运行模型，也不能据此推算检出率或每米误报数。

## 原始证据

- 完整图像索引 {f.indexed.sum():,} 条，{len(w)} 条焊缝。原图 {w.raw_files.sum():,} 个，共 {w.raw_bytes.sum():,.0f} 字节。裁剪图 {w.crop_files.sum():,} 个，共 {w.crop_bytes.sum():,.0f} 字节。内容解码统计 {codecs}。两套图像解码错误共 {w.raw_errors.sum()+w.crop_errors.sum()}，重复时刻涉及 {w.duplicates.sum()} 帧。图像、尺寸、ROI 坐标及复核日志按原文件名关联。逐张解码不证明检测框具有正确的物理含义。
- 电流和电压共 {len(s)} 个单列文件，合计 {s.bytes.sum():,} 字节。电流 {s[s.channel=='current'].rows.sum():,} 行，电压 {s[s.channel=='voltage'].rows.sum():,} 行。{int(s.groupby('seam_id').rows.nunique().eq(1).sum())} 对逐缝等长。空行、非数值、NaN、Inf 合计 {int(s[['blank','non_numeric','nan','inf']].sum().sum())}。电流 (0,1000] A 和电压 (0,100] V 是筛查范围，非仪器规格，共 {int(s.flagged.sum())} 个超限点，见 [信号核验](../metadata/signals.csv)，原值保留。存档 SHA-256 一致数为 {s.matches_archive.sum() if 'matches_archive' in s else '未提供存档'}。
- 原始合并标签共 {f.raw_label.count():,} 条，弱正常 {(f.label==0).sum():,}，纯咬边 {(f.label==1).sum():,}，其他与混合 {f.label_type.isin(['mixed','other']).sum():,}，缺标签 {f.raw_label.isna().sum():,}。仅“咬边”和“咬边,咬边”映射为 1，“正常”映射为 0。缺标签不作为正常。Normal 未经全域焊后检测确认。
- [版本核对](../metadata/label_comparison.csv)中 alt_0 将 {int(f.label_type.eq('mixed').sum())} 张混合帧标为咬边；alt_1 与主表二分类冲突 {len(over)} 张，见[清单](../metadata/label_conflicts.csv)。主表优先。旧版 2,100 张只用于标签对照。裁剪共 {w.detected.sum():,} 张 detected，其中重检 {w.retry.sum():,}，fallback 共 {w.fallback.sum():,}。重检成功保留，回退和错误一律断段。

### 焊缝覆盖

表中正常和咬边按原始标签计。L8 为有效窗口。缺组的焊缝仅供审计。完整文件大小、异常间隔、排除原因见[分缝表](../metadata/weld_summary.csv)。

{table(w[['seam_id','group','indexed','raw_files','crop_files','normal','undercut','fallback','valid','L8','L8_positive','events','covered']],'焊缝 组 索引 原图 裁剪 正常 咬边 回退 合格 L8 阳性L8 事件 已覆盖')}

LC0350125012 有电信号与标签，缺两套图像。LC1700225003 有图像，缺成对信号和主标签。均未替换入组焊缝。全体标签形成 {len(e)} 个候选事件，其中 {len(e)-len(target)} 个在组外。

### 相机时间与电记录

{table(w[['seam_id','fps','median_ms','max_ms','gt_200','span_adjustment_ms']],'焊缝 平均FPS 间隔中位ms 最大ms 超200ms次数 电减相机跨度ms')}

平均 FPS 为帧间隔数除以总秒数。入组的相邻间隔中位数 {x.dt_ms.median():.0f} ms，{x.dt_ms.gt(200).sum():,} 个超过 200 ms。长间隔只能提示采集空档，不能确定真实缺帧数。首末标签时间差定义为事件跨度，单帧为零。相邻事件间隔为后一次开始减前一次结束。

每条焊缝用未筛选相机首末时间和共同采样点数 N，按 k=(ti−t0)(N−1)/(t1−t0) 计算。用整数上取整得 b，a=b−10000，零基半开区间 [a,b) 对应原文件一基第 a+1 到 b 行。b−1 严格小于 k。映射秒为 k/100000。rounding_us 是排他端点相对 k 的舍入量，span_adjustment_ms 是线性伸缩量。两者都不代表硬件误差。无独立 DAQ 时间戳，真实偏移、漂移和局部停焊仍待确认。本方法需预知记录终点，仅为离线估计配准。

### 热状态与时序标签

以 I×U 的逐点功率 P 和 12000 W 参考值递推。时间常数为 0.15、0.35、0.75、1.50 s。每缝初态为首点归一化功率，令 d=exp(−1/(100000τ))，每点更新 z←dz+(1−d)P/12000。用 [0,a) 的末状态，要求 a≥750000。每缝独立延续，图像空档不断开电记录，未另行假定停焊。另存 [a−τfs,a) 的矩形平均功率及短窗与四等分功率，功率单位 W。热状态为无量纲电功率代理量，不是实测温度。

候选事件在原始有序帧上按连续纯咬边标签编号。图像坏帧、间隔与窗口筛选不会重编号，未独立复核物理事件。完整覆盖要求该事件每个原始阳性帧均可作末帧。允许窗口跨越正常和咬边，唯一分类目标为末帧。标签历史只供质检。

## 筛选与可比较性

{table(flow,'条件 保留 本步减少 阳性')}

{table(read('length_summary'),'长度 样本 正常 咬边 覆盖 完整 部分 未覆盖')}

四种长度共同末帧 {checks['common']:,} 个，应在同折同末帧上比较时间尺度。下表固定 8 帧。保留率以合格单帧为分母。

{table(gaps,'间隔上限ms 样本 正常 咬边 覆盖 完整 部分 未覆盖 保留率')}

各焊缝每种阈值的保留数见[分缝敏感性表](../metadata/gap_by_weld.csv)。

### 无覆盖与部分覆盖的原因

以下按原始事件统计。任一失去的阳性末帧，其回看区间触及某种障碍，即向该原因计一次事件。同一事件可涉及多种原因，列间不能相加。逐事件见[事件清单](../metadata/event_manifest.csv)。

{table(losses[losses.L==8],'窗口 障碍 无覆盖事件 部分覆盖事件')}

有原始阳性事件但主配置未保留任何阳性末帧的焊缝为 {'、'.join(shrink.seam_id)}。尤其应复查低帧率、回退和重检集中的记录。请保留主阈值和预设分组，并单列不同阈值的事件构成，避免把不同测试难度解释为模型增益。

## 五折自然分布与验证

{table(split,'折 集合 组 计划焊缝 实有焊缝 样本 正常 咬边 覆盖事件 全部事件')}

训练迭代按种子 42 和 epoch 重抽正常末帧，默认正常与咬边为 2∶1。前后 1 秒按最近事件分层，其余为稳定正常。边界标记含首尾阳性及外侧相邻帧，仅供分析。训练正类按各事件保留末帧数的倒数加权并归一至均值 1，需由后续损失函数使用。验证和测试完整、不增强。无全局拟合的标准化。

[自动验证](validation_results.json)核对各窗口全量成员、同缝同段、末帧、10000 点因果边界及共同末帧。五折内焊缝、原图和裁剪图像素、相同信号文件和完整双通道短窗无跨集合重复。信号支持按源记录和行号检查，同缝数据不跨集合。哈希检查不能排除视觉近似或来源不明的重复采集。

独立复算 {checks['checked']:,} 个有效帧，热状态最大绝对差 {checks['max_z_error']:.3g}，功率最大绝对差 {checks['max_power_error_W']:.3g} W。PyTorch {checks['batch']['torch']} 读取第 1 折三集合真实批次通过，灰度图形状为 [4,8,224,224]，不含冗余通道维，8 为时间长度。仅构建数据集，未训练。详见[代码与复现说明](../../../mbgn_real/sequence_dataset_v4/README.md)。

## 图表及随机质检样本

五种阶段分别以固定种子抽取独立样本，并非同一事件的连续五个阶段。图上方数字为相对首帧时间与质检标签。电波形逐帧绘制，不插值填补窗口之间空档。图像显示仅用于检查数据对应，不能验证焊后缺陷。每条入组焊缝再随机选一个真实窗口，逐像素核查 {len(gray)} 对原图与裁图，通道值有差异的原图 {int(gray.raw_non_gray_pixels.gt(0).sum())} 张，裁图 {int(gray.crop_non_gray_pixels.gt(0).sum())} 张。这项[文件通道抽查](grayscale_check.csv)不外推至所有文件。加载器只读取灰度，等比缩放、居中补黑，归一至 [0,1]。原始键见[抽样清单](example_samples.csv)。

{charts}
"""
    (REP/'dataset_report.md').write_text(text.replace('；','。'),encoding='utf8')


if __name__=='__main__':
    report()
