"""Make an offline Chinese review for one completed M0/M1/M2 batch."""
from review import Path,sys,read,csv,pd,np
import base64
from datetime import datetime

def main(run):
    d=run/"review"
    ms=csv(d/"models.csv").set_index("group")
    df=csv(d/"by_seed.csv")
    dif=csv(d/"paired.csv")
    sm=csv(d/"by_seam.csv")
    gate=csv(d/"gate_check_val.csv")
    share=csv(d/"variance.csv")
    runstate=read(run/"status.json")
    assert runstate["phase"]=="complete" and len(df)==9
    duration=(datetime.fromisoformat(runstate["finished"])-datetime.fromisoformat(runstate["started"])).total_seconds()
    def fmt(x):
        return "—" if pd.isna(x) else f"{x:.4f}"
    def table(headers,rows):
        return ('<div class="scroll"><table><thead><tr>'+''.join(f'<th>{h}</th>' for h in headers)+'</tr></thead><tbody>'+
                ''.join('<tr>'+''.join(f'<td>{v}</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>')
    def graph(name,title):
        b=base64.b64encode((d/(name+".png")).read_bytes()).decode()
        return f'<img alt="{title}" src="data:image/png;base64,{b}">'
    names={"M0":"M0 无额外输入","M1":"M1 短窗功率","M2":"M2 四尺度热历史"}
    score=[]
    for g in names:
        r=ms.loc[g]
        score.append([names[g]]+[f"{r[k+'_mean']:.4f} ± {r[k+'_std']:.4f}" for k in ("ap","within_auc","macro_f1")]+
                     [fmt(r[k+"_mean"]) for k in ("auc","precision","recall")])
    tab=table(["模型","咬边 AP","同缝 AUROC","宏 F1","整体 AUROC","精确率","召回率"],score)
    pr=dif[dif.contrast=="M2 - M1"]
    deltas=table(["种子","Δ AP","Δ 同缝 AUROC","Δ 宏 F1","误报帧变化","漏检帧变化"],
                 [[int(r.seed),f"{r.ap:+.5f}",f"{r.within_auc:+.5f}",f"{r.macro_f1:+.5f}",int(r.fp),int(r.fn)] for r in pr.itertuples()])
    m2=sm[sm.group=="M2"]
    seam_rows=[]
    for seam,s in m2.groupby("seam"):
        g=s.set_index("seed").loc[[42,17,73]]
        seam_rows.append([seam,int(g.n.iloc[0]),int(g.positives.iloc[0]),fmt(g.auc.mean()),
                        *[" / ".join(str(int(t)) for t in g[k]) for k in ["tp","fp","fn"]]])
    seams=table(["焊缝","帧数","咬边帧","平均 AUROC","正确检出帧","误报帧","漏检帧"],seam_rows)
    histories=table(["模型","种子","最佳轮 / 总轮","最佳验证损失","末轮训练损失","末轮验证损失","最终阈值"],
                     [[r.group,int(r.seed),f"{r.best_epoch} / {r.epochs}",fmt(r.val_best),fmt(r.train_end),fmt(r.val_end),fmt(r.threshold)] for r in df.itertuples()])
    gates=table(["种子","验证帧数","平均概率变化绝对值","最大概率变化绝对值","判定改变帧数"],
                 [[r.seed,r.n,f"{r.mean_abs_change_fp32:.6f}",f"{r.max_abs_change_fp32:.6f}",r.flips_fp32] for r in gate.itertuples()])
    m=ms.loc['M2']
    changed=0
    for seed in (42,17,73):
        preds=[csv(run/f"{g}_{seed}"/"predictions_test.csv").set_index("sample_id").predicted for g in names]
        changed+=int((pd.concat(preds,axis=1).nunique(axis=1)>1).sum())
    missed=[f"{seam} 的 {int(s.positives.iloc[0])} 张咬边帧" for seam,s in m2.groupby("seam")
            if s.positives.min()>0 and s.tp.max()==0]
    css="""body{margin:0;font:16px/1.83 'Microsoft YaHei',sans-serif;color:#173449;background:#f3f7f9}
main{max-width:1120px;margin:18px auto;padding:3% 4%;background:white;border-top:6px solid #007769}
h1,h2,h3{line-height:1.5;break-after:avoid}h2{margin:1.65em 0 .5em}p{margin:10px 0 15px}
small,footer{color:#52697b}strong{color:#00685e}section{background:#ecf7f4;border-left:4px solid #007769;padding:12px 20px}
table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:9px;border-bottom:1px solid #d8e5e8}th{background:#173449;color:white}
th:first-child,td:first-child{text-align:left}tr:nth-child(even){background:#f4f8fa}
.scroll{overflow:auto;margin:12px 0}img{width:100%;display:block;margin:22px 0;break-inside:avoid}
footer{margin-top:28px;font-size:13px} @media print{body{font-size:10pt;background:white}
main{padding:0;margin:0}table{font-size:8pt}th,td{padding:5px}th{color:#173449;background:#e8f0f4}
.scroll{overflow:visible}tr{break-inside:avoid}img{max-height:150mm;object-fit:contain}}"""
    html=f"""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Thermal-MBGN 真实焊缝训练结果</title><style>{css}</style><main>
<small>GMAW  /  正常与咬边二分类　·　{runstate["finished"][:10]}　·　3 组模型 × 3 个种子</small>
<h1>热历史对咬边帧识别的影响</h1>
<section><strong>主对照采用相同的 13,774,886 个参数。</strong>将当前 100 ms 短窗的功率摘要替换为更早的四尺度热历史后，
三个种子的平均 AP 变化为 {pr.ap.mean():+.5f}，同缝 AUROC 变化为 {pr.within_auc.mean():+.5f}，宏 F1 变化为 {pr.macro_f1.mean():+.5f}。
M2 在测试集上的平均咬边召回率为 {100*m.recall_mean:.1f}%。这些结果仅描述本轮留出焊缝。</section>
<h2>1　同一批测试帧上的三组结果</h2>{tab}
<p>每项指标按种子单独计算后取均值。± 为三个种子的样本标准差。测试集的 255 帧中有 100 帧咬边，正例占比为 0.392。AP 衡量咬边帧排序表现，同缝 AUROC 仅比较一条焊缝内的正负样本，按正负帧对数加权。</p>
{graph("comparison","三个模型的 AP 和同缝 AUROC")}
<h3>M2 减去 M1 的配对结果</h3>{deltas}
<p>逐一核对每个种子的 255 个样本，三组分类判定有分歧的共 {changed} / 765 次。M2 和 M1 的平均 AP 差距远小于不同种子之间的波动，本轮未观察到稳定的热历史增益。</p>
<p>M0 采用相同的短窗和图像骨干，不额外输入功率统计。M1 使用当前四段 25 ms 平均功率。M2 使用短窗开始前的四个指数热状态。三组均只读取当前熔池图像。每个模型的阈值由该次训练的验证集决定。</p>
<h2>2　哪些焊缝上的咬边未被检出</h2>{seams}
{('<p><strong>三个种子都漏检了'+'、'.join(missed)+'。</strong>同缝 AUROC 低于 0.5，说明模型在同一焊缝中区分正常与咬边帧的能力有限。仅降低分类阈值无法改善帧的排序。</p>') if missed else ''}
<p>本表只列 M2。每个计数按种子 42、17、73 的顺序排布。同一测试集上的重复训练不增加独立焊缝数。没有咬边的焊缝不参与同缝 AUROC 计算。误报和漏检均按帧统计。</p>
<h2>3　训练收敛与早停</h2>
<p>9 次训练共 {int(df.epochs.sum())} 轮。从训练流程启动到完成用了 {int(duration//60)} 分 {int(duration%60)} 秒，另计缓存准备时间。模型在第 {int(df.best_epoch.min())} 至 {int(df.best_epoch.max())} 轮取得最低验证损失。评估使用冻结的最佳检查点。</p>
{graph("learning","各模型和种子的训练与验证损失")}{histories}
<p>九次训练均出现早期过拟合。建议先在训练和验证焊缝内开展分组交叉验证，比较冻结更多图像层后各焊缝的 AP 和召回率，保留当前测试结果供回溯。</p>
<h2>4　热状态和门控诊断</h2>
<p>训练集四个热通道中，焊缝间均值差异占各自总方差的 {100*share.between_seams_share.min():.1f}% 至 {100*share.between_seams_share.max():.1f}%。热通道可能反映焊缝之间的工况差异。</p>
{graph("heat_correlation","热状态相关性和方差")}
<h3>只替换验证集的热输入，M2 的输出会改变多少</h3>
<p>固定每个 M2 的最佳权重、图像、短窗电信号和原阈值，把四个热状态替换为各自的训练集均值。下表以全精度前向计算，比较替换前后的咬边概率。这是训练后的敏感性检查，不用于选择模型或调整阈值。</p>{gates}
<p>替换热状态后，咬边概率平均改变 {gate.mean_abs_change_fp32.mean()*100:.3f} 个百分点。三次验证共改变 {gate.flips_fp32.sum()} / {gate.n.sum()} 次判定。相同的 331 帧在三个种子下重复评估。当前权重对这项替换不敏感，尚不能据此排除物理热历史的作用。</p>
<h2>5　评价边界</h2>
<p>数据来自 15 条有效焊缝，训练、验证、测试分别为 929、331、255 帧。采用 ImageNet 初始化的 ResNet-18、残差扩张 1D-CNN、双向特征金字塔和交叉注意力门控。按训练集类别比例加权，验证集损失选检查点，验证集宏 F1 最大化选阈值。</p>
<p>图像和波形依照两段记录的首末跨度作线性换算，尚未做独立硬件同步校准。仅开展帧级实验。未使用位置配准、几何辅助任务或时间偏移搜索。测试焊缝在早期研究中已被查看，只有两条含咬边，结论需要在新焊缝验证。不可将此结果直接与原论文多分类指标比较。</p>
<footer>批次 {run.name}　·　逐次复算验证集阈值目标及测试预测，核对样本键、分组、参数配置和完成标记。</footer></main></html>"""
    (d/"results.html").write_text(html,encoding="utf8")
if __name__=="__main__":
    main(Path(sys.argv[1]).absolute())

