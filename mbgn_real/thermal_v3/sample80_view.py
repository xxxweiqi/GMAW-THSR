"""Render the finished, independently re-scored validation runs as one offline page."""
from sample80_report import ROOT, read, table, audit
import math
NAMES={'M0':'基础模型','M1':'短窗功率','M2':'指数衰减热历史','M3':'历史平均功率'}
COLORS=['#526483','#b36623','#077565','#6762a6']
def pct(v):
    return f'{100*float(v):.2f}%'

def curve(data,g,seed,best,maximum):
    h=data[g,seed]
    x=lambda i:30+300*i/(len(h)-1)
    y=lambda v:134-113*float(v)/maximum
    parts=[f'<section><b>{g}　{NAMES[g]}</b>　种子 {seed}<svg viewBox="0 0 355 162" role="img" aria-label="各轮损失">']
    for number in (0,maximum/2,maximum):
        parts.append(f'<path d="M30 {y(number)} h300" stroke="#dfe7ea"/><text x="0" y="{y(number)+4}">{number:g}</text>')
    for key,color in [('train_loss',COLORS[0]),('val_loss',COLORS[2])]:
        pts=' '.join(f'{x(i)},{y(row[key])}' for i,row in enumerate(h))
        parts.append(f'<polyline points="{pts}" stroke="{color}" stroke-width="2.3" fill="none"/>')
    for i in range(len(h)):
        if len(h)<=16 or i%3==0:
            parts.append(f'<text x="{x(i)}" y="153" text-anchor="middle">{i+1}</text>')
    idx=int(best)-1
    parts.append(f'<circle cx="{x(idx)}" cy="{y(h[idx]["val_loss"])}" r="4.5" fill="#b36623"/>')
    return ''.join(parts)+f'</svg>最低验证损失 {float(h[idx]["val_loss"]):.4f}，出现在第 {best} 轮。</section>'

def render(run):
    items=audit(run)
    allruns=[r for r in items if r['subset']=='all']
    data={(r['group'],r['seed']):table(run/(r['group']+'_'+r['seed'])/'history.csv') for r in allruns}
    ceiling=math.ceil(2*max(float(t[k]) for h in data.values() for t in h for k in ('val_loss','train_loss')))/2
    page=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V3 热历史对照实验 · 样本级验证</title><style>
body{margin:3% auto;max-width:1050px;background:#f4f7f8;font:15px/1.75 system-ui;color:#193047;padding:0 3%}
h1{font-size:29px}h2{font-size:20px}h1,h2{margin:22px 0 8px}p{margin:6px 0}b{color:#077565}
table{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:9px 10px;border-bottom:1px solid #e2e9ed;white-space:nowrap}td:first-child,th:first-child{text-align:left}
th{background:#163449;color:white;font-weight:500}section{background:white;padding:15px 20px;border-radius:10px}svg{display:block;width:100%}text{fill:#40566e;font-size:10px}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin-top:15px}
.wrap{overflow:auto}small{color:#526483}tr.heat{background:#e1f4ef}
@media(max-width:700px){.grid{grid-template-columns:1fr}}@media print{body{font-size:11px}section,table{break-inside:avoid}}
</style><small>GMAW　/　THERMAL-MBGN V3　/　正常与咬边二分类</small><h1>热历史能否改善咬边识别？</h1>
<p>15 条焊缝均参与训练与验证。按焊缝和类别分层随机抽帧，划分种子 42。训练集 1,680 帧，其中咬边 742 帧。验证集 420 帧，其中咬边 186 帧。</p>
<p>四组共享当前熔池图像和过去 100 ms 电流、电压。M1 另用短窗内四段平均功率。M2 和 M3 使用短窗开始前的历史功率，时间尺度为 0.15、0.35、0.75、1.50 秒。</p>''']
    for key,title in [('all','完整验证集 · 420 帧'),('no_short_overlap','排除短窗重叠后的复核 · 392 帧')]:
        page.append('<h2>'+title+'</h2>')
        if key!='all':
            page.append('<p>去掉与训练帧共享短窗采样点的 28 个咬边帧，保留原权重与原阈值。更长的历史仍可能重叠，阳性比例也随之改变。</p>')
        page.append('<div class="wrap"><table><tr><th>模型</th><th>种子</th><th>AP</th><th>Macro-F1</th><th>AUROC</th><th>召回率</th><th>误报率</th><th>漏报帧</th><th>误报帧</th></tr>')
        for r in items:
            if r['subset']!=key:
                continue
            g=r['group']
            css='heat' if g=='M2' else ''
            page.append(f'<tr class="{css}"><td>{g} {NAMES[g]}</td><td>{r["seed"]}</td>'+''.join('<td>'+pct(r[m])+'</td>' for m in ('ap','macro_f1','auc','recall','fpr'))+f'<td>{r["fn"]}</td><td>{r["fp"]}</td></tr>')
        page.append('</table></div>')
        paired=[d for d in table(run/'paired_deltas.csv') if d['subset']==key] if (run/'paired_deltas.csv').exists() else []
        if paired:
            page.append('<p>AP 差值（百分点）　'+'　'.join(f'{d["contrast"]}　{100*float(d["ap"]):+.2f}' for d in paired)+'</p>')
    if (run/'validation_intervals.csv').exists():
        page.append('<h2>差值在不同焊缝组合下的变化</h2><div class="wrap"><table><tr><th>对照</th><th>指标</th><th>差值（百分点）</th><th>95% 重抽样区间（百分点）</th></tr>')
        for row in table(run/'validation_intervals.csv'):
            page.append('<tr><td>{}</td><td>{}</td><td>{:+.2f}</td><td>[{:+.2f}, {:+.2f}]</td></tr>'.format(
                row['contrast'],row['metric'],float(row['delta_pp']),float(row['lower_pp']),float(row['upper_pp'])))
        page.append('</table></div><p>对完整验证集按 15 条焊缝成组有放回抽样 5,000 次，各模型每次使用相同样本。固定权重与阈值，取差值的第 2.5 和 97.5 百分位。区间仅描述当前验证集内的波动，不包含换种子或重新训练带来的变化。</p>')
    page.append('<h2>各轮训练与验证损失</h2><span style="color:#526483">● 训练损失</span>　<b>● 验证损失</b>　<span style="color:#b36623">● 选用的权重</span>　横轴为轮次，纵轴为加权二元交叉熵。<div class="grid">')
    for r in allruns:
        page.append(curve(data,r['group'],r['seed'],r['best_epoch'],ceiling))
    page.append('</div><h2>如何解读</h2><p>主要比较 M2 与 M1 的咬边 AP，其次比较 M2 与 M3。AP 不依赖分类阈值。其余分类指标使用各自验证集 Macro-F1 最大时的阈值。验证集同时用于选权重和阈值，结果只适用于已见焊缝的帧级验证。正常为弱标签，误报率按正常帧计。</p></html>')
    (run/'validation_report.html').write_text(''.join(page),encoding='utf8')

if __name__=='__main__':
    render(ROOT/read(ROOT/'status.json')['directory'])
