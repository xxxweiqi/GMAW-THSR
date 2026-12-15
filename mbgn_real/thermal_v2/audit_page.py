"""Build a local QA summary with links to the actual image pairs, never to synthetic data."""
from audit_v2 import DATA,OUT,frames,rows,read,sha,manifest
from urllib.parse import urlencode
from html import escape
from datetime import datetime
import sys

def view(label,split,low=True,seam='',batch=''):
    params=urlencode(dict(split=split,batch=batch,quality='low' if low else '',search=seam))
    return '<a target="_blank" href="../review.html?'+escape(params)+'">'+str(label)+'</a>'

def make():
    audit=read(OUT/'checks.json')
    assert audit['stage']['phase']=='ready' and audit['stage']['manifest']==sha(manifest)
    assert audit['frames']==2100
    welds=rows(OUT/'by_weld.csv')
    pixels={r['sample_id']:r for r in rows(OUT/'pixels.csv')}
    all_rows=[]
    top=''
    highlights=[]
    for split,display in [('train','训练'),('val','验证'),('test','测试')]:
        group=[r for r in frames if r['split']==split]
        n=len(group)
        low=sum(int(r['review']) for r in group)
        top+='<article>'+display+'集　'+str(n)+' 帧<h2>'+view(f'{low} 张低分图',split)+'</h2><div class="bar"><div style="width:'+str(100*low/n)+'%"></div></div><small>占本组 '+f'{100*low/n:.1f}%　·　新增 {sum(int(r["added"]) for r in group)} 帧</small></article>'
        for w in sorted([t for t in welds if t['split']==split],key=lambda x:-int(x['low_score'])):
            sid=w['seam_id']
            cut=sum(1-int(pixels[r['sample_id']]['all_50px']) for r in group if r['seam_id']==sid)
            count=int(w['low_score'])
            if count/int(w['n'])>.5:highlights.append(f"{sid}（{count}/{w['n']}）")
            link=view(count,split,seam=sid) if count else '0'
            all_rows.append('<tr>'+''.join('<td>'+str(x)+'</td>' for x in
                (display,view(sid,split,False,sid),w['n'],w['added'],w['normal'],w['undercut'],link,cut))+'</tr>')
    full=audit['image_audit']['all_50px']
    doc=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V2 真实样本核查</title><style>
body{{font:16px/1.75 "Microsoft YaHei",sans-serif;background:#edf4f7;color:#17384b;margin:0;padding:2% 4%}}
main{{max-width:1060px;background:white;margin:auto;padding:3% 4%;border-top:5px solid #007a70}}
h1,h2,p{{margin:8px 0}}h1{{font-size:26px}}h2{{font-size:20px}}a{{color:#00685e;text-underline-offset:4px}}
small{{color:#486476}}aside{{padding:12px 16px;background:#fff5e7;margin:14px 0}}header{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:22px 0}}
article{{background:#f1f7f8;padding:15px}}.bar{{height:7px;background:#d6e3e8;margin:10px 0}}.bar div{{background:#bb5b20;height:100%}}
.scroll{{overflow:auto}}table{{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}}
th,td{{padding:7px;text-align:right;border-bottom:1px solid #dbe6e9}}th{{background:#16364b;color:white}}td:nth-child(-n+2),th:nth-child(-n+2){{text-align:left}}
tr:nth-child(even){{background:#f4f8fa}}@media(max-width:740px){{header{{display:block}}article{{margin-bottom:8px}}}}
</style><main>
<small>Thermal-MBGN V2　/　数据复核　/　{audit['stage']['updated'][:10]}</small>
<h1>15 条焊缝的 2,100 帧已匹配电流、电压和热历史</h1>
<p>原有 1,515 帧，新增 585 帧。入选名单按焊缝分组。图像与电信号按完整记录时长换算，尚未独立验证硬件同步。</p>
<header>{top}</header>
<aside>低分指熔池区域检测分数小于 0.25。分数低不一定裁错。验证集中有两条焊缝的低分比例超过一半，分别为{'、'.join(highlights)}。建议抽查这些图像的熔池与电弧覆盖范围。</aside>
<p>{view('原 63 张训练低分图','train',batch='0')}　·　{view('新增 29 张训练低分图','train',batch='1')}　·　<a href="paired_inputs.csv">逐帧信号与热历史</a>　·　<a href="pixels.csv">逐帧外扩像素</a></p>
<h2>按焊缝查看图像</h2><p>点击焊缝编号查看该焊缝全部样本，点击低分列的数字只看低分样本。</p>
<div class="scroll"><table><tr><th>分组</th><th>焊缝</th><th>总帧数</th><th>新增</th><th>正常</th><th>咬边</th><th>低分</th><th>外扩不足</th></tr>{''.join(all_rows)}</table></div>
<h2>核对范围</h2>
<p>每张无补边裁剪都与原图对应区域逐像素一致。{full:,} 张四侧各外扩 50 px，{len(frames)-full:,} 张有一侧或多侧受原图边界限制。区域检测分数与实际外扩距离分开统计，一张图可能同时计入两列。</p>
<p>每帧配对两路各 10,000 个采样点，时间窗为图像估计时刻之前 100 ms。检查了帧键、TXT 行号、缓存摘要、四个短窗功率均值和热历史数值。热历史仅使用短窗开始之前的电功率。信号缓存已对照上轮重叠样本。</p>
<p>原连续图像间隔过大的 587 帧中，<a href="../short_history_2.csv">两帧</a>在短窗前可用的电信号不足 7.5 秒，仍然排除。低分帧保留供人工复核。训练与验证样本的标签取自原清单，覆盖情况需人工确认。</p>
</main></html>"""
    (OUT/'report.html').write_text(doc,encoding='utf8')
if __name__=='__main__':make()

