"""Local summary with drill-down into actual frame/crop pairs."""
from mixed_split import OUT,read_csv,validate
import json
from html import escape
from urllib.parse import urlencode

def report():
    rows,meta=validate()
    assert json.loads((OUT/'verified.json').read_text('utf8'))['manifest']==meta['manifest_sha256']
    sets={'train':'训练集','val':'验证集','test':'测试集'}
    def link(value,s,seam='',q=''):
        query=urlencode(dict(split=s,batch='',quality=q,search=seam))
        return '<a href="review.html?'+escape(query)+'">'+str(value)+'</a>'
    intro=''
    for s,title in sets.items():
        v=meta['summary'][s]
        intro+=f"""<section><strong>{title}　{link(v['n'],s)} 帧</strong>
        <p>正常 {v['Normal']}　·　咬边 {v['Undercut']}</p>
        <div class="bar"><i style="width:{v['Normal']*100/v['n']:.4f}%"></i></div>
        <small>咬边占 {100*v['Undercut']/v['n']:.2f}%　·　{link(str(v['low_score'])+' 张低分图',s,q='low')}</small>
        <p><a href="{s}.csv">下载{title}清单</a></p></section>"""
    body=''
    for r in read_csv(OUT/'by_weld.csv'):
        sid=r['seam_id']
        cells=[sid,r['total']]
        for s in sets:
            cells.extend([link(r[s],s,sid),r[s+'_Normal'],r[s+'_Undercut']])
        body+='<tr>'+''.join('<td>'+str(t)+'</td>' for t in cells)+'</tr>'
    html=f"""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V2 · 跨全部焊缝的随机帧划分</title>
<style>
body{{margin:0;background:#edf3f6;color:#183850;font:15px/1.65 'Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}}
main{{max-width:1050px;padding:30px 4%;margin:16px auto;background:white;border-top:5px solid #086f69}}
a{{color:#016b63;text-underline-offset:4px}}h1{{font-size:26px;margin:4px 0}}h2{{font-size:19px}}
small{{color:#52697b;font-size:14px}}p{{margin:6px 0}}header{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:16px 0}}
section{{background:#f2f7f8;padding:16px}}strong{{font-size:18px}}.bar{{background:#c46625;height:7px;margin:12px 0}}i{{display:block;background:#1d659a;height:100%}}
aside{{background:#fff5e7;padding:12px 16px;margin:14px 0}}table{{border-collapse:collapse;width:100%;text-align:right;white-space:nowrap;font-size:14px}}
th,td{{padding:6px 10px;border-bottom:1px solid #dae6e9}}th{{background:#19384f;color:white}}tr:nth-child(even){{background:#f3f7fa}}
th:first-child,td:first-child{{text-align:left}}.scroll{{overflow:auto}}th[colspan]{{text-align:center;border-left:1px solid #aec2cf}}
td:nth-child(3n){{font-weight:bold;border-left:1px solid #c7d8e0}}@media(max-width:800px){{header{{display:block}}section{{margin-bottom:6px}}}}
</style><main><small>Thermal-MBGN V2　/　{meta['split_date']}　/　划分种子 {meta['seed']}</small>
<h1>15 条焊缝的 2,100 帧混合划分</h1>
<p>合并全部焊缝后按类别分层随机抽帧。每组均覆盖全部 15 条焊缝。蓝色表示正常，橙色表示咬边。</p>
<header>{intro}</header>
<p><a href="training_manifest.csv">全量清单</a>　·　<a href="paired_inputs.csv">信号与热历史</a>　·　<a href="by_weld.csv">逐缝统计</a>　·　<a href="nearest_train.csv">最近训练帧与重叠点数</a></p>
<aside>三个集合没有重复图像，但有 {meta['summary']['val']['shared_100ms']} 张验证帧和 {meta['summary']['test']['shared_100ms']} 张测试帧的 100 ms 电信号窗口与训练帧重叠。本划分评价同一批焊缝上留出帧的识别能力，无法据此推断新焊缝上的表现。</aside>
<h2>各条焊缝在三组中的分布</h2><p>点击带下划线的帧数查看对应原图和无补边裁剪图。区域检测分数低于 0.25 的图像保留供复核。</p>
<div class="scroll"><table><thead><tr><th rowspan="2">焊缝</th><th rowspan="2">总计</th><th colspan="3">训练集</th><th colspan="3">验证集</th><th colspan="3">测试集</th></tr>
<tr>{'<th>帧数</th><th>正常</th><th>咬边</th>'*3}</tr></thead><tbody>{body}</tbody></table></div>
<p>波形与裁剪图沿用已核验的 V2 文件。热历史、短窗功率和矩形历史均值依据新训练集计算标准化参数。图像时刻按整段采集时长换算，未经独立硬件同步验证。</p>
</main></html>"""
    (OUT/'report.html').write_text(html,encoding='utf8')
if __name__=='__main__':report()
