"""Standalone browser for the real ROI manifest. All paths stay local."""
from plan_v2 import DATA,ROOT,read_csv,atomic
import json
def create(mixed=False):
    dest=DATA/'mixed_42' if mixed else DATA
    rows=list(read_csv(dest/'training_manifest.csv'))
    assert len(rows)==2100
    low=sorted((r for r in rows if r['split']=='train' and float(r['confidence'])<.25),key=lambda r:float(r['confidence']))
    if not mixed:assert sum(r['added']=='0' for r in low)==63
    atomic(dest/'low_train.csv',low)
    new=[r for r in low if r['added']=='1']
    if new: atomic(dest/'low_train_added.csv',new)
    for r in rows:
        assert (ROOT/r['source_path']).is_file() and (ROOT/r['image_path']).is_file()
    data=sorted([[r[k] for k in ('sample_id','split','label','added','source_path','image_path')]+
                 [float(r['confidence'])]+[int(r[k]) for k in ('box_x1','box_y1','box_x2','box_y2','crop_x1','crop_y1','crop_x2','crop_y2','first_row_1based','last_row_1based')] for r in rows],key=lambda a:a[6])
    html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V2 · 逐帧检查熔池范围</title>
<style>body{max-width:1170px;margin:20px auto;padding:0 20px;color:#17384f;background:#f4f8fa;font:16px/1.65 'Microsoft YaHei',sans-serif}
h1{font-size:24px;margin:0}p{margin:6px 0}nav,section{background:white;border:1px solid #dae4ea;padding:14px;margin:14px 0;border-radius:10px}
nav,header{display:flex;flex-wrap:wrap;gap:9px;align-items:center}header{justify-content:space-between}select,button,input{font:inherit;font-size:14px;background:white;color:#193a50;border:1px solid #c7d7df;padding:8px;border-radius:5px;max-width:100%}
button{cursor:pointer}button:disabled{opacity:.38}button:hover{background:#e5f1ee}a{color:#00786c;text-decoration:none}
main{display:grid;grid-template-columns:1.25fr 1fr;gap:14px}figure{margin:0;position:relative}svg{position:absolute;inset:0;width:100%;height:100%}img{width:100%;display:block}
b{color:#a04b15}small{color:#4b667a;font-size:14px}#pick{flex:1}#name{font-weight:bold}
@media(max-width:800px){main{grid-template-columns:1fr}#pick{flex-basis:100%}}</style>
<header><h1>V2　原图与无补边裁剪</h1><a href="low_train.csv">下载全部训练集低分清单</a></header>
<p>默认显示上次训练的 63 张低分图。按区域检测分数升序排列，左右键翻页。单击图像可查看原尺寸文件。</p>
<nav><select id="split"><option value="train">训练集</option><option value="val">验证集</option><option value="test">测试集</option><option value="">全部分组</option></select>
<select id="batch"><option value="0">原有样本</option><option value="1">本次新增</option><option value="">原有及新增</option></select>
<select id="quality"><option value="low">分数低于 0.25</option><option value="">全部分数</option></select>
<select id="labels"><option value="">全部标签</option><option value="Normal">正常</option><option value="Undercut">咬边</option></select>
<input id="search" placeholder="焊缝或帧编号"><button id="added">新增训练低分图</button><button id="reset">原 63 张</button></nav>
<nav><button id="prev">上一张</button><strong id="total"></strong><button id="next">下一张</button><select id="pick"></select></nav>
<section id="card"><header><span id="name"></span><b id="score"></b></header>
<main><div><small>绿框为检测框，橙框为外扩后原图范围</small>
<a id="src" target="_blank"><figure><img id="orig" alt="原始照片"><svg viewBox="0 0 1280 1024">
<rect id="box" stroke="#12f793" fill="none" stroke-width="6"/><rect id="crop" stroke="#ff9721" fill="none" stroke-width="6"/></svg></figure></a></div>
<div><small id="dims"></small><a id="dst" target="_blank"><img id="roi" alt="实际裁剪图"></a></div></main>
<p id="detail"></p><small>电信号行号从 1 开始，含首尾两行。外扩遇到原图边界即截断。区域检测分数不代表缺陷概率。</small></section>
<script>const rows=DATAHERE,$=x=>document.getElementById(x);let subset=[],pos=0;
function show(i){
 pos=i;let r=subset[i];$('card').hidden=!r;
 $('prev').disabled=i===0;$('next').disabled=i>=subset.length-1;
 $('total').textContent=(r?i+1:0)+' / '+subset.length;
 if(!r)return;
 $('pick').selectedIndex=i;$('name').textContent=r[0]+'　·　'+(r[2]==='Normal'?'正常':'咬边');
 $('score').textContent='区域检测分数 '+r[6].toFixed(5);
 $('orig').src=$('src').href='../../'+r[4];$('roi').src=$('dst').href='../../'+r[5];
 for(let [id,n] of [['box',7],['crop',11]]){
 let q=$(id);q.setAttribute('x',r[n]);q.setAttribute('y',r[n+1]);q.setAttribute('width',r[n+2]-r[n]);q.setAttribute('height',r[n+3]-r[n+1]);}
 let w=r[13]-r[11],h=r[14]-r[12],a=224/Math.max(w,h);
 $('dims').textContent='裁剪 '+w+' × '+h+'　→　模型输入 '+Math.round(w*a)+' × '+Math.round(h*a);
 $('detail').textContent='实际外扩（左、上、右、下） '+[r[7]-r[11],r[8]-r[12],r[13]-r[9],r[14]-r[10]].join(' / ')+' px　·　两路 TXT 第 '+r[15]+' 至 '+r[16]+' 行';
}
function filter(){
 let [s,b,q,l,t]=['split','batch','quality','labels','search'].map(k=>$(k).value);
 subset=rows.filter(r=>(!s||s===r[1])&&(!b||b===r[3])&&(!q||r[6]<.25)&&(!l||r[2]===l)&&r[0].includes(t.trim().toUpperCase()));
 $('pick').replaceChildren(...subset.map((r,i)=>new Option(r[0]+' · '+r[6].toFixed(4),i)));show(0)}
for(let k of ['split','batch','quality','labels','search'])$(k).oninput=filter;
function preset(b){$('split').value='train';$('quality').value='low';$('batch').value=b;$('labels').value=$('search').value='';filter()}
$('reset').onclick=()=>preset('0');$('added').onclick=()=>preset('1');
$('pick').onchange=e=>show(+e.target.value);
$('next').onclick=()=>show(pos+1);$('prev').onclick=()=>show(pos-1);
document.onkeydown=e=>{if(['SELECT','INPUT'].includes(e.target.tagName))return;if(e.key==='ArrowRight')$('next').click();if(e.key==='ArrowLeft')$('prev').click()};
const params=new URLSearchParams(location.search);
for(let k of ['split','batch','quality','labels','search'])if(params.has(k))$(k).value=params.get(k);
filter()
</script></html>"""
    if mixed:
        html=html.replace('V2　原图与无补边裁剪','V2　混合划分 · 逐帧复核').replace("'../../'+r","'../../../'+r")
        html=html.replace('默认显示上次训练的 63 张低分图。','15 条焊缝按帧混合划分，默认显示全部训练帧。')
        html=html.replace('原 63 张','原有训练低分图').replace('const params=new URLSearchParams(location.search);',
            "$('batch').value='';$('quality').value='';const params=new URLSearchParams(location.search);")
    (dest/'review.html').write_text(html.replace('DATAHERE',json.dumps(data,separators=(',',':'))),encoding='utf8')
    print('Training low confidence:',len(low),'new',len(new))
if __name__=='__main__':
    import sys
    create('--mixed' in sys.argv)
