"""Collect the exact old training subset with detector score below 0.25."""
from pathlib import Path
import csv, shutil, hashlib, json
from collections import Counter
root=Path(__file__).resolve().parents[2]
roi=root/'data/roi_v1'
old=roi/'run_20261214_pool'
out=root/'data/roi_review_63'
def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return {x['sample_id']:x for x in csv.DictReader(f)}
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
m=read(old/'training_manifest.csv')
box=read(old/'boxes.csv')
split=read(root/'data/thermal_mbgn/run_8d299083da1eecdf_a65f2ac9_imagenet/split.csv')
keys=sorted([k for k,r in m.items() if split[k]['split']=='train' and float(r['confidence'])<.25],key=lambda k:float(m[k]['confidence']))
assert len(keys)==63
rows=[]
for key in keys:
    r=m[key]; b=box[key]
    assert r['label']==split[key]['label'] and r['split']=='train' and r['confidence']==b['confidence']
    paths={'original':roi/'targets'/(key+'.jpg'),'native_50px':old/'native_crops'/(key+'.png'),'previous_input':old/r['image_path']}
    assert sha(paths['original'])==r['source_sha256'] and sha(paths['previous_input'])==r['sha256']
    for folder,src in paths.items():
        dst=out/folder/src.name
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists(): shutil.copyfile(src,dst)
        assert sha(dst)==sha(src)
    rows.append(dict(sample_id=key,seam_id=r['seam_id'],label=r['label'],confidence=r['confidence'],
                     **{a:str(p) for a,p in paths.items()},**{a:b[a] for a in b if a.startswith(('box_','crop_'))}))
with (out/'paths.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>训练集低分框复核 · 63 帧</title>
<style>body{font:16px/1.65 'Microsoft YaHei',sans-serif;color:#17394c;background:#f2f6f7;margin:0 auto;padding:16px;max-width:1280px}
header{position:sticky;top:0;background:#f2f6f7;padding:8px 0;z-index:1}h1{margin:0;font-size:23px}section{margin:12px 0 24px;background:white;padding:16px;border-radius:10px}article{display:grid;grid-template-columns:1.3fr 1fr 1fr;gap:14px}a{color:#006b65;text-decoration:none}
figure{position:relative;margin:0}img{width:100%;display:block}svg{width:100%;height:100%;position:absolute;inset:0}select{font:inherit;padding:4px}b{color:#ad4f12}strong{color:#00866d}small{font-size:14px}p{margin:3px 0}
@media(max-width:740px){article{display:block}header{position:static}}</style>
<h1>训练集 · 63 张熔池区域低置信度图像</h1>
<p>按检测分数从低到高排列。分数只对应区域检测，与缺陷分类概率无关。点击任一图查看原尺寸文件。</p>
<header><select id="seam"><option value="">全部焊缝</option>"""+''.join(f'<option>{s}</option>' for s in sorted({r['seam_id'] for r in rows}))+"""</select>
<select id="lab"><option value="">全部标签</option><option value="Normal">正常</option><option value="Undercut">咬边</option></select>
<span id="count">63 帧</span>　<strong>绿框为检测框</strong>　<b>橙框为外扩 50 px 后的范围</b>　<a href="paths.csv">文件路径</a></header>"""
for j,r in enumerate(rows,1):
    k=r['sample_id']
    label='正常' if r['label']=='Normal' else '咬边'
    html+=f'<section data-w="{r["seam_id"]}" data-y="{r["label"]}">#{j:02d}　{k}　·　{label}　·　<b>{float(r["confidence"]):.6f}</b><article>'
    for folder,title,ext in [('original','原图与范围','jpg'),('native_50px','原图外扩裁剪，无补边','png'),('previous_input','旧版 640 × 480，含补边','png')]:
        path=f'{folder}/{k}.{ext}'
        html+=f'<a href="{path}" target="_blank"><small>{title}</small><figure><img loading="lazy" src="{path}" alt="{title}">'
        if folder=='original':
            html+='<svg viewBox="0 0 1280 1024">'
            for prefix,c in [('box','#13f489'),('crop','#ff9c1a')]:
                x,y,u,v=[int(r[prefix+'_'+s]) for s in ('x1','y1','x2','y2')]
                html+=f'<rect x="{x}" y="{y}" width="{u-x}" height="{v-y}" stroke="{c}" stroke-width="6" fill="none"/>'
            html+='</svg>'
        html+='</figure></a>'
    html+='</article></section>'
html+="""<script>const s=document.querySelector('#seam'),l=document.querySelector('#lab');s.onchange=l.onchange=()=>{let n=0;for(let e of document.querySelectorAll('section')){e.hidden=!!((s.value&&s.value!==e.dataset.w)||(l.value&&l.value!==e.dataset.y));if(!e.hidden)n++}document.querySelector('#count').textContent=n+' 帧'}</script></html>"""
(out/'review.html').write_text(html,encoding='utf8')
print(out,Counter(x['seam_id'] for x in rows),Counter(x['label'] for x in rows))
