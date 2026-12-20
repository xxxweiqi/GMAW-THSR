"""Atomic, local-only training monitor."""
import time,html,datetime,os,json
from pathlib import Path
from statistics import median

def stamp():
    return datetime.datetime.now().isoformat(timespec='seconds')

def publish(root,run,state):
    state.update(updated=stamp(),pid=os.getpid(),directory=run.name)
    done,total=state['done'],state['total']
    hist=state.get('history',[])
    last=hist[-1] if hist else {}
    def f(x):
        return '—' if x is None else '%.4f'%x
    tr=''.join('<tr>'+''.join('<td>'+str(n)+'</td>' for n in
        (e['epoch'],f(e['train_loss']),f(e['val_loss']),f(e['ap']),f(e['auc']),round(e['seconds'],1)))+'</tr>' for e in hist[::-1])
    runs=state.get('runs',[])
    results=''.join('<tr>'+''.join('<td>'+str(n)+'</td>' for n in
        (e['best_epoch'],e['group'],e['seed'],f(e['ap']),f(e['macro_f1']),f(e['within_auc'])))+'</tr>' for e in runs[-12:][::-1])
    phase={'loading':'正在校验输入','training':'训练中','evaluated':'已评价','complete':'已完成','error':'运行异常','paused':'已暂停'}[state['phase']]
    title='Thermal-MBGN V3 · 80/20'
    page=f"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta http-equiv="refresh" content="20">
<title>{title} · {done}/{total}</title><style>
body{{max-width:920px;margin:4% auto;background:#f5f8fc;color:#163049;font:16px/1.7 system-ui;padding:0 4%}}
section{{background:white;padding:20px 28px;margin:18px 0;border-radius:16px}}
b,h2{{color:#007569}}h1,h2{{margin:0 0 8px}}h2{{font-size:20px}}small{{color:#486382}}progress,table{{width:100%}}
progress{{accent-color:#008778}}td,th{{text-align:right;padding:6px;border-bottom:1px solid #e9eff4}}
</style><small>GMAW / 正常与咬边 · 样本级划分 · 训练 1680 帧 / 验证 420 帧</small><h1>{title}</h1>
<section><h2>{phase}　{done} / {total} 组完成</h2><progress max="{total}" value="{done}"></progress>
<p>模型 <b>{state.get('group','—')}</b>　种子 {state.get('seed','—')}　当前已完成 {len(hist)} 轮　最佳验证轮次 {state.get('best_epoch','—')}</p>
验证 AP <b>{f(last.get('ap'))}</b>　验证损失 <b>{f(last.get('val_loss'))}</b>　峰值显存分配 {state.get('peak_mib',0)} MiB<br>
<small>{state['device']}　PID {state['pid']}　更新时间 {state['updated']}<br>每 20 秒刷新。若更新时间长时间不变，请检查进程与日志。{html.escape(state.get('error',''))}</small></section>
<section><h2>本次训练 · 验证集</h2><table><tr><th>轮次</th><th>训练损失</th><th>验证损失</th><th>AP</th><th>AUROC</th><th>耗时 / 秒</th></tr>{tr}</table></section>
<section><h2>已完成的验证结果（同一验证集选权重和阈值）</h2><table><tr><th>最佳轮次</th><th>模型</th><th>种子</th><th>AP</th><th>Macro-F1</th><th>同缝 AUROC</th></tr>{results}</table></section>
<small>{run.name} · 各轮指标仅供训练监控。组间比较请查看完整配对结果。</small></html>"""
    for folder in (run,root):
        for name,content in [('status.json',json.dumps(state,ensure_ascii=False,allow_nan=False)),('dashboard.html',page)]:
            path=folder/name
            tmp=path.with_suffix('.new')
            tmp.write_text(content,encoding='utf8')
            try:
                tmp.replace(path)
            except PermissionError:
                print('Monitor file busy:',path)
