"""Rebuild all manuscript figures from the archived source CSVs."""
from pathlib import Path
import os, runpy
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from nature_style import new_figure, clean_axes, save_all
import fitz
O=Path(__file__).resolve().parent
os.chdir(O)
runpy.run_path('analyse.py')
def read(k,folder='source'):
    return pd.read_csv(f'{folder}/{k}.csv',float_precision='round_trip')
def tab(k): return read(k,'tables')
blue,red,teal,grey,ink='#0072B2','#D55E00','#00866B','#A9B6BF','#333E48'
def panels(widths,h=78):
    global fig,spec
    fig,spec=new_figure('double',height_mm=h,constrained=False)
    gs=fig.add_gridspec(1,len(widths),width_ratios=widths,left=.088,right=.975,top=.832,bottom=.185,wspace=.56 if len(widths)==3 else .36)
    aa=[fig.add_subplot(s) for s in gs]
    for l,a in zip('abc',aa):
        clean_axes(a)
        fig.text(a.get_position().x0-.076,.907,l,fontsize=8.5,weight='bold')
    return aa
def legend(*axes):
    handles={}
    for a in axes:
        h,l=a.get_legend_handles_labels()
        handles.update(zip(l,h))
    fig.legend(handles.values(),handles.keys(),loc='upper center',bbox_to_anchor=(.515,.993),ncol=len(handles),frameon=False)
def finish(i):
    name='Fig'+str([6,7,8,1,9,10,2,3,4,5,11,12].index(i)+1)
    save_all(name,fig,spec=spec)
    plt.close(fig)
    doc=fitz.open(f'pdf/{name}.pdf')
    page=doc[0]
    fonts=page.get_fonts()
    assert all(f[2]!='Type3' and doc.extract_font(f[0])[3] for f in fonts)
    assert abs(page.rect.width*25.4/72-180)<.05
    assert '<text' in Path(f'svg/{name}.svg').read_text(encoding='utf8')
    print(name,page.rect.width*25.4/72,page.rect.height*25.4/72,Path(f'pdf/{name}.pdf').stat().st_size,fonts)
def ref(a,y=0):
    a.axhline(y,color=ink,lw=.65,ls='--',zorder=0)
def dots(a,x,y,c,m,label=None):
    a.scatter(x,y,s=18,marker=m,c=c,edgecolors='white',linewidths=.35,zorder=4,label=label)
r=tab('by_run')
d=tab('deltas')
x=np.array([0,1,2,4,5,6,7,8])
a,b=panels([1.12,1],80)
for ax in (a,b):
    ax.set_xticks(x,['17','42','73','1','2','3','4','5'])
    ax.set_xlim(-.6,8.6)
    for centre,title in [(1,'V2 随机种子'),(6,'V3 折次')]:
        ax.text(centre,-.155,title,ha='center',va='top',fontsize=6.5,transform=ax.get_xaxis_transform())
    ax.axvspan(3,8.6,color='#EFF3F6',zorder=-5)
for j,(model,c,m,label) in enumerate([('M1',blue,'o','M1  短窗功率'),('M2',red,'D','M2  历史功率')]):
    dots(a,x+(j-.5)*.34,r[r.model==model].ap,c,m,label)
for i,u,v in zip(x,r[r.model=='M1'].ap,r[r.model=='M2'].ap):
    a.plot([i-.17,i+.17],[u,v],color=grey)
a.set(ylabel='平均精确率',ylim=(0,1))
ref(b)
b.vlines(x,0,d.ap,color=grey)
dots(b,x,d.ap,ink,'o','配对差值')
for k,t in enumerate([d.ap[:3],d.ap[3:]]):
    l,u=[(-.5,2.5),(3.5,8.5)][k]
    b.hlines(t.mean(),l,u,color=teal,linewidth=1.2,label='组内均值')
    b.text((u+l)/2,[.055,-.027][k],f'{t.mean():+.4f}',ha='center',color=teal,fontsize=6.8)
b.set(ylim=(-.055,.06),ylabel='平均精确率变化量（M2 − M1）')
legend(a,b)
finish(1)
p=read('pairs')
w=tab('weld_key')
a,b=panels([1.35,1],78)
q=p.query("gap==0 and fraction==10").pivot(index='weld',columns='history',values='rate').loc[w.weld]
x=np.arange(15)
a.vlines(x,q.near*100,q.far*100,color=grey)
for key,c,m,name,j in [('near',blue,'o','历史较近组',-.10),('far',red,'D','历史较远组',.10)]:
    dots(a,x+j,q[key]*100,c,m,name)
a.set_xticks(x,w.code)
a.set(xlabel='测试折内焊缝编号',ylabel='标签不一致的帧对占比 (%)',ylim=(-3,75))
for gap,c,m,name in [(0,ink,'s','不限时间间隔'),(1.5,teal,'^','时间间隔至少 1.5 s')]:
    t=p[p.gap==gap].groupby(['fraction','history']).rate.mean().unstack()
    y=(t.far-t.near)*100
    dots(b,np.arange(4)+(.07 if gap else -.07),y,c,m,name)
b.set_xticks(range(4),[5,10,20,100])
b.set(xlabel='保留的最相似帧对比例 (%)',ylabel='不一致率之差（百分点）',ylim=(-.5,7))
ref(b)
legend(a,b)
finish(2)
a,b=panels([1,1.25],80)
t=r.query("protocol=='V3' and model=='M2'")
for ax in [a,b]:
    ref(ax,.5)
    ax.set(ylim=(0,1))
for key,c,m,j in [('within',blue,'o',-.16),('overall',ink,'s',0),('across',red,'D',.16)]:
    dots(a,t.run+j,t[key],c,m,dict(within='同缝',overall='总体',across='跨缝')[key])
a.vlines(t.run,t.within,t.across,color=grey)
a.set(xlabel='测试折次',ylabel='M2 的 AUROC',xticks=range(1,6))
u=tab('per_weld')
assert list(u.weld_pos)==list(w.weld)
for model,c,m,j in [('M1',blue,'o',-.14),('M2',red,'D',.14)]:
    dots(b,x+j,u[model],c,m,model+'  逐缝结果')
for i in x[u.M1.isna()]: b.text(i+(.2 if i==0 else 0),.1,'无阳性',ha='center',fontsize=6.5)
b.set_xticks(x,w.code)
b.set(xlim=(-.7,14.7),xlabel='测试折内焊缝编号',ylabel='同缝 AUROC')
legend(a,b)
finish(3)
a,b=panels([1.35,1],74)
t=read('offset_profiles').query("feature=='mean_100ms'")
for key,c,ls,name in [('rho',ink,'-','全部帧'),('first_half_rho',blue,'--','前半段'),('second_half_rho',red,':','后半段')]:
    a.plot(t.offset_ms/1000,t[key],color=c,ls=ls,label=name)
ref(a)
a.axvline(0,color=grey,lw=.5)
a.set(xlabel='相对于相机记录的时间偏移 (s)',ylabel='斯皮尔曼相关系数',ylim=(-1,1),xlim=(-2,2))
t=tab('perturbations')
for action,c,m,j,name in [('H2',ink,'s',-.08,'同缝随机置换'),('H3',teal,'^',.08,'循环移位半个序列')]:
    g=t[t.action==action]
    dots(b,g.fold+j,g.delta_ap*100,c,m,name)
ref(b)
b.set(xlabel='测试折次',ylabel='AP 变化量（百分点）',xticks=range(1,6),ylim=(-.65,.35))
legend(a,b)
finish(4)
a,b,c=panels([1,1,1.05],75)
for ax,k,col,xlab in [(a,'length_summary','L','每个窗口的帧数'),(b,'gap_summary','gap_ms','最大帧间隔 (ms)')]:
    t=read(k)
    y=np.zeros(4)
    for key,color,hatch in [('full',blue,''),('partial','#E69F00','///'),('missed','#CED6DB','..')]:
        ax.bar(range(4),t[key],bottom=y,color=color,edgecolor='white',lw=.35,hatch=hatch,label=dict(full='完整覆盖',partial='部分覆盖',missed='未覆盖')[key])
        y+=t[key].values
    assert (y==120).all()
    for j,n in enumerate(t.covered): ax.text(j,124,str(n),ha='center',fontsize=6.8)
    ax.set_xticks(range(4),t[col])
    ax.set(ylim=(0,135),yticks=[0,30,60,90,120],xlabel=xlab,ylabel='候选事件数')
t=read('comparison').query("rule=='fixed'")
for j,v in enumerate(t.itertuples()):
    c.hlines(j,0,v.alarms,color=grey)
    dots(c,v.alarms,j,ink,'s','未匹配报警数')
    c.text(v.alarms+5,j,str(v.alarms),va='center',fontsize=6.5)
c.set(xlim=(0,150),ylim=(-.5,2.5),xlabel='未匹配报警数',ylabel='模型（检出事件数）',yticks=[0,1,2],yticklabels=[f'{v.model} ({v.matched}/21)' for v in t.itertuples()])
c.invert_yaxis()
legend(a)
finish(5)
# 中文 LaTeX 表格单独维护，绘图时不写入。
exec(compile(Path('extra.py').read_text(encoding='utf-8-sig'),'extra.py','exec'))

exec(compile(Path('event_case.py').read_text(encoding='utf-8-sig'),'event_case.py','exec'))

