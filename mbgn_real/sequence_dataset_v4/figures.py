"""Plots use original timestamp spacing. Short signal windows are shown separately."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from common import META, REP, SEQ, CFG, save
from compute_thermal import channels, Z

INK,BLUE,RUST,TEAL,LILAC='#183448','#3B719A','#B4512C','#14857E','#8565A5'
mpl.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'axes.labelcolor':INK,'text.color':INK,'axes.titlecolor':INK,
    'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlepad':12,'axes.unicode_minus':False,
    'axes.edgecolor':'#91A6B4','xtick.color':INK,'ytick.color':INK,'svg.fonttype':'none'})
DIR=REP/'figures'


def export(fig,name):
    for ext in ['png','svg']:
        fig.savefig(DIR/f'{name}.{ext}',dpi=320,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def bars(ax,labels,vals,title,color=BLUE):
    row=ax.bar([str(v) for v in labels],vals,color=color,width=.64)
    ax.bar_label(row,fmt='{:,.0f}',padding=3,fontsize=9)
    ax.set_ylim(0,max(vals)*1.24)
    ax.set_title(title)
    ax.spines['left'].set_visible(False)
    ax.set_yticks([])


def overview(f):
    def read(n):
        return pd.read_csv(META/(n+'.csv'))
    w=read('weld_summary')
    e=read('event_manifest').dropna(subset=['group'])
    fig,axes=plt.subplots(1,3,figsize=(12,6),sharey=True,layout='constrained')
    for ax,key,title,color in zip(axes,['normal','undercut','L8'],
            ['原始弱正常标签 / 帧','原始纯咬边标签 / 帧','连续 8 帧窗口 / 个'],[BLUE,RUST,TEAL]):
        vals=w[key]
        ax.bar_label(ax.barh(w.seam_id,vals,color=color,height=.62),padding=4,fontsize=9)
        ax.set_title(title)
        ax.set_xlim(0,vals.max()*1.24)
        ax.set_xticks([])
        ax.spines['bottom'].set_visible(False)
    axes[0].invert_yaxis()
    fig.suptitle('原始索引与主实验覆盖   ·   未入组焊缝保留原始统计',fontsize=14)
    export(fig,'01_welds')
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    x=f.loc[f.group.notna(),'dt_ms'].dropna()
    for ax,data,bins,title,color in [
        (axes[0,0],x[x<=200],np.arange(0,203,3),'相邻帧间隔 ≤ 200 ms  /  ms',BLUE),
        (axes[0,1],x[x>200]/1000,np.geomspace(.2,x.max()/1000+.001,26),'超过 200 ms 的间隔  /  s',RUST),
        (axes[1,0],e.frames,[.5,1.5,2.5,3.5,4.5,5.5,10.5,15.5,20.5,30.5,100.5],'候选咬边事件长度  /  帧',TEAL),
        (axes[1,1],e.interval_ms.dropna()/1000,np.geomspace(.05,1000,25),'同缝相邻候选事件的首尾间隔  /  s',LILAC)]:
        if ax==axes[1,0]:
            bars(ax,['1','2','3','4','5','6–10','11–15','16–20','21–30','>30'],
                 np.histogram(data,bins)[0],title,color)
            ax.tick_params(axis='x',labelsize=8)
        else:
            ax.hist(data,bins=bins,color=color,edgecolor='white',linewidth=.5)
            ax.set_title(title)
            if ax in axes[:,1]:
                ax.set_xscale('log')
            ax.set_ylabel('频数')
    fig.suptitle('15 条入组焊缝   ·   图像间隔与候选事件分布',fontsize=14)
    export(fig,'02_timing')
    l,g=read('length_summary'),read('gap_summary')
    fig,axes=plt.subplots(2,2,figsize=(10,6),layout='constrained')
    bars(axes[0,0],l.L,l.samples,'不同窗口长度的样本总数  /  个')
    bars(axes[0,1],l.L,l.undercut,'末帧为咬边的窗口数  /  个',RUST)
    for ax in axes[0]:
        ax.set_xlabel('窗口长度  /  帧')
    bars(axes[1,0],g.gap_ms,g.per_valid_frame*100,'8 帧窗口数占合格单帧的比例  /  %',TEAL)
    for t,v in zip(axes[1,0].texts,g.per_valid_frame):
        t.set_text(f'{v:.2%}')
    bars(axes[1,1],g.gap_ms,g.covered,f'至少覆盖一次的事件数  /  共 {len(e)} 个',LILAC)
    for ax in axes[1]:
        ax.set_xlabel('相邻帧间隔上限  /  ms')
    export(fig,'03_sensitivity')
    splits=read('split_summary')
    fig,axes=plt.subplots(1,3,figsize=(12,4.2),layout='constrained')
    for ax,key,title in zip(axes,['normal','undercut','covered'],['正常窗口数','咬边窗口数','覆盖的候选事件数']):
        for j,(role,label,c) in enumerate(zip(['train','val','test'],['训练','验证','测试'],[BLUE,TEAL,RUST])):
            a=splits[splits.role==role]
            ax.bar(a.fold+(j-1)*.25,a[key],.23,label=label,color=c)
        ax.set(title=title,xticks=range(1,6),xlabel='折次')
    axes[0].legend(frameon=False,ncols=3,fontsize=9,loc='upper center',bbox_to_anchor=(.5,1.24))
    export(fig,'04_folds')
    flow=read('flow')
    fig,ax=plt.subplots(figsize=(9,5.2),layout='constrained')
    labels=['完整索引','限定分组','时钟及信号有效','有原始索引','有主标签','二分类标签',
            '时间戳唯一','图像与日志匹配','有效 ROI','热历史充分','连续 8 帧']
    rect=ax.barh(labels,flow.kept,color=[BLUE]*8+[TEAL]*3,height=.65)
    ax.bar_label(rect,labels=[f'{k:,}    (−{l:,})' for k,l in zip(flow.kept,flow.removed)],padding=5)
    ax.invert_yaxis()
    ax.set_xlim(0,len(f)*1.34)
    ax.set_title('逐步筛选后可用的末帧数   ·   括号为本步减少量')
    ax.set_xticks([])
    ax.spines['bottom'].set_visible(False)
    export(fig,'05_flow')


def examples(f):
    samples=pd.read_csv(SEQ/'sequence_L08.csv',dtype={'history_qc':str})
    selected=[]
    for j,(phase,title,pattern) in enumerate([('stable','稳定正常','00000000'),('onset','咬边开始','00000001'),
            ('ongoing','咬边持续','11111111'),('end','咬边末帧','11111111'),('recovery','恢复正常','11111110')]):
        options=samples[samples.phase.eq(phase)]
        exact=options[options.history_qc.eq(pattern)]
        if options.empty:
            continue
        r=(exact if len(exact) else options).sample(1,random_state=CFG['seed']+j).iloc[0]
        selected.append(r)
        x=f.iloc[r['first']:r.anchor+1]
        fig=plt.figure(figsize=(13,7.6),layout='constrained')
        grid=fig.add_gridspec(4,8,height_ratios=[1.5,1,1,1.65],hspace=.08,wspace=.02)
        fig.suptitle(f'{title}    {r.seam_id}    {r.timestamp}    窗口跨度 {r.span_ms} ms    末帧标签 {r.label}',
                     fontsize=15)
        raw=channels(r.seam_id)
        for k,row in enumerate(x.itertuples()):
            ax=fig.add_subplot(grid[0,k])
            with Image.open(row.frame_path) as im:
                ax.imshow(im.convert('L'),cmap='gray',vmin=0,vmax=255)
            ax.axis('off')
            ax.set_title(f'{row.ms-x.ms.iloc[0]} ms   /   {row.label}',fontsize=9,loc='center',pad=4,
                         color=RUST if row.label else BLUE)
            for m,(signal,color,ylabel,ylim) in enumerate(zip(raw,[BLUE,TEAL],['电流 / A','电压 / V'],[(0,700),(0,105)])):
                ax=fig.add_subplot(grid[m+1,k])
                # Min/max envelope over 0.25 ms bins keeps switching peaks visible.
                bins=signal[row.a:row.b].reshape(400,25)
                t=np.arange(400)*.25-100
                ax.fill_between(t,bins.min(1),bins.max(1),color=color,alpha=.65,linewidth=0)
                ax.plot(t,bins.mean(1),lw=.45,color=color)
                ax.set(xlim=(-100,0),ylim=ylim,xticks=[-100,-50,0])
                ax.tick_params(labelsize=8)
                if k==0:
                    ax.set_ylabel(ylabel)
                else:
                    ax.tick_params(labelleft=False)
                if m==0:
                    ax.tick_params(labelbottom=False)
                elif k==3:
                    ax.set_xlabel('各帧短窗的相对时间 / ms    ·    阴影为 0.25 ms 内的最小至最大值')
        ax=fig.add_subplot(grid[3,:])
        for z,tau,c in zip(Z,CFG['taus'],[BLUE,RUST,TEAL,LILAC]):
            ax.plot(x.ms-x.ms.iloc[0],x[z],marker='o',ms=4,lw=1.5,color=c,label=f'τ = {tau:.2f} s')
        ax.set(xlabel='相对首帧的图像时间 / ms',ylabel='热状态代理量')
        ax.legend(loc='center left',bbox_to_anchor=(1,0.5),frameon=False)
        export(fig,f'{6+j:02}_{phase}')
    save(pd.DataFrame(selected),REP/'example_samples.csv')


if __name__=='__main__':
    f=pd.read_csv(META/'frame_manifest.csv',low_memory=False)
    overview(f)
    examples(f)
