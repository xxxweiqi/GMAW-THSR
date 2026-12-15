"""Create the report figure using only the audited CSV tables."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib import font_manager
p=Path(__file__).absolute().parents[1]/"data/mbgn_analysis/suite_20261214_135206_496844"
read=lambda name:pd.read_csv(p/(name+".csv"))
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"font.size":11})
ink="#132D40"; muted="#476174"; blue="#256597";teal="#00796A";red="#BA4A28"
fig=plt.figure(figsize=(13.3,7.4),dpi=140,facecolor="#F6F8FA")
def label(x,y,s,sz=11,c=ink,weight="normal"):
    fig.text(x,y,s,fontsize=sz,color=c,weight=weight,va="top")
label(.045,.957,"咬边识别  /  三条留出焊缝的结果",21,weight="bold")
label(.046,.886,"共 255 帧，其中 100 帧标为咬边。事件由帧标签归组，独立 RT 事件尚未核定。",12,muted)
label(.046,.794,"01   功率特征组的平均事件 F1 最高",14,weight="bold")
label(.560,.794,"02   同一焊缝内的帧区分能力接近随机",14,weight="bold")
def axis(rect):
    ax=fig.add_axes(rect,facecolor="white")
    ax.tick_params(axis="both",length=0,pad=7,labelsize=10,colors=muted)
    ax.grid(axis="x",color="#DFE7EC",lw=.9,zorder=0)
    for side in ("top","left","right","bottom"):ax.spines[side].set_visible(False)
    return ax
ax=axis([.166,.271,.34,.420])
m=read("metrics_by_seed")
seeds=[17,42,73]; colors=[blue,red,teal]
names=["B0  短窗融合","B1  历史 GRU","B2  功率特征","B3  热滤波","A1  去热历史","A2  去对齐","A3  去辅助项","P   完整配置"]
for i,(name,g) in enumerate(list(m.groupby("model",sort=False))[:8]):
    vals=g.set_index("seed").loc[seeds].event_f1
    ax.plot([vals.min(),vals.max()],[i,i],lw=2,color="#A8C1CE")
    ax.scatter(vals,[i-.09,i,i+.09],s=35,c=colors,zorder=4,edgecolor="white",lw=.65)
    ax.plot(vals.mean(),i,marker="|",ms=13,color=ink,markeredgewidth=1.7,zorder=5)
    ax.text(.351,i,f"{vals.mean():.3f}",va="center",color=ink,fontsize=10,weight="bold" if i in [2,7] else "normal")
ax.set(xlim=(.125,.398),ylim=(7.55,-.55),xticks=[.15,.20,.25,.30,.35],yticks=range(8),yticklabels=names)
ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
label(.050,.733,"随机种子",10,muted)
for i,seed in enumerate(seeds):label(.155+.069*i,.733,"● "+str(seed),10,colors[i])
label(.367,.733,"竖线及数字为均值",10,muted)
ax=axis([.68,.271,.267,.42])
a=read("auc_pairs").query("model=='P_full'")
ax.axvline(.5,color=muted,ls="--",lw=1.2)
for i,col in enumerate(["pooled_auc","same_seam_auc","cross_seam_auc"]):
    values=a.set_index("seed").loc[seeds,col]
    ax.plot([values.min(),values.max()],[i,i],lw=2,color="#A8C1CE")
    ax.scatter(values,[i-.07,i,i+.07],c=colors,s=44,zorder=3,edgecolor="white",lw=.65)
    ax.text(values.mean(),i-.25,f"{values.mean():.3f}",ha="center",va="center",fontsize=12,weight="bold",color=ink,
            bbox=dict(facecolor="white",edgecolor="none",pad=1))
ax.set(yticks=[0,1,2],yticklabels=["全部正负帧对","仅同缝帧对","仅跨缝帧对"],ylim=(2.43,-.57),xticks=[.45,.50,.55,.60,.65],xlim=(.445,.676))
ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
label(.561,.733,"完整配置的 AUROC，虚线为随机水平 0.50",10,muted)
fig.add_artist(Line2D([.045,.947],[.192,.192],transform=fig.transFigure,color="#CCD8E0"))
label(.046,.157,"评价自检",12,teal,"bold")
q=read("coverage").query("split=='test'").iloc[0]
label(.146,.157,f"逐帧预测全部正确时，{q.identity_tp:.0f} 个可见事件仍生成 {q.identity_alarms:.0f} 段报警。仅按原有规则一对一匹配，会多出 {q.identity_fp:.0f} 段未匹配报警。",11,ink)
label(.046,.085,"图中采用原始阈值和原始事件评分。三个点来自同一测试集的三次训练，不能视作三次独立焊接试验。",10,muted)
fig.savefig(p/"diagnostics.png",dpi=140)

