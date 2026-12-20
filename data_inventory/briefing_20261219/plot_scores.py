"""Plot V3 test scores from saved frame-level predictions. No fitting or selection."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from sklearn.metrics import roc_auc_score
out=Path(__file__).resolve().parent
run=out.parents[1]/'data/thermal_v3/V3_2bbc2b3d7d8d/fold2_M2_42'
d=pd.read_csv(run/'predictions_test.csv',float_precision='round_trip')
t=json.loads((run/'threshold.json').read_text(encoding='utf-8-sig'))['threshold']
assert len(d)==419 and (d.predicted==(d.p_undercut>=t)).all()
groups=list(d.groupby('seam_id'))
assert [len(x) for _,x in groups]==[230,95,94]
pairs=[int(x.y.sum()*(len(x)-x.y.sum())) for _,x in groups]
within=np.average([roc_auc_score(x.y,x.p_undercut) for _,x in groups],weights=pairs)
all_auc=roc_auc_score(d.y,d.p_undercut)
rng=np.random.default_rng(19)
plt.rcParams.update({'svg.fonttype':'path','font.family':'Microsoft YaHei','axes.unicode_minus':False})
dark='#132D41'; muted='#486276'; colors=['#16669D','#C75622']
fig=plt.figure(figsize=(13,6.6),facecolor='white')
def note(x,y,s,size=13,c=dark,b=False,ha='left'):
    fig.text(x,y,s,fontsize=size,color=c,weight='bold' if b else 'normal',ha=ha,va='center')
note(.04,.924,f'整体 AUROC 为 {all_auc:.4f}，同一焊缝内仅为 {within:.4f}',24,b=True)
note(.04,.837,'V3 第 2 折   /   M2   /   种子 42   /   3 条留出焊缝，共 419 帧',13,muted)
note(.689,.837,'●  正常（弱标签）',13,colors[0],True)
note(.875,.837,'●  咬边',13,colors[1],True)
ax=fig.add_axes([.195,.197,.568,.52])
ax.set_xlim(.438,.492);ax.set_ylim(0,3)
ax.set_yticks([]);ax.set_xticks(np.arange(.44,.491,.01))
ax.tick_params(axis='x',labelsize=12,colors=muted,length=0,pad=7)
ax.grid(axis='x',color='#E2E9EC',linewidth=.8)
for spine in ax.spines.values():spine.set_visible(False)
for y in [1,2]:
    ax.axhline(y,color='#D7E2E7')
ax.axvline(t,color=dark,ls=(0,(4,3)),lw=1.5,zorder=1)
ax.text(t,3.045,f'验证集阈值 {t:.4f}',ha='center',va='bottom',fontsize=12,color=dark)
note(.794,.751,'检出咬边帧',11,muted,True,'center')
note(.918,.751,'误报正常帧',11,muted,True,'center')
for i,(w,x) in enumerate(groups):
    y=2.5-i
    fy=.197+.52*y/3
    note(.04,fy+.022,'焊缝 '+'ABC'[i]+'   ·   '+str(len(x))+' 帧',14,b=True)
    note(.04,fy-.03,w,10,muted)
    for cls in [0,1]:
        z=x[x.y==cls]
        yy=y+(.17 if cls==0 else -.17)
        ax.scatter(z.p_undercut,yy+rng.uniform(-.108,.108,len(z)),s=28,color=colors[cls],alpha=.71,edgecolors='white',linewidths=.35,zorder=3)
        note(.794 if cls else .918,fy,f'{z.predicted.sum()} / {len(z)}',15,colors[cls],True,'center')
note(.478,.098,'模型给出的咬边分数',12,muted,ha='center')
note(.04,.037,'每个点代表一帧，纵向错开便于观察。虚线右侧判为咬边。焊缝 A 的 230 帧全部超过阈值。',11,muted)
for ext in ['png','svg']:
    fig.savefig(out/('V3_fold2_scores.'+ext),dpi=150)

