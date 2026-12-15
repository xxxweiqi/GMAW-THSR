"""Descriptive checks on the training split only. No change to model inputs."""
import numpy as np, pandas as pd
from review import Path,ROOT,csv,read,output,sha
from figures import plt,setup,save,ink,muted,teal,blue,orange,label
import sys

def main(run):
    out=run/"review"
    out.mkdir(exist_ok=True)
    ck=ROOT/"data/thermal_mbgn"/("samples_"+run.name.split("_")[1])
    names=["0.15 s","0.35 s","0.75 s","1.50 s"]
    split=csv(run/"split.csv")
    raw=[]
    for seam,g in split.groupby("seam_id"):
        path=ck/(seam+".npz")
        assert sha(path)==path.with_suffix(".sha256").read_text().strip()
        with np.load(path,allow_pickle=False) as a:
            assert a["keys"].tolist()==g.sample_id.tolist()
            x=a["signal"].astype(float)
            q=(x[:,0]*400*x[:,1]*40/12000).reshape(-1,4,2500).mean(axis=-1)
            np.testing.assert_allclose(q,a["short_power"],rtol=1e-6)
            assert np.isfinite(a["history"]).all()
            if g.split.iloc[0]=='train':
                h=pd.DataFrame(a['history'].astype(float),columns=names)
                h["seam"]=seam
                raw.append(h)
    df=pd.concat(raw,ignore_index=True)
    assert len(df)==929 and df.seam.nunique()==9
    stats=read(run/"M2_42/config.json")["normalization"]["history"]
    np.testing.assert_allclose(df[names].mean().values,stats["mean"],rtol=1e-5)
    np.testing.assert_allclose(df[names].std(ddof=0).values,stats["std"],rtol=1e-5)
    dev=df[names]-df.groupby("seam")[names].transform("mean")
    overall=df[names]-df[names].mean()
    ratio=1-(dev**2).sum()/(overall**2).sum()
    print("Variance share between seams",ratio)
    print("Correlations after within-weld centering",dev.corr())
    output(ratio.rename("between_seams_share").rename_axis("tau").reset_index(),out/"variance.csv")
    output(df[names].corr().rename_axis("tau").reset_index(),out/"correlation.csv")
    output(dev.corr().rename_axis("tau").reset_index(),out/"within_correlation.csv")
    fig=plt.figure(figsize=(13.4,6.2),facecolor="#f6f9fb")
    label(fig,.047,.952,"四个热时间尺度包含多少相似信息？",20,weight="bold")
    label(fig,.047,.87,"只使用 9 条训练焊缝的 929 帧，按帧数加权。热状态均在当前电信号短窗之前截断。",11,muted)
    for k,(corr,title) in enumerate([(df[names].corr(),"所有训练帧"),(dev.corr(),"减去各自焊缝均值后")]):
        left=.043+.31*k
        label(fig,left,.761,title,13,ink,"bold")
        ax=fig.add_axes([left+.046,.269,.207,.421])
        ax.imshow(corr.to_numpy(),cmap="GnBu",vmin=0,vmax=1,aspect='auto')
        for i in range(4):
            for j in range(4):
                v=corr.iloc[i,j]
                ax.text(j,i,f"{v:.3f}",ha="center",va="center",fontsize=10,color="white" if v>.71 else ink)
        ax.set(xticks=range(4),xticklabels=[w[:-2] for w in names],yticks=range(4),yticklabels=names)
        ax.tick_params(length=0,labelsize=9,colors=muted,pad=6)
        for sp in ax.spines.values():sp.set_visible(False)
    label(fig,.665,.761,"焊缝间差异占总方差的比例",13,ink,"bold")
    ax=fig.add_axes([.718,.269,.227,.421])
    setup(ax,"x")
    ax.barh(range(4),ratio.values,height=.5,color=teal)
    for i,v in enumerate(ratio):ax.text(v+.012,i,f"{100*v:.1f}%",va="center",color=ink,fontsize=10)
    ax.set(yticks=range(4),yticklabels=names,ylim=(3.5,-.5),xticks=[0,.5,1],xticklabels=["0","50%","100%"],xlim=(0,1.07))
    label(fig,.047,.147,"左侧两图为 Pearson 相关系数。焊缝内去均值只用于诊断，训练和测试仍使用由训练集统一估计的标准化参数。",10,muted)
    label(fig,.047,.078,"焊缝间差异占比较高时，需要分别报告跨焊缝和同一焊缝内的区分能力。这项统计无法单独说明模型使用了哪些特征。",10,muted)
    save(fig,out,"heat_correlation")

if __name__=="__main__":
    main(Path(sys.argv[1]).absolute())

