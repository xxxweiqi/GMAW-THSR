"""Generate a real input audit figure, independently of any learned predictions."""
from pathlib import Path
import csv,json,hashlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import lfilter
from itertools import islice
from matplotlib.ticker import MaxNLocator
ROOT=Path(__file__).absolute().parents[2]
BASE=ROOT/"data/thermal_mbgn"
SEAM="LC0190125011"
PAIR=ROOT/"data/mbgn_runs/archived_20261214_160632_585684/matched_images.csv"

def main():
    with PAIR.open(encoding="utf-8-sig") as file:
        rows=[r for r in csv.DictReader(file) if r["sample_id"].startswith(SEAM+"_")]
    r=rows[0]
    a,b=int(r["first_row_1based"])-1,int(r["last_row_1based"])
    f=next(BASE.glob("samples_*/"+SEAM+".npz"))
    with np.load(f,allow_pickle=False) as data:
        assert data["keys"][0]==r["sample_id"]
        signal=data["signal"][0]
        recorded=data["history"][0]
    channels=[]
    for j,ch in enumerate(("current","voltage")):
        with (ROOT/"data"/ch/(SEAM+".txt")).open("rb") as raw:
            y=np.fromiter(islice(raw,b),dtype=float)
        np.testing.assert_allclose(y[a:b]/(400,40)[j],signal[j],rtol=1e-6)
        channels.append(y)
    power=channels[0][:a]*channels[1][:a]/12000.
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"text.color":"#19364c",
                         "xtick.color":"#435e74","ytick.color":"#435e74","axes.labelcolor":"#435e74"})
    fig=plt.figure(figsize=(12,6.35),facecolor="white")
    fig.text(.06,.929,"一张图像对应的短窗波形与更早的热历史",fontsize=18,weight="bold")
    fig.text(.06,.878,f"验证焊缝 {SEAM}     /     图像时刻 11:09:27.263     /     映射至信号起点后 {float(r['estimated_signal_s']):.6f} s",fontsize=11)
    def axis(box):
        ax=fig.add_axes(box)
        for edge in ax.spines.values():edge.set_visible(False)
        ax.grid(axis="y",color="#d7e2e9",lw=.8)
        ax.tick_params(length=0,pad=7,labelsize=9)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        return ax
    ax=axis([.08,.544,.86,.208])
    ax.set_title("短窗开始前的热状态   /   同行瞬时功率经指数滤波，除以 12 kW",loc="left",fontsize=11,pad=16)
    for j,(tau,color) in enumerate(zip((.15,.35,.75,1.50),("#1466b4","#038271","#c37519","#934977"))):
        g=-np.expm1(-1/(100000*tau))
        h,_=lfilter([g],[1,g-1],power,zi=[(1-g)*power[0]])
        np.testing.assert_allclose(h[-1],recorded[j],rtol=1e-6)
        idx=np.arange(a-300001,a,100)
        ax.plot((idx+1-b)/100000,h[idx],lw=1.6,color=color,label=f"{tau:.2f} s")
    ax.set_xlim(-3.1,-.1)
    ax.set_xticks([-3.1,-2.6,-2.1,-1.6,-1.1,-.6,-.1])
    ax.legend(frameon=False,ncol=4,fontsize=9,loc="lower right",bbox_to_anchor=(1,1.04),borderaxespad=0)
    ax.set_xlabel("相对图像时刻（s）",labelpad=4)
    for j,(title,color) in enumerate(zip(("电流（A）","电压（V）"),("#16639d","#007769"))):
        ax=axis([.08+.465*j,.155,.392,.218])
        raw=channels[j][a:b].reshape(-1,20)
        t=(np.arange(len(raw))+.5)*.2-100.
        ax.fill_between(t,raw.min(1),raw.max(1),color=color,alpha=.22,lw=0)
        ax.plot(t,raw.mean(1),color=color,lw=.85)
        ax.set_xlim(-100,0)
        ax.set_title(title+"   /   100 ms 输入窗",fontsize=11,loc="left",pad=10)
        ax.set_xlabel("相对图像时刻（ms）",labelpad=4)
    fig.text(.06,.027,f"两通道各 10,000 点，取第 {a+1:,} 至 {b:,} 行。下图实线与色带分别为每 0.2 ms 的均值和极差。热状态只使用第 {a:,} 行及之前的样本。",fontsize=9,color="#516a80")
    fig.savefig(BASE/"input_check.png",dpi=145)
    print(r["sample_id"],recorded)
if __name__=="__main__":
    main()

