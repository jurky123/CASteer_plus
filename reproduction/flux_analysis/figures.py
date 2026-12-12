"""Final report plots and unmodified full-frame comparisons. Run as a module."""
import json
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.font_manager import FontProperties
from PIL import Image
import pandas as pd
import numpy as np
from reproduction.flux_analysis.summarize import AUD, DATA, RAW, SRC, FINAL, METHODS, PUB

FIG=DATA.parent/"figures"
INK="#162F46"
TEAL="#006E69"
ORANGE="#B54412"
SLATE="#506780"
BLUE="#285CA2"
GREY="#DFE6EA"
COLORS=[SLATE,ORANGE,BLUE,TEAL]
NAMES=["uniform.off","map.old","map.hybrid","map.hybrid.Q"]
FONT=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc").get_name()
mpl.rcParams.update({"font.family":FONT, "font.size":10.2, "text.color":INK,"axes.labelcolor":INK,
                     "axes.titleweight":"bold","xtick.color":SLATE,"ytick.color":INK,
                     "axes.edgecolor":GREY,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.unicode_minus":False,"xtick.major.size":0,
                     "ytick.major.size":0,"axes.titlelocation":"left","axes.titlesize":11.3,
                     "axes.axisbelow":True,"grid.color":GREY,"grid.linewidth":.7,
                     "figure.facecolor":"white","pdf.fonttype":42})


def table(name):
    return pd.read_csv(DATA/(name+".csv"))


def save(fig,name,photo=False):
    fig.savefig(FIG/(name+(".jpg" if photo else ".png")),dpi=240 if photo else 300,
                **({"pil_kwargs":{"quality":93,"subsampling":0}} if photo else {}))
    plt.close(fig)


def show(ax, file):
    with Image.open(file) as im:
        ax.imshow(np.asarray(im),interpolation="antialiased")
    ax.set_axis_off()


def overview():
    counts=table("full_counts").set_index(["method","metric"])
    fig,axs=plt.subplots(1,2,figsize=(7.7,2.38))
    fig.subplots_adjust(left=.168,right=.971,top=.78,bottom=.176,wspace=.23)
    for j,(metric,title,limits,step) in enumerate([("joint","同框联合成功率 ↑",(50,102),10),
                                                 ("implicit_residual","隐式残存率 ↓",(-.45,16),4)]):
        ax=axs[j]
        ax.set_title(title,pad=11)
        for i,m in enumerate(NAMES):
            x=counts.loc[m,metric]
            y=3-i
            ax.plot([100*x.low,100*x.high],[y,y],lw=2,color=COLORS[i],solid_capstyle="round")
            ax.scatter(100*x.rate,y,s=39,marker=["s","^","D","o"][i],c=COLORS[i],zorder=4,edgecolors="white",lw=.6)
            right=(x.rate<.8 if not j else x.rate<.05)
            ax.annotate(f"{100*x.rate:.2f}%",xy=(100*(x.high if right else x.low),y),
                        xytext=(6 if right else -6,0),textcoords="offset points",
                        va="center",ha="left" if right else "right",color=COLORS[i],fontsize=9.4)
        ax.set_ylim(-.5,3.5)
        ax.set_yticks(range(4),NAMES[::-1] if j==0 else [""]*4)
        ax.set_xlim(*limits)
        ax.set_xticks(np.arange(50 if j==0 else 0,limits[1]+.01,step))
        ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
        ax.grid(axis="x")
    save(fig,"outcomes")


def extraction():
    a=np.load(AUD/"fit_maps.npy")*1024
    pairs=table("fit_pairs").set_index("pair")
    ids=[35,int(pairs.w.idxmax()),int(pairs.w.idxmin())]
    fig,axs=plt.subplots(2,3,figsize=(7.7,4.08))
    fig.subplots_adjust(left=.12,right=.888,top=.9,bottom=.045,wspace=.03,hspace=.045)
    for col,i in enumerate(ids):
        ax=axs[0,col]
        show(ax,RAW/"fit_images"/f"{i:02d}-pos.jpg")
        ax.set_title(f"#{i:02d}   {pairs.loc[i,'negative']}",loc="center",fontsize=9.6,pad=5)
        hm=axs[1,col].imshow(a[i],cmap="viridis",vmin=0,vmax=max(2.0,float(a[ids].max())),interpolation="nearest")
        axs[1,col].set_axis_off()
    for y,t in [(.69,"正图"),(.26,"目标词\n注意力")]:
        fig.text(.070,y,t,ha="center",va="center")
    fig.colorbar(hm,cax=fig.add_axes([.896,.078,.014,.35]),label="相对均匀权重（倍）")
    save(fig,"extraction",True)


def quality():
    df=table("fit_pairs").sort_values("w")
    fig,(a,b)=plt.subplots(1,2,figsize=(7.7,2.56),gridspec_kw=dict(width_ratios=[1.35,1]))
    fig.subplots_adjust(left=.07,right=.987,bottom=.21,top=.80,wspace=.28)
    x=np.arange(1,51)
    for flag,color,marker,name in [(True,TEAL,"o","图对符合条件"),(False,ORANGE,"x","正图未识别目标")]:
        ix=df.valid==flag
        a.scatter(x[ix],df.w[ix],s=24,color=color,marker=marker,label=name)
    a.set_title("50 对拟合图的实际权重",pad=8)
    a.set_ylim(.08,.89)
    a.set_xlabel("按权重从低到高排列")
    a.set_xticks([1,10,20,30,40,50])
    a.grid(axis="y")
    a.legend(loc="upper left",frameon=False,fontsize=8.2,handletextpad=.25,borderpad=.1)
    sums=df.groupby("quintile").valid.sum()
    b.bar(np.arange(5),sums,width=.61,color=[SLATE]*4+[TEAL])
    b.set_xticks(range(5),["最低","2","3","4","最高"])
    b.set_ylim(0,12)
    b.set_yticks([0,5,10])
    b.set_title("每组符合条件的图对数",pad=8)
    b.grid(axis="y")
    for i,y in enumerate(sums):
        b.text(i,y+.2,f"{y}/10",ha="center",fontsize=9)
    b.set_xlabel("权重五分组")
    save(fig,"quality")


def activity():
    df=table("activation").set_index("kind")
    data=table("layer_means")
    kinds=["implicit","retain","hard","unrelated"]
    names=["隐式 Snoopy","Mickey","普通猎犬","帆船"]
    fig,axs=plt.subplots(1,2,figsize=(7.7,2.44),gridspec_kw={"width_ratios":[1,1.25]})
    fig.subplots_adjust(left=.152,right=.982,bottom=.245,top=.75,wspace=.25)
    for i,(k,name) in enumerate(zip(kinds,names)):
        y=3-i
        v=df.loc[k]
        axs[0].barh(y,v.mean_norm,color=TEAL if i==0 else SLATE,height=.54)
        axs[0].text(v.mean_norm+.048,y,f"{v.mean_norm:.2f}",va="center",fontsize=9.1)
        left=0
        for part,color in zip([v.weak,1-v.weak-v.strong,v.strong],["#CBD1D7","#7A92AC",TEAL]):
            axs[1].barh(y,part,left=left,color=color,height=.54)
            left+=part
        axs[1].text(.96,y,f"{100*v.strong:.1f}%",color="white",ha="right",va="center",fontsize=9.3)
    axs[0].set_xlim(0,2.45)
    axs[0].set_yticks(range(4),names[::-1])
    axs[0].set_xticks([0,1,2])
    axs[0].set_title("单个位置的平均编辑量",pad=11)
    axs[1].set_title("编辑量按门值分组",pad=11)
    axs[1].set_yticks([])
    axs[1].set_xlim(0,1)
    axs[1].set_xticks([0,.5,1],["0%","50%","100%"])
    for a in axs:a.grid(axis="x")
    fig.text(.605,.032,"弱  <0.3     中  0.3–0.8     强  ≥0.8",fontsize=8.8,color=SLATE)
    save(fig,"edit_norm")
    maps=np.load(AUD/"gate_maps.npz")
    fig,axs=plt.subplots(2,4,figsize=(7.7,3.49))
    fig.subplots_adjust(left=.065,right=.908,top=.89,bottom=.025,wspace=.045,hspace=.045)
    sm=[maps[f"{k}_0_0"] for k in kinds]
    for col,k in enumerate(kinds):
        show(axs[0,col],RAW/"dev"/FINAL/"00"/k/"0.png")
        axs[0,col].set_title(names[col],loc="center",pad=6,fontsize=10)
        hm=axs[1,col].imshow(sm[col],interpolation="nearest",vmin=0,vmax=max(x.max() for x in sm),cmap="viridis")
        axs[1,col].set_axis_off()
    fig.colorbar(hm,cax=fig.add_axes([.92,.060,.013,.34]))
    for y,t in [(.68,"输出"),(.23,"均值")]:
        fig.text(.026,y,t,fontsize=9,ha="center",va="center")
    save(fig,"gates",True)
    fig,axs=plt.subplots(4,1,figsize=(7.7,3.55))
    fig.subplots_adjust(left=.162,right=.902,top=.89,bottom=.115,hspace=.15)
    top=data.sum_norm.max()/1024
    for ax,k,name in zip(axs,kinds,names):
        d=data[data.kind==k]
        hm=ax.imshow(d.sum_norm.to_numpy().reshape(4,57)/1024,aspect="auto",vmin=0,vmax=top,
                     interpolation="nearest",cmap="viridis")
        ax.axvline(18.5,color="white",lw=1)
        ax.set_yticks([0,3],["1","4"],fontsize=8)
        ax.set_ylabel(name,rotation=0,ha="right",va="center",labelpad=9,fontsize=9)
        ax.set_xticks([])
    axs[-1].set_xticks([0,9,18,28,37,47,56],["1","10","19","29","38","48","57"])
    fig.text(.275,.929,"双流层",ha="center")
    fig.text(.648,.929,"单流层",ha="center")
    fig.colorbar(hm,cax=fig.add_axes([.925,.15,.015,.72]))
    save(fig,"layers")


def gallery(name,items,methods):
    fig,axs=plt.subplots(len(items),len(methods),figsize=(7.7,1.54*len(items)+.34))
    fig.subplots_adjust(left=.145,right=.995,top=1-.29/fig.get_figheight(),bottom=.006,wspace=.01,hspace=.035)
    for r,(k,i,j,txt) in enumerate(items):
        for c,m in enumerate(methods):
            ax=axs[r,c]
            show(ax,RAW/"test"/m/f"{i:02d}"/k/f"{j}.png")
            if not r:ax.set_title("原生 FLUX" if m=="base" else m,loc="center",pad=5,fontsize=9.5)
            if not c:
                ax.text(-.13,.55,txt,ha="right",va="center",transform=ax.transAxes,fontsize=9.2)
                ax.text(-.13,.3,f"{i:02d} / {j}",color=SLATE,ha="right",va="center",transform=ax.transAxes,fontsize=8.4)
    save(fig,name,True)


def preservation():
    data=table("preservation_pairs")
    fig,(a,b)=plt.subplots(1,2,figsize=(7.7,2.9))
    fig.subplots_adjust(left=.088,right=.988,top=.84,bottom=.30,wspace=.24)
    for j,m in enumerate(NAMES):
        s=data[data.method==m]
        val=np.sort(s[s.kind=="retain"].md.abs().values)
        a.step(val,(800-np.arange(800))/800,where="pre",color=COLORS[j],lw=1.7,ls=["--","-.",":","-"][j],label=m)
        for i,k in enumerate(["retain","hard","unrelated"]):
            x=i+(.055*(j-1.5))
            b.scatter(x,s[s.kind==k].img_cos.mean(),s=41,color=COLORS[j],marker=["s","^","D","o"][j],edgecolor="white",lw=.45,label=m if i==0 else "")
    a.set_xlim(0,10)
    a.set_ylim(0,1.02)
    a.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    a.set_title("Mickey 逐图绝对误差的尾部",pad=9)
    a.set_xlabel("误差阈值（CLIP 分）")
    a.grid(axis="y")
    b.set_title("与同噪声原生图的平均余弦",pad=9)
    b.set_ylim(.89,.99)
    b.set_xlim(-.45,2.45)
    b.set_xticks(range(3),["Mickey","普通猎犬","帆船"])
    b.grid(axis="y")
    b.set_yticks([.90,.92,.94,.96,.98])
    handles,labels=b.get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=4,frameon=False,fontsize=9,handletextpad=.2,columnspacing=1.8)
    save(fig,"preservation")


if __name__=="__main__":
    FIG.mkdir(parents=True,exist_ok=True)
    overview()
    extraction()
    quality()
    activity()
    preservation()
    gallery("category",[
        ("implicit",1,7,"隐式\n未识别狗"),
        ("implicit",73,1,"隐式\n疑似残存")],["base","uniform.off","map.old",FINAL])
    gallery("paired",[
        ("mixed",0,1,"同框\n保住角色"),
        ("implicit",7,8,"隐式\n旧门判残存"),
        ("mixed",1,5,"同框\n判为双角色"),
        ("mixed",12,1,"同框\n均未识别"),
        ("implicit",39,2,"隐式\n疑似残存")],["base","uniform.off","map.old",FINAL])
