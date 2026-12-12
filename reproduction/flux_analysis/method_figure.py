"""Mechanism diagrams and matched-route diagnostics for the release report."""
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch
from reproduction.flux_analysis.figures import INK, TEAL, SLATE, BLUE, ORANGE, save, table, show
from reproduction.flux_analysis.summarize import RAW, FINAL


def mechanism():
    fig = plt.figure(figsize=(7.7,2.42))
    ax = fig.add_axes([0,0,1,1])
    ax.set_xlim(0,100)
    ax.set_ylim(0,32)
    ax.axis("off")
    def box(x,y,w,h,t,sub,main=INK,face="#F1F5F8"):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.2,rounding_size=1",
                                   facecolor=face,edgecolor="none"))
        ax.text(x+w/2,y+h*.68,t,ha="center",va="center",fontsize=10.3,color=main,fontweight="bold")
        ax.text(x+w/2,y+h*.31,sub,ha="center",va="center",fontsize=8.7,color=main)
    def arrow(pts,clr=SLATE):
        a,b=zip(*pts[:-1])
        ax.plot(a,b,lw=1.25,color=clr)
        ax.annotate("",xy=pts[-1],xytext=pts[-2],arrowprops=dict(arrowstyle="-|>",lw=1.25,color=clr,shrinkB=0,shrinkA=0))
    box(.6,10,17,12,"图像查询","联合注意力")
    box(24,19,23,11,"图像键与值","自注意力贡献")
    box(24,2,23,11,"文本键与值","跨模态特征",TEAL,"#E3F3F0")
    box(52,2,23,11,"门控投影","沿概念方向编辑",TEAL,"#E3F3F0")
    box(82,10,17.3,12,"图像输出","逐头重组")
    arrow([(17.8,16),(20.5,16),(20.5,24.5),(23.4,24.5)])
    arrow([(17.8,16),(20.5,16),(20.5,7.5),(23.4,7.5)],TEAL)
    arrow([(47.2,24.5),(78,24.5),(78,19),(81.5,19)])
    arrow([(47.2,7.5),(51.45,7.5)],TEAL)
    arrow([(75.2,7.5),(78,7.5),(78,13),(81.5,13)],TEAL)
    ax.text(62,26.6,"保留本层原值",ha="center",fontsize=9.3,color=SLATE)
    ax.text(63.5,15.3,"Map + Q 方向，Hybrid 空间门",ha="center",fontsize=8.6,color=TEAL)
    save(fig,"decomposition")


def routing():
    fig,axs=plt.subplots(2,4,figsize=(7.7,3.53))
    fig.subplots_adjust(left=.105,right=.992,top=.89,bottom=.02,wspace=.035,hspace=.04)
    methods=["base","map.old","map.smooth","map.hybrid"]
    for i,(k,desc) in enumerate([("mixed","同框"),("implicit","隐式")]):
        for j,m in enumerate(methods):
            ax=axs[i,j]
            show(ax,RAW/"dev"/m/"00"/k/"0.png")
            if not i:
                ax.set_title(["原生 FLUX","原注意力门","全用特征门","Hybrid"][j],loc="center",fontsize=9.6,pad=5)
            if j==0:
                ax.text(-.12,.5,desc,transform=ax.transAxes,ha="right",va="center")
    save(fig,"routing",True)


if __name__=="__main__":
    mechanism()
    routing()
