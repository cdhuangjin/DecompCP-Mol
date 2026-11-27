"""Render vector-first JCIM closure figures directly from the audited result tables."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image

from closure_summary import SUB, load

DEST = SUB/"figures"
BLUE, TEAL, AMBER, INK, GREY = "#246485", "#1D776C", "#B16A24", "#192F3E", "#7A8692"
plt.rcParams.update({"font.size":8, "axes.spines.top":False, "axes.spines.right":False,
                     "axes.linewidth":.7, "pdf.fonttype":42, "svg.fonttype":"path"})


def save(fig, path):
    for suffix in ("png","pdf","svg"):
        fig.savefig(path.with_suffix("."+suffix),dpi=600,facecolor="white")
    plt.close(fig)


def diagram(toc):
    fig=plt.figure(figsize=(3.25,1.75) if toc else (7,2.6))
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")

    def box(x,y,w,h,caption,fill,size):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.006,rounding_size=.022",
                                   facecolor=fill,edgecolor=INK,linewidth=.7))
        ax.text(x+w/2,y+h/2,caption,ha="center",va="center",color=INK,fontsize=size)

    def arrow(x,y,xx,yy):
        ax.add_patch(FancyArrowPatch((x,y),(xx,yy),arrowstyle="-|>",mutation_scale=7,
                                     shrinkA=1,shrinkB=1,color=INK,lw=.75))

    if toc:
        box(.04,.74,.41,.20,"Chemical novelty","#E1F0F6",8)
        box(.55,.74,.41,.20,"Local sensitivity","#FCEDD8",8)
        arrow(.245,.734,.38,.649)
        arrow(.755,.734,.62,.649)
        box(.18,.48,.64,.16,"Risk-constrained routing","#E9EEF1",8)
        for x,caption,color in ((.035,"Local\nreview","#FCEDD8"),(.355,"Retained\nchemistry","#DDEFE7"),
                                (.675,"Novelty\nabstention","#E1F0F6")):
            arrow(.5,.47,x+.145,.395)
            box(x,.212,.29,.18,caption,color,8)
        arrow(.5,.205,.5,.17)
        box(.25,.022,.50,.14,"Selective conformal sets","#DDEFE7",8)
        save(fig,SUB/"TOC-graphic")
        with Image.open(SUB/"TOC-graphic.png") as source:
            source.convert("RGB").save(SUB/"TOC-graphic.tif",dpi=(600,600),compression="tiff_lzw")
    else:
        box(.02,.56,.275,.33,"Chemical novelty\nMorgan neighbors and\nrepresentation distance","#E1F0F6",9)
        box(.02,.10,.275,.33,"Local sensitivity\nTraining-label roughness and\nBRICS-deletion response","#FCEDD8",9)
        arrow(.303,.725,.362,.544)
        arrow(.303,.265,.362,.465)
        box(.365,.32,.255,.37,"Risk-constrained routing\nChoose the allocation on\ncalibration data","#E9EEF1",9)
        for y,label,clr in ((.72,"Novelty abstention\nDefer unfamiliar compounds","#E1F0F6"),
                            (.42,"Local review\nExamine sensitivity","#FCEDD8"),
                            (.10,"Retained chemistry\nCalibrate on retained reference","#DDEFE7")):
            arrow(.628,.505,.691,y+.091)
            box(.695,y,.282,.18,label,clr,9)
        save(fig,DEST/"fig1-framework")


def selective():
    fig, axes = plt.subplots(1,3,figsize=(7,2.65),layout="constrained")
    data = load("A-protocol-summary").query("budget==0.2 and cohort=='zone1'")
    order = ["scaffold_known","scaffold_new","butina"]
    items=[("legacy_full","Full DecompCP",GREY,"o"),("selective_split","Retained split",TEAL,"s"),
           ("selective_normalized","Retained normalized",BLUE,"D"),("selective_weighted","Retained tilt",AMBER,"^")]
    for ax,(col,title) in zip(axes,[("coverage_gap","Absolute 90% coverage gap"),
                                   ("minority_coverage","Minority-class coverage"),
                                   ("set_size","Classification set size")]):
        for method,name,color,marker in items:
            d=data[data.method==method].set_index("protocol").loc[order,col]
            ax.plot(range(3),d,c=color,marker=marker,label=name,lw=1.2,ms=4)
        ax.set_xticks(range(3),["Known","Novel","Butina"])
        ax.set_title(title,fontsize=8)
        ax.grid(axis="y",alpha=.23)
        if col=="minority_coverage":
            ax.axhline(.9,ls="--",lw=.7,c="#5C6873")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=4,frameon=False,fontsize=7.5)
    save(fig,DEST/"fig4-selective")


def pareto():
    surface = load("B-pareto-grid").query("dataset=='Lipophilicity.csv' and protocol=='mixed' and budget==.2")
    chosen = load("B-lipophilicity-mixed")
    fig, axes = plt.subplots(2,2,figsize=(7,4.15),layout="constrained",sharex=True)
    markers=[("legacy_dual","Legacy","X",INK),("pooled","Pooled","P",GREY),("guard0","Guard 0%","s",TEAL),
             ("guard1","Guard 1%","D",AMBER),("tanimoto","Tanimoto","^","#7F5590")]
    for ax,(model,d) in zip(axes.flat,surface.groupby("model")):
        means=d.groupby("novelty_fraction")[["fixed_recall","aurc","cliff_local_recall"]].mean()
        ax.plot(means.fixed_recall,means.aurc,lw=.9,c=BLUE)
        points=ax.scatter(means.fixed_recall,means.aurc,c=means.cliff_local_recall,s=16,
                          cmap="viridis",vmin=0,vmax=1,zorder=2)
        for m,title,marker,color in markers:
            r=chosen[(chosen.model==model)&(chosen.method==m)].iloc[0]
            ax.scatter(r.recall,r.aurc,c=color,marker=marker,s=33,zorder=3,
                       edgecolors="white",linewidths=.4,label=title)
        ax.set_title(model)
        ax.grid(alpha=.15)
    fig.supxlabel("Extreme novelty recall (maximum Tanimoto similarity ≤ 0.4)",fontsize=8)
    fig.supylabel("AURC (lower is better)",fontsize=8)
    cb=fig.colorbar(points,ax=axes,fraction=.032,pad=.035)
    cb.set_label("Local roughness proxy recall",fontsize=8)
    handles, labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncol=5,frameon=False,fontsize=7.5)
    save(fig,DEST/"fig3-pareto")


def target(parent=None):
    data=load("C-target-mechanisms").query("protocol=='scaffold_new'").copy()
    data=data.sort_values("target",key=lambda x:x.str[6:].astype(int))
    data["id"]=data.target.str[6:]
    fig = plt.figure(figsize=(7,3.45),layout="constrained") if parent is None else parent
    axes = fig.subplots(1,2,sharey=True,gridspec_kw={"width_ratios":[1.27,1]})
    positions=np.arange(len(data))
    ax=axes[0]
    for ticks,(model,label,color,marker) in zip((-.22,0,.22),
            (("fixed","50/50",BLUE,"o"),("gated","Gated",TEAL,"D"),("adaptive","Adaptive",AMBER,"^"))):
        d=data["auroc_"+model]-data.auroc_roughness
        ax.scatter(d,positions+ticks,s=22,c=color,marker=marker,label=label)
    ax.axvline(0,lw=.75,c=GREY)
    ax.set(yticks=positions,yticklabels=data.id,xlabel="AUROC change vs roughness",ylabel="ChEMBL target")
    ax.invert_yaxis()
    ax.legend(loc="lower right",frameon=False,fontsize=7.5)
    ax.grid(axis="y",alpha=.2)
    ax=axes[1]
    ax.barh(positions,data.single_cut_mmp,color="#76A7B6",height=.67,label="Single-cut MMP")
    ax.barh(positions,data.scaffold_change,left=data.single_cut_mmp,color="#D49A55",height=.67,label="Scaffold change")
    others=(1-data.single_cut_mmp-data.scaffold_change).clip(lower=0)
    ax.barh(positions,others,left=data.single_cut_mmp+data.scaffold_change,color="#D5DAD8",height=.67,label="Other")
    ax.set(xlim=(0,1),xlabel="Share among reconstructed pairs")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,1.12),ncol=3,frameon=False,fontsize=7.2)
    if parent is None:
        save(fig,DEST/"fig5-targets")
    else:
        axes[0].set_title("A  Target-specific ranking")
        axes[1].set_title("B  Reconstructed pair classes",pad=17)



def supplemental_frontier():
    grid = load("B-pareto-grid").query("dataset=='Lipophilicity.csv' and protocol=='mixed' and model=='RF' and seed==0 and budget==.2")
    assert len(grid)==21
    fig,ax=plt.subplots(figsize=(3.25,2.8),layout="constrained")
    ax.plot(grid.fixed_recall,grid.aurc,lw=.9,c=BLUE)
    points=ax.scatter(grid.fixed_recall,grid.aurc,c=grid.cliff_local_recall,s=24,cmap="viridis",vmin=0,vmax=1)
    chosen=grid[grid.test_pareto]
    ax.scatter(chosen.fixed_recall,chosen.aurc,s=60,facecolors="none",edgecolors=INK,lw=.85,label="Nondominated")
    ax.set(xlabel="Extreme novelty recall",ylabel="AURC")
    ax.legend(loc="best",fontsize=7)
    fig.colorbar(points,ax=ax,label="Local proxy recall")
    save(fig,DEST/"figS1-frontier")


if __name__=="__main__":
    DEST.mkdir(exist_ok=True)
    diagram(True)
    diagram(False)
    selective()
    pareto()
    target()
    supplemental_frontier()

