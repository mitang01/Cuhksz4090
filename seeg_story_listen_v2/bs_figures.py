"""Four paper figures and the same regional panels for every testable AAL3 region."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, colors, ticker

from bs_config import (PRIMARY, FIG, OUT, QC, CACHE, MS, HZ, MIN_N, available, read_events,
                       check, status)
from bs_features import waveform

BLUE, RED, GREEN, GOLD, INK, GRAY = "#0069A8","#C74D20","#007B69","#A97705","#172D3B","#647682"
PALETTE = [BLUE, RED, GREEN, GOLD]
B_COLORS = ["#88BED8","#50A0C9","#146FA5","#003E6A"]
P_COLORS = ["#F0AB81","#E78147","#C74D20","#822E12"]
SIZE = 7.2
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7.5,"axes.labelsize":7.5,
    "axes.spines.right":False,"axes.spines.top":False,"axes.linewidth":.65,"axes.edgecolor":INK,
    "xtick.direction":"out","ytick.direction":"out","text.color":INK,"xtick.color":INK,
    "ytick.color":INK,"axes.labelcolor":INK,"xtick.major.size":2.8,"ytick.major.size":2.8,
    "xtick.labelsize":6.9,"ytick.labelsize":6.9,"legend.fontsize":6.8,"legend.frameon":False,
    "pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none","axes.unicode_minus":True})


def save(fig, name):
    for ext in ("pdf","png"):
        fig.savefig(FIG/f"{name}.{ext}", dpi=450, facecolor="white", bbox_inches="tight", pad_inches=.09)
    plt.close(fig)


def panel(ax, letter, title):
    ax.text(-.01,1.075,letter,fontsize=11,weight="bold",va="bottom",transform=ax.transAxes)
    ax.annotate(title,xy=(0,1.085),xycoords="axes fraction",xytext=(12,0),textcoords="offset points",
                fontsize=8.1,weight="bold",va="bottom")


def note(fig, text):
    fig.text(.08,.012,text,fontsize=6.6,color=GRAY,va="bottom")


def label(roi):
    return {"Temporal_Sup":"Superior temporal gyrus","Temporal_Mid":"Middle temporal gyrus",
            "Temporal_Inf":"Inferior temporal gyrus"}.get(roi,roi.replace("_"," "))


def example():
    d = read_events()
    d = d[d["clip"]=="chs_story4_pt8_1"].reset_index(drop=True)
    anchor = np.flatnonzero((d.char=="友") & (d.char.shift(-1)=="原"))
    check(len(anchor)>0,"Example not present in transcript")
    k = anchor[np.argmin(abs(d.end.to_numpy()[anchor]-67.99))]
    d = d.iloc[k-6:k+4].copy()
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ["Noto Sans CJK SC","Noto Sans CJK JP","WenQuanYi Zen Hei",
                              "SimHei","PingFang SC","Heiti SC","STHeiti","Source Han Sans SC"]
                  if f in fonts), None)
    d["symbol"] = d.char if font else "si kan chu ta de peng you yuan lai shu".split()
    return d,font or "DejaVu Sans"


def paradigm():
    screen = pd.read_csv(OUT/"localizer.csv")
    selected = screen[screen.selected==True]
    d,font = example()
    fig = plt.figure(figsize=(SIZE,5.8))
    grid = fig.add_gridspec(3,2,left=.09,right=.97,top=.915,bottom=.115,
                            width_ratios=[.9,1.75],height_ratios=[1.2,.75,.91],wspace=.33,hspace=.75)
    ax = fig.add_subplot(grid[0,0])
    panel(ax,"a","Listening and coverage")
    for a,color,size in [(screen,"#CBD4DA",3.5),(selected,BLUE,7)]:
        ax.scatter(a.mni_x,a.mni_y,s=size,c=color,alpha=.78,linewidths=0)
    ax.set(xlim=(-80,80),ylim=(-100,85),xlabel="MNI x (mm)",ylabel="MNI y (mm)")
    ax.axvline(0,lw=.45,color=GRAY,alpha=.6)
    ax.text(.02,.98,"L",va="top",transform=ax.transAxes)
    ax.text(.95,.98,"R",va="top",transform=ax.transAxes)
    ax = fig.add_subplot(grid[1,0])
    ax.axis("off")
    for j,(s,c) in enumerate([(f"{len(available())} clips in fixed order",INK),
                               ("12 natural clips in 8 families",INK),("1 word sequence  ·  1 playback",INK),
                               (f"{len(screen)} eligible bipolar pairs",GRAY),
                               (f"{len(selected)} pairs track speech",BLUE)]):
        ax.text(0,1-.22*j,s,color=c,weight="bold" if j in (0,4) else "normal",va="top",transform=ax.transAxes)
    tab = available()
    r = tab[tab["clip"]==d["clip"].iloc[0]].iloc[0]
    x = waveform(r.wav)
    lo,hi = d.start.iloc[0], d.end.iloc[-1]
    t = np.arange(round(lo*16000),round(hi*16000))
    sub = grid[0,1].subgridspec(2,1,hspace=.08,height_ratios=[.55,1])
    ax = fig.add_subplot(sub[0])
    panel(ax,"b","Mandarin speech and syllable offsets")
    ax.plot(t/16000,x[t],c=INK,lw=.35,rasterized=True)
    ax.set_xlim(lo,hi)
    ax.axis("off")
    ax = fig.add_subplot(sub[1])
    mel = np.load(CACHE/f"{r['clip']}_audio.npy")[:,:16].T
    ax.imshow(mel,aspect="auto",origin="lower",extent=[-.01,(mel.shape[1]-.5)/HZ,0,16],cmap="magma",
              vmin=np.percentile(mel,10),vmax=np.percentile(mel,99))
    for w in d.itertuples():
        ax.axvline(w.end,c="white",lw=.45,alpha=.76)
        ax.text((w.start+w.end)/2,-1.4,w.symbol,ha="center",va="top",fontfamily=font,
                fontsize=6 if font=="DejaVu Sans" else 7)
    ax.set(xlim=(lo,hi),xticks=[],yticks=[],ylabel="Log mel")
    ax = fig.add_subplot(grid[1,1])
    panel(ax,"c","Prosodic predictors")
    for key,dx,col,txt in [("B",-.008,BLUE,"Boundary"),("P",.008,RED,"Prominence")]:
        ax.vlines(d.end+dx,0,d[key],lw=1.7,color=col,label=txt)
    ax.set(xlim=(lo,hi+.01),ylim=(0,d[["B","P"]].max().max()*1.38),xlabel="Time in WAV (s)",ylabel="Strength")
    ax.legend(ncol=2,loc="upper left",borderaxespad=0)
    ax = fig.add_subplot(grid[2,0])
    panel(ax,"d","Causal Chinese GPT-2")
    h = np.load(CACHE/f"{r['clip']}_gpt.npy",mmap_mode="r")[-1,d.index,:24].T
    h = (h-h.mean(1,keepdims=True))/np.maximum(h.std(1,keepdims=True),1e-7)
    ax.imshow(h,aspect="auto",cmap="RdBu_r",vmin=-2.5,vmax=2.5,interpolation="nearest")
    ax.set_xticks(range(len(d)),d.symbol,fontfamily=font,fontsize=6.4)
    ax.set(yticks=[],ylabel="24 units",xlabel="Character in context")
    ax = fig.add_subplot(grid[2,1])
    panel(ax,"e","Context at consecutive offsets")
    ax.axis("off")
    for j,(title,eq,col) in enumerate([
        ("Current boundary",r"$B_i\,\times\,\mathbf{C}_i$",BLUE),
        ("Preceding boundary",r"$B_{i-1}\,\times\,\mathbf{C}_i$",RED)]):
        u = .23+.52*j
        ax.text(u,.81,title,ha="center",weight="bold",color=col,transform=ax.transAxes)
        ax.text(u,.43,eq,ha="center",fontsize=13,color=col,transform=ax.transAxes)
    ax.text(.49,.05,"C is the contextual vector at the target syllable.",ha="center",transform=ax.transAxes)
    note(fig,f"{screen.subject.nunique()} listeners with eligible pairs. One listener heard 12 clips. Blue marks speech tracking. "
             "Heat map, layer 12 (z).")
    save(fig,"Fig1_paradigm")


def sig(p):
    if not np.isfinite(p):
        return "–"
    return "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else "ns"


def forest(ax, tab, keys, names, colors_, xlabel, tested=True, dots=None):
    if not len(tab):
        ax.text(.5,.5,"No contributing pairs",ha="center",transform=ax.transAxes)
        ax.axis("off")
        return
    if tested:
        ax.axvline(0,lw=.8,color="#93A5AF",ls="--")
    for j,(k,col) in enumerate(zip(keys,colors_)):
        a = tab.loc[k]
        if dots is not None:
            x = dots[k].dropna().values
            ax.scatter(x,j+np.linspace(-.23,.23,len(x)),s=9,color=col,alpha=.4,linewidths=0)
        ax.plot([a.lo,a.hi],[j,j],color=col,lw=1.45)
        ax.plot(a["mean"],j,"o",ms=5,mec="white",mew=.55,color=col)
        if tested:
            ax.text(1.025,j,sig(a.p_holm),ha="left",va="center",color=col,
                    transform=ax.get_yaxis_transform(),weight="bold" if a.p_holm<.05 else "normal")
    ax.set_yticks(np.arange(len(keys)),names)
    ax.set_ylim(len(keys)-.44,-.56)
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
    ax.tick_params(axis="y",length=0)
    ax.spines["left"].set_visible(False)
    ax.margins(x=.10)


def region_heat(ax, tests, keys, names):
    d = tests[(tests.n>=MIN_N)&tests.effect.isin(keys)]
    if d.empty:
        ax.text(.5,.5,"No region met the coverage threshold",ha="center",transform=ax.transAxes)
        ax.axis("off")
        return
    regions = sorted(d.roi.unique(),key=lambda s:(s!=PRIMARY,s))
    matrix = d.pivot(index="roi",columns="effect",values="mean").loc[regions,keys]*100
    p = d.pivot(index="roi",columns="effect",values="p_holm").loc[regions,keys]
    limit = max(np.nanmax(abs(matrix.values)),1e-5)
    ax.imshow(matrix,cmap="RdBu_r",vmin=-limit,vmax=limit,aspect="auto",interpolation="nearest")
    for i,j in np.ndindex(matrix.shape):
        z = matrix.iloc[i,j]
        stars = sig(p.iloc[i,j])
        value = f"{z:+.3f}" + (stars if "*" in stars else "")
        ax.text(j,i,value,ha="center",va="center",fontsize=7,
                color="white" if abs(z)>.6*limit else INK)
    n = d.groupby("roi").n.max()
    ax.set_xticks(range(len(names)),names)
    ax.set_yticks(range(len(regions)),[f"{r}  ({n[r]})" for r in regions],fontsize=6.3)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)


def encoding(tests):
    tab = tests[tests.roi==PRIMARY].set_index("effect")
    n = int(tab.loc["M0","n"]) if len(tab) else 0
    nr = tests.loc[tests.n>=MIN_N,"roi"].nunique()
    height = max(.83,nr*.24)
    fig = plt.figure(figsize=(SIZE,3.35+height))
    grid = fig.add_gridspec(2,3,left=.085,right=.945,top=.89,bottom=.18,
                            width_ratios=[1.1,1,1],height_ratios=[1.7,height],hspace=.85,wspace=.72)
    ax = fig.add_subplot(grid[0,0])
    panel(ax,"a","Nested TRFs")
    ax.axis("off")
    for i,(k,v) in enumerate([("M0","A"),("M1","A + B"),("M2","A + P"),("M3","A + B + P")]):
        ax.text(.01,.88-i*.21,k,weight="bold",transform=ax.transAxes)
        ax.text(.35,.88-i*.21,v,color=[GRAY,BLUE,RED,GREEN][i],transform=ax.transAxes)
    ax.text(.01,.02,"A includes acoustic, tone\nand timing controls.",fontsize=6.6,color=GRAY,transform=ax.transAxes)
    ax = fig.add_subplot(grid[0,1])
    panel(ax,"b",f"STG fit  (n = {n})")
    keys = ["M0","M1","M2","M3"]
    forest(ax,tab,keys,keys,[GRAY,BLUE,RED,GREEN],"Held-out R²",False)
    ax = fig.add_subplot(grid[0,2])
    panel(ax,"c","STG gains")
    keys,names = ["boundary","prominence","prosody"],["B","P","Joint"]
    forest(ax,tab,keys,names,PALETTE,"ΔR²")
    ax = fig.add_subplot(grid[1,:])
    pos = ax.get_position()
    ax.set_position([.31,pos.y0,.63,pos.height])
    panel(ax,"d","Regional gains in percentage points")
    region_heat(ax,tests,keys,["Boundary","Prominence","Joint"])
    note(fig,"STG, superior temporal gyrus. Lines show participant-bootstrap 95% CIs. Regional labels give listener counts.\n"
             "Holm-adjusted tests within each analysis family. * p < 0.05    ** p < 0.01    *** p < 0.001    ns, nonsignificant    – untested")
    save(fig,"Fig2_encoding")


def waves(ax, d, keys, names, cols, ylabel, tested=False):
    if not len(d):
        ax.text(.5,.5,"No contributing pairs",ha="center",transform=ax.transAxes)
        ax.axis("off")
        return
    ax.axhline(0,color="#BBC5CB",lw=.55)
    ax.axvline(0,color=GRAY,lw=.65,ls="--")
    for j,(key,name,col) in enumerate(zip(keys,names,cols)):
        t = d[d.effect==key].sort_values("ms")
        ax.plot(MS,t["mean"],color=col,lw=1.05,label=name)
        ax.fill_between(MS,t.lo,t.hi,facecolor=col,alpha=.15,edgecolor="none")
        if tested:
            for lag in t.ms[t.significant]:
                ax.plot([lag-10,lag+10],[.042+.047*j]*2,lw=1.9,color=col,
                        solid_capstyle="butt",transform=ax.get_xaxis_transform())
    ax.set(xlim=(-500,500),xticks=[-500,-250,0,250,500],xlabel="Time from offset (ms)",ylabel=ylabel)
    lo,hi = ax.get_ylim()
    ax.set_ylim(lo-.14*(hi-lo),hi+.25*(hi-lo))
    ax.legend(loc="upper left",ncol=len(names),handlelength=1.15,columnspacing=.9,
              handletextpad=.4,borderaxespad=.3)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4))


def dynamics(tests, times, roi, name):
    tab = tests[tests.roi==roi].set_index("effect")
    n = int(tab.loc["M0","n"]) if len(tab) else 0
    d = times[times.roi==roi]
    fig = plt.figure(figsize=(SIZE,6.85))
    grid = fig.add_gridspec(3,2,left=.105,right=.93,top=.89,bottom=.13,
                            height_ratios=[1,1,.92],wspace=.37,hspace=.76)
    fig.text(.094,.968,f"{label(roi)}    ·    {n} listeners",fontsize=9,weight="bold")
    for i,key in enumerate(["B","P"]):
        ax = fig.add_subplot(grid[0,i])
        panel(ax,"ab"[i],["Boundary strength","Prominence"][i])
        waves(ax,d,[key+str(v) for v in range(1,5)],["Q1","Q2","Q3","Q4"],
              [B_COLORS,P_COLORS][i],"HGA (z)")
    ax = fig.add_subplot(grid[1,0])
    panel(ax,"c","Adjusted continuous effects")
    waves(ax,d,["adjusted_B","adjusted_P"],["Boundary","Prominence"],[BLUE,RED],"β (HGA z / SD)",True)
    ax = fig.add_subplot(grid[1,1])
    panel(ax,"d","Direct contrast")
    waves(ax,d,["adjusted_diff"],["Boundary − prominence"],[GREEN],"Δβ (HGA z / SD)",True)
    for i,w in enumerate(["pre","post"]):
        ax = fig.add_subplot(grid[2,i])
        panel(ax,["e"," "][i],["Pre-offset   −200 to 0 ms","Post-offset   0 to 300 ms"][i])
        keys = [f"{a}_{b}_{w}" for a in ("raw","adjusted","no_pause") for b in ("B","P")]
        forest(ax,tab,keys,["Raw B","Raw P","Adj. B","Adj. P","No pause B","No pause P"],[BLUE,RED]*3,
               "Mean β (HGA z / SD)")
    note(fig,"Bands and lines show listener-bootstrap 95% CIs. Colored bars mark max-|t| corrected p < 0.05. Quartiles are descriptive.\n"
             "B, boundary. P, prominence. Window tests use Holm correction. * p < 0.05    ** p < 0.01    *** p < 0.001    ns, nonsignificant    – untested")
    save(fig,name)


def context(tests):
    tab = tests[tests.roi==PRIMARY].set_index("effect")
    n = int(tab.loc["M0","n"]) if len(tab) else 0
    dots = pd.read_csv(OUT/"listener_contributions.csv")
    dots = dots[dots.roi==PRIMARY]
    nr = tests.loc[tests.n>=MIN_N,"roi"].nunique()
    h = max(.8,.235*nr)
    fig = plt.figure(figsize=(SIZE,5.95+h))
    grid = fig.add_gridspec(4,2,left=.126,right=.93,top=.935,bottom=.113,
                            height_ratios=[1,1.18,h,1.25],wspace=.6,hspace=.8)
    ax = fig.add_subplot(grid[0,0])
    panel(ax,"a","Same boundary, two targets")
    ax.axis("off")
    d,font = example()
    a,b = d.iloc[6],d.iloc[7]
    ax.text(.20,.72,a.symbol,fontfamily=font,fontsize=14,ha="center",transform=ax.transAxes)
    ax.text(.78,.72,b.symbol,fontfamily=font,fontsize=14,ha="center",transform=ax.transAxes)
    ax.plot([.48,.48],[.63,.98],color=GRAY,ls="--",lw=.9,transform=ax.transAxes)
    ax.text(.20,.46,r"$B_i \times \mathbf{C}_i$",color=BLUE,fontsize=11,ha="center",transform=ax.transAxes)
    ax.text(.78,.46,r"$B_i \times \mathbf{C}_{i+1}$",color=RED,fontsize=11,ha="center",transform=ax.transAxes)
    for u,row,txt,col in [(.20,a,"Current",BLUE),(.78,b,"Preceding",RED)]:
        ax.text(u,.14,f"{txt}\n{row.end:.2f} s",ha="center",va="center",color=col,transform=ax.transAxes)
    ax = fig.add_subplot(grid[0,1])
    panel(ax,"b",f"STG joint gain  (n = {n})")
    forest(ax,tab,["joint"],["MD − MA"],[GREEN],"Held-out ΔR²",dots=dots)
    ax = fig.add_subplot(grid[1,:])
    pos = ax.get_position()
    ax.set_position([.23,pos.y0,.65,pos.height])
    panel(ax,"c","Unique gains in STG")
    forest(ax,tab,["current","previous","current_control","previous_control"],
           ["Current","Preceding","Current + S","Preceding + S"],[BLUE,RED,BLUE,RED],"Held-out ΔR²",dots=dots)
    ax = fig.add_subplot(grid[2,:])
    pos = ax.get_position()
    ax.set_position([.315,pos.y0,.61,pos.height])
    panel(ax,"d","Regional interaction gains in percentage points")
    region_heat(ax,tests,["current","previous","joint"],["Current","Preceding","Joint"])
    ax = fig.add_subplot(grid[3,:])
    pos = ax.get_position()
    ax.set_position([.23,pos.y0,.65,pos.height])
    panel(ax,"e","Matched context gain in STG")
    if len(tab):
        for i,(key,txt,col) in enumerate([("current","Current",BLUE),("previous","Preceding",RED)]):
            g = tab.loc[[key+"_Q"+str(q) for q in range(1,5)]]
            x = np.arange(1,5)+(-.06 if i==0 else .06)
            mark = sig(tab.loc[key+"_Q4-Q1","p_holm"])
            ax.vlines(x,g.lo,g.hi,color=col,lw=1)
            ax.plot(x,g["mean"],"-o",ms=3,color=col,lw=1,label=txt+"  "+mark)
        ax.axhline(0,color=GRAY,lw=.65,ls="--")
        ax.set(xticks=range(1,5),xticklabels=["Q1","Q2","Q3","Q4"],ylabel="Normalized gain")
        ax.margins(y=.34)
        ax.legend(loc="upper left",ncol=2,columnspacing=.8,handlelength=1.1,borderaxespad=.1)
    else:
        ax.axis("off")
    note(fig,"Dots represent listeners. Lines show bootstrap 95% CIs. S adds acoustic interactions. Panel e compares Q4 with Q1 within each series.\n"
             "Holm-adjusted tests. * p < 0.05    ** p < 0.01    *** p < 0.001    ns, nonsignificant    – untested. Regional labels include n.")
    save(fig,"Fig4_context")


if __name__=="__main__":
    status("group")
    status("figures","RUNNING")
    tables = pd.read_csv(OUT/"group_tests.csv")
    times = pd.read_csv(OUT/"time_tests.csv")
    paradigm()
    encoding(tables)
    dynamics(tables,times,PRIMARY,"Fig3_dynamics")
    context(tables)
    for roi in tables.loc[tables.n>=MIN_N,"roi"].unique():
        if roi != PRIMARY:
            dynamics(tables,times,roi,"Regional_"+roi.replace("/","-"))
    status("figures","COMPLETE")
