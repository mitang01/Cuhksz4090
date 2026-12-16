"""Group figures, editable PDF and 600 dpi PNG. No fabricated decoding values."""
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from design import CACHE, OUT, SEED, SUBJECTS, events
from group import neural, networks, summary, MIN_REGION_N

INK,BLUE,TEAL,VIOLET,GRAY = '#203448','#375E86','#30827C','#76659A','#9CACBA'
colors = [BLUE,TEAL,VIOLET]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'axes.titlesize':8,
    'axes.titleweight':'bold','axes.titlepad':8,'axes.spines.top':False,'axes.spines.right':False,
    'axes.linewidth':.65,'axes.edgecolor':INK,'text.color':INK,'axes.labelcolor':INK,
    'xtick.color':INK,'ytick.color':INK,'xtick.major.width':.6,'ytick.major.width':.6,
    'xtick.major.size':2.5,'ytick.major.size':2.5,'legend.frameon':False,'legend.fontsize':6.3,
    'pdf.fonttype':42,'svg.fonttype':'none','lines.linewidth':1.3,'savefig.facecolor':'white'})


def panel(fig,cell,letter,title):
    a = fig.add_subplot(cell)
    a.set_title(title,loc='left')
    a.text(-.16,1.06,letter,fontsize=10,weight='bold',transform=a.transAxes,va='bottom')
    a.yaxis.set_major_locator(MaxNLocator(5))
    return a


def save(fig,name,note):
    fig.text(.055,.014,note,fontsize=6.2,color=INK)
    for ext in ['pdf','png']:
        fig.savefig(OUT/f'{name}.{ext}',dpi=600,bbox_inches='tight',pad_inches=.055)
    plt.close(fig)


def stars(p):
    return '–' if not np.isfinite(p) else '***' if p<.001 else '**' if p<.01 else '*' if p<.05 else 'ns'


def empty(a,text):
    a.set(xticks=[],yticks=[])
    for s in a.spines.values():
        s.set_visible(True)
        s.set_color(GRAY)
        s.set_linestyle((0,(4,4)))
    a.text(.5,.5,text,ha='center',va='center',transform=a.transAxes,fontsize=7,linespacing=1.6)


def dots(a,x,i,color,scale=1,paired_plot=False):
    v = np.asarray(x.dropna())*scale
    if not len(v):
        return
    s = summary(v,minimum=100)
    jitter = np.zeros(len(v)) if paired_plot else np.linspace(-.12,.12,len(v))
    a.scatter(i+jitter,v,s=11,color=color,alpha=.38,lw=0)
    a.plot([i,i],[s['lo'],s['hi']],lw=1.5,c=INK)
    a.scatter(i,s['mean'],s=16,marker='D',color=color,edgecolors='white',lw=.4,zorder=4)


def paired(a,data,labels,p,ylabel,scale=1):
    v = data.dropna()*scale
    if len(v)<2:
        empty(a,'Insufficient paired coverage')
        return
    a.plot([0,1],v.to_numpy().T,c=GRAY,alpha=.5,lw=.7)
    for i,k in enumerate(v):
        dots(a,v[k],i,colors[i],paired_plot=True)
    a.set(xticks=[0,1],xticklabels=labels,xlim=(-.45,1.45),ylabel=ylabel)
    lo,hi = a.get_ylim()
    a.set_ylim(lo,hi+(hi-lo)*.28)
    a.plot([0,0,1,1],[.78,.82,.82,.78],transform=a.get_xaxis_transform(),color=INK,lw=.7)
    a.text(.5,.85,f'{stars(p)}   P = {p:.3g}' if np.isfinite(p) else 'Descriptive only',
           transform=a.transAxes,ha='center')


def wave(a,curves,features):
    a.axhline(0,c=GRAY,lw=.65)
    for j,key in enumerate(features):
        q = curves[curves.feature==key]
        col = VIOLET if key=='C' else colors[j]
        a.fill_between(q.ms,q.lo,q.hi,color=col,alpha=.18,lw=0)
        a.plot(q.ms,q['mean'],c=col,label=key)
        sig = q.ms[q.p_max<.05]
        a.scatter(sig,[.04+j*.05]*len(sig),c=col,marker='_',s=25,
                  transform=a.get_xaxis_transform(),clip_on=False)
    a.margins(y=.23)
    a.set(xlabel='Lag from feature timestamp (ms)',ylabel='HFA (SD per unit)',xlim=(0,400))
    a.legend(ncol=2,loc='upper right')


def fig1(p,test,counts,curves):
    fig = plt.figure(figsize=(7.2,6.7))
    grid = fig.add_gridspec(3,6,left=.09,right=.985,bottom=.1,top=.94,hspace=.68,wspace=1.5)
    a = panel(fig,grid[0,:2],'a','Two méi–yǒu tokens')
    b = panel(fig,grid[0,2:4],'b','Band changes')
    z = dict(np.load(CACHE/'szdt3.npz'))
    for j,(i,t) in enumerate([(628,12.51),(3700,73.95)]):
        u = np.arange(-3,3)
        a.plot(20*u,z['E'][i+u],c=colors[j],marker='o',ms=2.7,label=f'{t:.2f} s')
        b.bar(np.arange(1,33)+.38*j-.19,z['A'][i]-z['A'][i-2],.38,color=colors[j],alpha=.85)
    a.axvspan(-40,0,color=GRAY,alpha=.13)
    a.set(xticks=[-60,-40,-20,0,20,40],xlabel='From later frame (ms)',ylabel='Log RMS')
    a.legend()
    b.axhline(0,color=GRAY,lw=.6)
    b.set(xticks=[1,10,20,32],xlabel='Mel band',ylabel='Amplitude change')
    c = panel(fig,grid[0,4:],'c','Decoding E')
    empty(c,'Envelope reconstruction\nNeural-only test R²\nvs shifted null\nPending decoding results')
    d = panel(fig,grid[1,:3],'d','Bipolar coverage')
    d.set_ylabel('Pairs per listener')
    for j,k in enumerate(['size','sum','used']):
        dots(d,counts.groupby(level=0)[k].mean().reindex(SUBJECTS,fill_value=0),j,colors[j])
    d.set(xticks=range(3),xticklabels=['Screened','Responsive','Analyzed'],xlim=(-.5,2.5),ylim=(0,None))
    e = panel(fig,grid[1,3:],'e','Envelope response')
    wave(e,curves,['E'])
    f = panel(fig,grid[2,:3],'f','Held-out encoding')
    f.axhline(0,color=GRAY,lw=.65)
    for j,k in enumerate(['M1','M2','M3','M4','M5']):
        dots(f,p[k],j,colors[j%3])
        key = k if j==0 else k+'-M1'
        f.text(j,.92,stars(test.loc[key,'p_adj']),transform=f.get_xaxis_transform(),ha='center')
    f.set(xticks=range(5),xticklabels=['M1\nE','M2\nG','M3\nBands','M4\nRises','M5\nBoth'],ylabel='Test R²')
    f.margins(x=.1,y=.21)
    g = panel(fig,grid[2,3:],'g','Incremental prediction')
    g.axhline(0,color=GRAY,lw=.65)
    for j,k in enumerate(['unique E','beyond E']):
        dots(g,p[k],j,colors[j],100)
        g.text(j,.92,stars(test.loc[k,'p_adj']),transform=g.get_xaxis_transform(),ha='center')
    g.set(xticks=[0,1],xticklabels=['E added to M5','M5 added to E'],xlim=(-.55,1.55),ylabel='ΔR² (percentage points)')
    g.margins(y=.23)
    save(fig,'Fig1_encoding',f'{len(p)} listeners. Diamonds and bands show means and 95% bootstrap intervals. Coverage is averaged across folds.\n'
         'M1 vs zero, M2–M5 vs M1. Holm correction. * P < .05, ** P < .01, *** P < .001. Filter marks use a joint maximum test.')


def gains(ax,test,keys,labels):
    ax.axvline(0,c=GRAY,lw=.65)
    for j,k in enumerate(keys):
        s = test.loc[k]
        col = VIOLET if k.startswith('C') else BLUE
        ax.plot([100*s.lo,100*s.hi],[j,j],color=col,lw=1.6)
        ax.scatter(100*s['mean'],j,c=col,s=17)
        ax.text(1.02,j,stars(s.p_adj),transform=ax.get_yaxis_transform(),va='center')
    ax.set(yticks=np.arange(len(labels)),yticklabels=labels,
           xlabel='ΔR² (percentage points)',ylim=(len(keys)-.45,-.55))


def network_panels(fig,grid,letters,models,key):
    a = panel(fig,grid[2,0],letters[0],'Speech encoders')
    b = panel(fig,grid[2,1],letters[1],'Depth comparisons')
    if models is None:
        empty(a,'Awaiting layer scores')
        empty(b,'Awaiting depth tests')
        return
    plots,tests = models
    a.axhline(0,lw=.65,c=GRAY)
    for k,net in enumerate(['HuBERT','wav2vec2']):
        q = plots[(plots.context=='past')&(plots.effect==key)&(plots.network==net)]
        a.plot(q.layer,100*q['mean'],c=colors[k],marker='o',ms=2.7,label=net)
        a.fill_between(q.layer,100*q.lo,100*q.hi,color=colors[k],alpha=.16,lw=0)
    a.set(xticks=[1,4,8,12],xlim=(.7,12.3),xlabel='Transformer layer',ylabel='ΔR² (percentage points)')
    a.yaxis.get_major_formatter().set_useOffset(False)
    a.legend(ncol=2,loc='upper center')
    lo,hi = a.get_ylim()
    a.set_ylim(lo,hi+.26*(hi-lo))
    b.axis('off')
    b.set(xlim=(0,1),ylim=(0,1))
    for k,label in enumerate(['HuBERT','wav2vec2','Paired Δ']):
        b.text(.01,.64-.21*k,label,color=colors[k],fontsize=7)
    for block in range(3):
        x = .375+.245*block
        b.text(x,.86,['1–4','5–8','9–12'][block],ha='center',weight='bold')
        for k,net in enumerate(['HuBERT','wav2vec2','difference']):
            r = tests[(tests.context=='past')&(tests.effect==key)&(tests.block==block)&(tests.network==net)].iloc[0]
            b.text(x,.64-.21*k,f"{100*r['mean']:+.2g} {stars(r.p_max)}",ha='center',color=colors[k],fontsize=6.4)
    b.axhline(.795,lw=.55,c=GRAY)
    b.text(.01,.02,'Paired Δ = HuBERT − wav2vec2',fontsize=6.5)


DEPTH_NOTE = ('Network intervals use eight story families. Exploratory depth tests use max correction over 18 contrasts.\n'
              'Intervals show 95% bootstrap limits. * P < .05, ** P < .01, *** P < .001. ns, non-significant.')


def fig2(p,test,curves,models):
    fig = plt.figure(figsize=(7.2,7.25))
    grid = fig.add_gridspec(3,2,left=.115,right=.96,bottom=.146,top=.945,hspace=.68,wspace=.5)
    a = panel(fig,grid[0,0],'a','Which operation comes first?')
    a.axis('off')
    for j,(label,s,v) in enumerate([('G','Pool changes, then keep a rise','[+4 − 3]₊ = 1'),
                                   ('L','Keep rises, then pool','[+4]₊ + [−3]₊ = 4')]):
        a.text(.015,.78-.46*j,label,color=colors[j],weight='bold',fontsize=13)
        a.text(.14,.81-.46*j,s,fontsize=7.6)
        a.text(.14,.625-.46*j,v,color=colors[j],fontsize=9)
    b = panel(fig,grid[0,1],'b','Two constrained models')
    paired(b,p[['G','L']],['B + G','B + L'],test.loc['L-G','p_adj'],'Test R²')
    c = panel(fig,grid[1,0],'c','Prediction gains')
    gains(c,test,['L-G','L-G extra','G-B','L-B','free-L'],['R²(L) − R²(G)','Extended','G vs B','L vs B','Free − L'])
    d = panel(fig,grid[1,1],'d','Separate temporal filters')
    wave(d,curves,['G','L'])
    network_panels(fig,grid,'ef',models,'L-G')
    save(fig,'Fig2_G_vs_L',f'{len(p)} listeners. Positive ΔR² favors within-band rises. B denotes shared controls. Free uses 32 rise filters.\n'
         'R²(B + L) − R²(B + G) is primary. Other scalar contrasts use Holm correction. Lag marks use a maximum test across filters.\n'
         'Network ΔR² is in percentage points. '+DEPTH_NOTE)


def fig3(p,test,curves,models):
    fig = plt.figure(figsize=(7.2,8.9))
    grid = fig.add_gridspec(4,2,left=.115,right=.96,bottom=.123,top=.953,hspace=.72,wspace=.5,
                           height_ratios=[1,1,1,.7])
    a = panel(fig,grid[0,0],'a','Rises hidden by pooling')
    a.axis('off')
    a.text(.015,.81,'C = L − G',fontsize=11,weight='bold',color=VIOLET)
    a.text(.015,.6,'A rise in one band can coincide with a fall\nin another. C measures the offset portion.',fontsize=7.2)
    z = np.load(CACHE/'szdt3.npz')
    a.text(.015,.33,'Two méi–yǒu transitions in szdt3',fontsize=7.2,weight='bold')
    for j,(i,t) in enumerate([(628,12.51),(3700,73.95)]):
        a.text(.015+j*.5,.066,f"{t:.2f} s\nC = {z['C'][i]:.3f}",fontsize=7.4,color=VIOLET)
    b = panel(fig,grid[0,1],'b','Does adding C improve prediction?')
    gains(b,test,['C gain','C extra'],['C | G','C | G⁺'])
    c = panel(fig,grid[1,0],'c','Response to C in the joint fit')
    wave(c,curves,['C'])
    d = panel(fig,grid[1,1],'d','Matched phone transitions')
    paired(d,p[['low','high']],['Low C','High C'],test.loc['event','p_adj'],'Error gain (×100)',100)
    network_panels(fig,grid,'ef',models,'C gain')
    for j,(title,caption) in enumerate([('Decoding C','Neural-only reconstruction of C\nTest R² vs shifted null'),
                            ('Conditional decoding','Acoustics + neural data vs acoustics alone\nIncremental test R² for C')]):
        ax = panel(fig,grid[3,j],'gh'[j],title)
        empty(ax,caption+'\nPending decoding results')
    save(fig,'Fig3_C_followup',f'{len(p)} listeners. C | G is the gain from adding C to B + G. ⁺ Extended controls. Neural scalar tests use Holm correction.\n'
         'Lag marks use a maximum test. Error gain is MSE(G) − MSE(L) divided by held-out HFA variance.\n'
         'Network effects show incremental C gain in percentage points. '+DEPTH_NOTE)


def spatial_figure(spatial,within,key,title,filename):
    eligible = within[(within.effect==key)&within.q.notna()].sort_values(['n','roi'],ascending=[False,True])
    fig = plt.figure(figsize=(7.3,max(4.2,1.7+.25*len(eligible))))
    grid = fig.add_gridspec(1,2,left=.095,right=.91,bottom=.24,top=.85,wspace=.78,width_ratios=[1,1.05])
    a = panel(fig,grid[0,0],'a','Bipolar midpoints')
    a.scatter(spatial.mni_x,spatial.mni_y,s=5,c='#B5BEC8',alpha=.45,edgecolors='none',label='Eligible')
    used = spatial[spatial.folds>0]
    a.scatter(used.mni_x,used.mni_y,s=7,c=BLUE,alpha=.6,edgecolors='none',label='Analyzed')
    sig = used[used.roi.isin(eligible.loc[eligible.q<.05,'roi'])]
    a.scatter(sig.mni_x,sig.mni_y,s=17,edgecolors=TEAL,facecolors='none',lw=.85,label='Region q < .05')
    a.set_aspect('equal',adjustable='box')
    a.set(xlabel='MNI x (mm)',ylabel='MNI y (mm)')
    a.legend(loc='upper center',bbox_to_anchor=(.5,-.21),ncol=3,fontsize=5.9,handletextpad=.15,columnspacing=.4)
    b = panel(fig,grid[0,1],'b',title)
    if eligible.empty:
        empty(b,f'No region with ≥{MIN_REGION_N} eligible listeners')
    else:
        b.axvline(0,c=GRAY,lw=.65)
        for i,r in enumerate(eligible.itertuples()):
            color = VIOLET if key=='C gain' else TEAL if r.q<.05 else BLUE
            b.plot([100*r.lo,100*r.hi],[i,i],c=color,alpha=.78)
            b.scatter(100*r.mean,i,s=17,c=color,edgecolors='white',lw=.3,zorder=3)
            b.text(1.035,i,stars(r.q),ha='left',va='center',transform=b.get_yaxis_transform())
        b.set(yticks=range(len(eligible)),yticklabels=[f"{r.roi.replace('_',' ')}  ({r.n})" for r in eligible.itertuples()],
              ylim=(len(eligible)-.4,-.6),xlabel='Test R² (%)' if key=='M1' else 'ΔR² (percentage points)')
        b.tick_params(axis='y',labelsize=6.7,length=0)
    save(fig,filename,'AAL3 regions pool hemispheres. Numbers in parentheses count listeners with at least four usable families.\n'
         '95% bootstrap intervals. * q < .05, ** q < .01, *** q < .001 across regional tests. Rings mark regional significance only.')



def regional_details(within,between,rt,key,title,filename):
    """Show regional time courses and paired tests in separate files by question."""
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('cool_effect',['#645493','#F8FAFB','#25796F'])
    areas = within[(within.effect==key)&within.q.notna()].sort_values(['n','roi'],ascending=[False,True])
    names = list(areas.roi)
    n = len(names)
    labels = [v.replace('_',' ') for v in names]
    features = {'M1':['E'],'L-G':['G','L'],'C gain':['C']}[key]
    group = between[(between.effect==key)&between.q.notna()]
    height = max(1.15,.17*n)
    fig = plt.figure(figsize=(7.2,len(features)*(height+1.1)+7.0))
    grid = fig.add_gridspec(len(features)+1,1,left=.24,right=.955,bottom=.15,top=.95,
                            hspace=.45,height_ratios=[height]*len(features)+[4.2])
    for j,feature in enumerate(features):
        ax = panel(fig,grid[j,0],'ab'[j],f'{feature} response by region')
        if not n:
            empty(ax,'Insufficient regional coverage')
            continue
        d = rt[rt.feature==feature]
        v = d.pivot(index='roi',columns='ms',values='mean').loc[names].to_numpy()
        q = d.pivot(index='roi',columns='ms',values='p_corrected').loc[names].to_numpy()
        limit = max(np.abs(v).max(),1e-8)
        im = ax.imshow(v,cmap=cmap,vmin=-limit,vmax=limit,aspect='auto')
        y,x = np.where(q<.05)
        ax.scatter(x,y,s=8,facecolor=INK,edgecolor='white',linewidth=.35)
        ax.set(yticks=range(n),yticklabels=labels,xticks=range(0,21,5),
               xticklabels=range(0,401,100),xlabel='Lag (ms)')
        ax.tick_params(axis='y',labelsize=6.4)
        fig.colorbar(im,ax=ax,pad=.03,aspect=15).set_label('HFA SD per unit')
    ax = panel(fig,grid[-1,0],'bc'[len(features)-1],title+'   /   paired regional differences')
    if group.empty:
        empty(ax,'Insufficient shared listener coverage for paired regional tests')
    else:
        m = np.full((n,n),np.nan)
        sig = np.zeros((n,n),bool)
        for r in group.itertuples():
            i,j = names.index(r.first),names.index(r.second)
            m[i,j],m[j,i] = 100*r.mean,-100*r.mean
            sig[i,j]=sig[j,i]=r.q<.05
        ax.set_facecolor('#DFE5EB')
        limit = max(np.nanmax(abs(m)),1e-8)
        im = ax.imshow(m,cmap=cmap,vmin=-limit,vmax=limit,aspect='equal')
        y,x = np.where(sig)
        ax.scatter(x,y,marker='*',s=24,c=INK,edgecolors='white',linewidth=.3)
        ax.set(xticks=range(n),yticks=range(n),xticklabels=labels,yticklabels=labels)
        ax.tick_params(axis='x',labelrotation=90,labelsize=6.3)
        ax.tick_params(axis='y',labelsize=6.3)
        fig.colorbar(im,ax=ax,pad=.045,shrink=.8).set_label('Row − column (percentage points)')
    save(fig,filename,'Dots mark lag effects corrected over filters, lags and regions. Stars mark paired regional differences at q < .05.\n'
         'Gray cells are untested. Each comparison uses the same listeners and shared held-out families across both regions.')


def main():
    p,test,counts,curves,spatial,(within,between,rt) = neural()
    parser = argparse.ArgumentParser()
    parser.add_argument('--models',action='store_true')
    status = OUT/'probe.status'
    ready = status.exists() and status.read_text().strip()=='COMPLETE'
    models = networks() if parser.parse_args().models or ready else None
    fig1(p,test,counts,curves)
    fig2(p,test,curves,models)
    fig3(p,test,curves,models)
    for key,title,name in [('M1','Envelope encoding','FigS1_regions_E'),
                           ('L-G','L versus G','FigS2_regions_G_vs_L'),
                           ('C gain','Additional C information','FigS3_regions_C')]:
        spatial_figure(spatial,within,key,title,name)
        regional_details(within,between,rt,key,title,name+'_details')
    print('Group results:',OUT,flush=True)


if __name__=='__main__':
    main()
