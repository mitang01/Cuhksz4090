"""Rebuild figures and all inferential tables from pair and family scores."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.io.wavfile import read
from scipy.signal import stft
from trf import OUT,RAW,LAYERS
import stats_tables as stats

BLUE,ORANGE,INK,GRAY,RULE = '#176987','#c24d20','#152c42','#455f71','#dce5ea'
PURPLE = '#6b5198'
DIVERGE = LinearSegmentedColormap.from_list('preference',[BLUE,'#f8f9f9',ORANGE])
KEY = 'Two-sided, unadjusted    † p < .10 (exploratory)    * p < .05    ** p < .01    *** p < .001'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'text.color':INK,
    'axes.labelcolor':GRAY,'xtick.color':GRAY,'ytick.color':GRAY,'axes.edgecolor':RULE,
    'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,
    'axes.spines.bottom':False,'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0,
    'axes.titleweight':'bold','axes.titlesize':11,'axes.titlepad':12,'pdf.fonttype':42})


def mark(p):
    if not np.isfinite(p):
        return '–'
    return '***' if p<.001 else '**' if p<.01 else '*' if p<.05 else '†' if p<.1 else ''


def ptext(p):
    return 'untested' if not np.isfinite(p) else ('p < .001' if p<.001 else f'p = {p:.3g}')


def save(fig,dest,name,lines):
    for j,line in enumerate(lines[::-1]):
        fig.text(.057,(.20+.165*j)/fig.get_figheight(),line,fontsize=8,color=GRAY)
    fig.savefig(dest/(name+'.pdf'),bbox_inches='tight',pad_inches=.16)
    fig.savefig(dest/(name+'.png'),bbox_inches='tight',pad_inches=.16,dpi=360)
    plt.close(fig)


def heading(fig,title,subtitle):
    h = fig.get_figheight()
    fig.text(.057,1-.30/h,title,fontsize=16,weight='bold')
    fig.text(.057,1-.54/h,subtitle,fontsize=9.2,color=GRAY)


def title(ax,text,axis='y'):
    ax.set_title(text,loc='left')
    if axis:
        ax.grid(axis=axis,color=RULE,lw=.65)


def rain(ax,i,v,color,sideways=False,pvalues=None):
    """Half violin, median/IQR with 1.5 IQR whiskers and every observation."""
    v = np.asarray(v,float)
    def xy(x,y):
        return (y,x) if sideways else (x,y)
    def line(x,y,**kw):
        ax.plot(*xy(x,y),**kw)
    if len(v)>1 and np.ptp(v)>1.e-14:
        width = .75*v.std(ddof=1)*len(v)**(-.2)
        grid = np.linspace(v.min()-2.35*width,v.max()+2.35*width,220)
        density = np.exp(-.5*((grid[:,None]-v)/width)**2).mean(1)
        fill = ax.fill_betweenx if not sideways else ax.fill_between
        fill(grid,i+.082,i+.082+.305*density/density.max(),
             facecolor=color,edgecolor=color,alpha=.82,lw=.7)
    q1,med,q3 = np.percentile(v,[25,50,75])
    half = 1.5*(q3-q1)
    lo,hi = v[v>=q1-half].min(),v[v<=q3+half].max()
    line([i,i],[lo,hi],color=INK,lw=.8,zorder=3)
    ax.fill(*xy([i-.051,i+.051,i+.051,i-.051],[q1,q1,q3,q3]),
            fc='white',ec=INK,lw=.85,zorder=4)
    line([i-.063,i+.063],[med,med],color=INK,lw=1.5,zorder=5)
    # Spread neighboring points across the available strip in rank order.
    offsets = .112+.25*((np.argsort(np.argsort(v))*.618+i*.29) % 1)
    sig = np.zeros(len(v),bool) if pvalues is None else np.asarray(pvalues)<.05
    ax.scatter(*xy(i-offsets,v),s=14 if sideways else 19,facecolors=color,alpha=.86,
               edgecolors=np.where(sig,INK,'white'),linewidths=np.where(sig,1.2,.35),zorder=6)


def audio(a,b):
    sr,w = read(RAW/'stimuli_wav/story01.wav')
    if sr!=44100 or w.ndim!=1 or w.dtype!=np.int16:
        raise ValueError('Use the original story01 mono 44.1 kHz PCM16 WAV')
    edges = [80,180,350,600,1000,1600,2500,4000,8000]
    f,_,z = stft(w.astype('f4')/32768,fs=sr,window='hann',nperseg=1764,noverlap=1323,nfft=2048)
    amp = np.array([np.sqrt((abs(z[(f>=l)&(f<r)])**2).sum(0))
                    for l,r in zip(edges,edges[1:])],float).T
    amp /= np.percentile(amp.sum(1),95)
    title(a,'A    Overall amplitude')
    a.axvspan(-20,20,fc='#eaf0f3')
    title(b,'B    Change within each band','x')
    b.axvline(0,c=GRAY,lw=.8)
    example = []
    for j,(i,c) in enumerate([(3921,BLUE),(9078,ORANGE)]):
        t = np.arange(-6,7)
        v = amp[i+t].sum(1)
        delta = amp[i+2]-amp[i-2]
        example.append(dict(boundary_s=i/100,net=delta.sum(),rises=delta.clip(0).sum()))
        a.plot(t*10,v,c=c,ls='--' if j else '-',lw=2.4,label=f'{i/100:.2f} s')
        a.scatter([-20,20],v[[4,8]],c=c,zorder=4,s=26)
        b.barh(np.arange(8)+(.2 if j==0 else -.2),delta,.33,color=c)
    a.legend(frameon=False,fontsize=8,loc='lower center')
    a.set(xlabel='Time from phone boundary (ms)',ylabel='Summed amplitude',xlim=(-60,60),
          ylim=(0,max(1.08,a.get_ylim()[1])),xticks=np.arange(-60,61,20))
    b.set_yticks(range(8),[f'{l}–{r}' for l,r in zip(edges,edges[1:])])
    b.set(xlabel='Amplitude change from −20 to +20 ms',ylabel='Band (Hz)')
    pd.DataFrame(example).to_csv(OUT/'illustration.csv',index=False)


def wave(ax,t,keys,labels,colors):
    ax.axhline(0,c=GRAY,lw=.65)
    for j,(k,label,c) in enumerate(zip(keys,labels,colors)):
        v = t[t.feature==k].sort_values('ms')
        ax.fill_between(v.ms,v.lo,v.hi,color=c,alpha=.16,lw=0)
        ax.plot(v.ms,v['mean'],c=c,lw=1.9,label=label,ls='--' if j else '-')
        for ok,size,alpha in [(v.p<.05,34,1.),((v.p>=.05)&(v.p<.1),14,.56)]:
            sig = v.ms[ok]
            ax.scatter(sig,[.036+.047*j]*len(sig),c=c,s=size,alpha=alpha,marker='_',
                       transform=ax.get_xaxis_transform(),clip_on=False)
    ax.margins(y=.26)
    ax.set(xlim=(0,400),xlabel='Lag (ms)',ylabel='Standardized TRF weight',xticks=range(0,401,80))
    if len(keys)>1:
        ax.legend(frameon=False,ncol=2,loc='upper right',fontsize=8)


def distribution(ax,vals,tests,keys,labels,colors,ylabel):
    ax.axhline(0,color=GRAY,lw=.7)
    for j,(k,c) in enumerate(zip(keys,colors)):
        rain(ax,j,100*vals[k],c)
        p = tests.loc[k,'p']
        ax.text(j,.965,mark(p) or 'ns',ha='center',va='top',color=INK,fontsize=9,
                weight='bold',transform=ax.get_xaxis_transform())
    lo,hi = ax.get_ylim()
    ax.set(ylim=(lo,hi+.19*(hi-lo)),xticks=range(len(keys)),xticklabels=labels,
           xlim=(-.55,len(keys)-.45),ylabel=ylabel)


def fig1(dest,people,note):
    fig = plt.figure(figsize=(10.1,10.4))
    g = fig.add_gridspec(3,2,left=.104,right=.96,bottom=.123,top=.89,hspace=.67,wspace=.42)
    heading(fig,'Envelope tracking across stories',note+'     /     Story 01 example     /     Two pronunciations of tā')
    audio(fig.add_subplot(g[0,0]),fig.add_subplot(g[0,1]))
    c = fig.add_subplot(g[1,0])
    title(c,'C    Envelope decoding',None)
    c.set(xticks=[],yticks=[],facecolor='#f2f6f8')
    c.text(.5,.59,'Awaiting decoding results',transform=c.transAxes,ha='center',weight='bold',fontsize=11)
    c.text(.5,.38,'Neural reconstruction of E\nHeld-out R² compared with shifted labels',
           ha='center',transform=c.transAxes,color=GRAY,linespacing=1.5)
    d = fig.add_subplot(g[1,1])
    title(d,'D    Envelope response in M2')
    wave(d,pd.read_csv(dest/'filters.csv'),['E'],['E'],[BLUE])
    tests = pd.read_csv(dest/'group_tests.csv').set_index('effect')
    e = fig.add_subplot(g[2,0])
    title(e,'E    Prediction on held-out stories')
    distribution(e,people,tests,['M1','M2','M3','M4'],
                 ['M1\nMel','M2\nMel + E','M3\nM2 + G','M4\nM2 + L'],
                 [GRAY,PURPLE,BLUE,ORANGE],'Test R² (%)')
    f = fig.add_subplot(g[2,1])
    title(f,'F    Incremental prediction')
    distribution(f,people,tests,['E','G','L'],['E\nM2 − M1','G\nM3 − M2','L\nM4 − M2'],
                 [PURPLE,BLUE,ORANGE],'ΔR² (percentage points)')
    save(fig,dest,'Fig1_encoding',[
        'A–B illustrate the same transition with eight frequency bands, scaled to the clip’s 95th percentile. Fits use 32 log-Mel bands.',
        'D shows the mean and pointwise 95% bootstrap interval. Long ticks mark p < .05 and short ticks mark .05 ≤ p < .10.',
        'E–F show listeners, medians and quartiles. Tests compare each score or gain with zero. E is log RMS, G global rise, L summed band rises.',
        KEY+'    ns p ≥ .10'])


def layer_plot(ax,df):
    d = df.sort_values('layer')
    x,lo,hi = (d[k].to_numpy()*100 for k in ['mean','lo','hi'])
    colors = [ORANGE if v>0 else BLUE if v<0 else GRAY for v in x]
    y = d.layer.to_numpy()
    ax.axvline(0,c=GRAY,lw=.8)
    ax.barh(y,x,height=.6,color=colors,alpha=.88)
    ax.hlines(y,lo,hi,lw=.95,color=INK)
    ax.vlines(np.r_[lo,hi],np.tile(y,2)-.10,np.tile(y,2)+.10,lw=.9,color=INK)
    for j in [4.5,8.5]:
        ax.axhline(j,c=RULE,lw=.8)
    for layer,p in zip(y,d.p):
        ax.text(1.018,layer,mark(p),transform=ax.get_yaxis_transform(),va='center',fontsize=9)
    ax.set(yticks=y,ylim=(12.7,.3),ylabel='Transformer layer',xlabel='← G       ΔR² (percentage points)       L →')
    ax.ticklabel_format(axis='x',style='plain',useOffset=False)


def fig2(dest,people,note):
    fig = plt.figure(figsize=(10.1,13.5))
    gs = fig.add_gridspec(4,2,left=.108,right=.94,top=.918,bottom=.095,
                          height_ratios=[1,1.50,1,.96],wspace=.39,hspace=.61)
    test = pd.read_csv(dest/'group_tests.csv').set_index('effect').loc['L-G']
    heading(fig,'Global or within-band amplitude rises?',
            note+f"     /     Neural M4 − M3    {100*test['mean']:+.4g} percentage points,  "+ptext(test.p))
    curves = pd.read_csv(dest/'filters.csv')
    a,b = [fig.add_subplot(gs[0,j]) for j in range(2)]
    title(a,'A    Neural response to rises')
    wave(a,curves,['G','L'],['G in M3','L in M4'],[BLUE,ORANGE])
    title(b,'B    Paired difference in weights')
    wave(b,curves,['L-G'],['L − G'],[PURPLE])
    b.set_ylabel('Standardized L − G weight')
    layers = pd.read_csv(OUT/'layer_summary.csv').query("effect=='L-G'")
    depths = pd.read_csv(OUT/'depth_tests.csv').query("effect=='L-G'")
    scores = pd.read_csv(OUT/'layer_scores.csv')
    for j,name in enumerate(LAYERS):
        ax = fig.add_subplot(gs[1,j])
        title(ax,('C' if j==0 else 'D')+'    '+name+' by layer','x')
        layer_plot(ax,layers[layers.network==name])
        ax = fig.add_subplot(gs[2,j])
        title(ax,('E' if j==0 else 'F')+'    '+name+' by depth')
        sub = scores[scores.network==name]
        values = sub.groupby(['family',(sub.layer-1)//4+1])['L-G'].mean().unstack()
        tests = depths[depths.network==name].set_index('block')
        colors = [ORANGE if values[k].mean()>0 else BLUE for k in values]
        distribution(ax,values,tests,[1,2,3],['Layers 1–4','Layers 5–8','Layers 9–12'],
                     colors,'M4 − M3 (percentage points)')
    ax = fig.add_subplot(gs[3,:])
    title(ax,'G    Difference in L preference by depth   ·   HuBERT minus wav2vec2')
    averages = scores.groupby(['family',(scores.layer-1)//4+1,'network'])['L-G'].mean().unstack()
    delta = (averages.HuBERT-averages.wav2vec2).unstack()
    distribution(ax,delta,depths[depths.network=='difference'].set_index('block'),
                 [1,2,3],['Layers 1–4','Layers 5–8','Layers 9–12'],[PURPLE]*3,
                 'Paired Δ (percentage points)')
    save(fig,dest,'Fig2_G_vs_L',[
       'A–B show standardized TRFs and pointwise 95% intervals. Long ticks mark p < .05 and short ticks mark .05 ≤ p < .10.',
       'C–F predict speech-network activations. Blue favors G and orange favors L by mean held-out ΔR². The two layer axes scale independently.',
       'Whiskers show 95% bootstrap intervals over eight families. E–G show family values, medians and quartiles over four-layer averages.',
       KEY+'    ns p ≥ .10'])


def symmetric(v):
    v = np.abs(np.asarray(v,float))
    return max(v[np.isfinite(v)].max(initial=0),1.e-12)


def region_rain(a,points,table,order,k):
    title(a,{'E':'Envelope gain','G':'Global rise gain','L':'Within-band gain','L-G':'L − G preference'}[k],'x')
    a.axvline(0,color=GRAY,lw=.7)
    rows = table[table.effect==k].set_index('roi')
    for j,r in enumerate(order):
        v = points[(points.effect==k)&(points.roi==r)]
        color = ORANGE if rows.loc[r,'mean']>=0 else BLUE
        rain(a,j,v['mean']*100,color,True,v.p)
        p = rows.loc[r,'p']
        a.text(1.012,j,mark(p) if np.isfinite(p) else '–',transform=a.get_yaxis_transform(),
               va='center',ha='left',fontsize=8)
    labels = [f"{r}   {int(rows.loc[r,'n'])}/{int(rows.loc[r,'pairs'])}" for r in order]
    a.set_yticks(range(len(order)),labels,fontsize=7.8)
    a.set(ylim=(len(order)-.5,-.5),xlabel='Test ΔR² (percentage points)')
    a.grid(axis='y',color='#edf1f3',lw=.55)


def heat(a,curves,order,k):
    v = curves[curves.feature==k]
    m,p = [v.pivot(index='roi',columns='ms',values=item).reindex(order).to_numpy() for item in ['mean','p']]
    bound = symmetric(m)
    im = a.imshow(m,aspect='auto',cmap=DIVERGE,vmin=-bound,vmax=bound,interpolation='nearest')
    for ok,symbol in [(p<.05,'*'),((p>=.05)&(p<.1),'†')]:
        for y,x in zip(*np.where(ok)):
            a.text(x,y,symbol,ha='center',va='center',fontsize=8,
                   color='white' if abs(m[y,x])>.58*bound else INK)
    a.set(yticks=[],xticks=range(0,21,4),xticklabels=range(0,401,80),xlabel='Lag (ms)')
    title(a,'Standardized TRF  ·  '+k.replace('-',' − '),None)
    return im


def region_page(dest,note,k,name,order,table,pts,curves):
    caption = 'Envelope gain across regions' if k=='E' else 'Within-band versus global rises across regions'
    h = 5.98+len(order)*.30
    fig = plt.figure(figsize=(11.3,h))
    heading(fig,caption,note+'     /     '+('M2 − M1' if k=='E' else 'M4 − M3')+'     /     Bipolar midpoints in MNI space')
    grid = fig.add_gridspec(2,2,left=.218,right=.958,top=1-1.05/h,bottom=1.37/h,
                            wspace=.22,hspace=1.6/(h-3.25),height_ratios=[2.2,h-5.3])
    sub = pts[pts.effect==k].sort_values('p',ascending=False,na_position='first')
    vmax = symmetric(sub['mean']*100)
    for j,(x,y,label) in enumerate([('x','y','Axial'),('y','z','Sagittal')]):
        a = fig.add_subplot(grid[0,j])
        title(a,label,None)
        a.axhline(0,c=RULE,lw=.7)
        a.axvline(0,c=RULE,lw=.7)
        im = a.scatter(sub['mni_'+x],sub['mni_'+y],c=sub['mean']*100,cmap=DIVERGE,
                       vmin=-vmax,vmax=vmax,s=28,lw=np.where(sub.p<.05,1.25,.35),
                       edgecolors=np.where(sub.p<.05,INK,'#8599a8'))
        a.set_aspect('equal',adjustable='datalim')
        a.set(xlabel=x+' (mm)',ylabel=y+' (mm)')
    axis = fig.add_axes([.059,1-2.53/h,.112,.104/h])
    fig.colorbar(im,cax=axis,orientation='horizontal',ticks=[-vmax,0,vmax],format='%.2g')
    axis.set_title('ΔR²  (pp)',fontsize=9)
    region_rain(fig.add_subplot(grid[1,0]),pts,table,order,k)
    im = heat(fig.add_subplot(grid[1,1]),curves,order,k)
    axis = fig.add_axes([.059,1-3.34/h,.112,.104/h])
    fig.colorbar(im,cax=axis,orientation='horizontal',ticks=[-im.norm.vmax,0,im.norm.vmax],format='%.2g')
    axis.set_title('TRF weight',fontsize=9)
    save(fig,dest,name,[
        'Rows give listeners / bipolar pairs. Rainclouds show pairs. Right-edge marks test listener means within a region. A dash indicates one listener.',
        'Dark outlines flag exploratory pair p < .05 across held-out families. Training folds overlap. These flags have no population interpretation.',
        'Heatmap marks show pointwise listener tests (* p < .05, † .05 ≤ p < .10). Blue indicates negative and orange positive estimates.',
        KEY+'    Empty space indicates p ≥ .10.'])


def matrix(dest,note,k,name,order):
    tab = pd.read_csv(dest/'between_regions.csv')
    n = len(order)
    value = np.full((n,n),np.nan)
    annotations = {}
    for row in tab[tab.effect==k].itertuples():
        if row.n==0:
            continue
        i,j = order.index(row.first),order.index(row.second)
        value[i,j],value[j,i] = row.mean*100,-row.mean*100
        for key in [(i,j),(j,i)]:
            annotations[key] = str(row.n)+(mark(row.p) if row.n>1 else '')
    bound = symmetric(value)
    width = max(9.2,n*.292+3.55)
    fig = plt.figure(figsize=(width,width+.32))
    label = 'envelope gain' if k=='E' else 'L − G preference'
    heading(fig,'Direct regional differences in '+label,note+'     /     Row minus column     /     Matched listener and story family')
    a = fig.add_axes([2.22/width,2.65/(width+.32),(width-3.57)/width,(width-3.57)/(width+.32)])
    a.set_facecolor('#e8eef2')
    im = a.imshow(value,interpolation='none',cmap=DIVERGE,vmin=-bound,vmax=bound)
    a.set_xticks(range(n),order,rotation=90,fontsize=7.7)
    a.set_yticks(range(n),order,fontsize=7.7)
    a.set_xticks(np.arange(-.5,n),minor=True)
    a.set_yticks(np.arange(-.5,n),minor=True)
    a.set_axisbelow(False)
    a.grid(which='minor',color='white',lw=.65)
    a.tick_params(which='minor',length=0)
    for (i,j),s in annotations.items():
        a.text(j,i,s,ha='center',va='center',fontsize=7.2,weight='bold' if len(s)>1 else 'normal',
               color='white' if abs(value[i,j])>.59*bound else INK)
    axis = fig.add_axes([1-1.09/width,3.45/(width+.32),.11/width,(width-5.1)/(width+.32)])
    fig.colorbar(im,cax=axis,label='Difference in ΔR² (percentage points)')
    save(fig,dest,name,[
        'Numbers count shared listeners. A single listener is descriptive. Gray cells have no shared observation or compare a region with itself.',
        'Orange indicates a larger effect in the row region. Blue indicates a larger effect in the column region. Both triangles show the same comparisons.',
        KEY])


def region_figures(dest,note):
    table = pd.read_csv(dest/'region_tests.csv')
    pts = pd.read_csv(dest/'electrodes.csv')
    curves = pd.read_csv(dest/'region_filters.csv')
    order = table[(table.effect=='E')&(table.n>0)].sort_values(
        ['n','pairs','roi'],ascending=[False,False,True]).roi.tolist()
    for k,name in [('E','FigS1_regions_E'),('L-G','FigS2_regions_G_vs_L')]:
        region_page(dest,note,k,name,order,table,pts,curves)
        matrix(dest,note,k,name+'_details',order)
    h = 2.38+max(3,len(order)*.30)
    fig = plt.figure(figsize=(11.7,h))
    heading(fig,'How much does each rise feature add?',note+'     /     Same held-out observations for both gains')
    grid = fig.add_gridspec(1,2,left=.21,right=.96,top=1-1.12/h,bottom=1.16/h,wspace=.66)
    axes = [fig.add_subplot(grid[0,j]) for j in range(2)]
    for j,k in enumerate(('G','L')):
        region_rain(axes[j],pts,table,order,k)
    left,right = np.array([a.get_xlim() for a in axes]).T
    for a in axes:
        a.set_xlim(left.min(),right.max())
    save(fig,dest,'FigS2_gains',[
        'Global gain is M3 − M2. Within-band gain is M4 − M2. Counts give listeners / pairs. Right-edge marks test listener means. A dash means untested.',
        'Pair distributions are descriptive. Dark outlines flag p < .05 across overlapping folds. Blue and orange indicate negative and positive listener means.',
        KEY])


def main():
    stats.networks()
    for dest,people,excluded in stats.neural():
        note = f'{len(people)} listeners'
        if excluded:
            note += '   ·   Sensitivity excluding '+excluded
        print('Drawing',note,flush=True)
        fig1(dest,people,note)
        fig2(dest,people,note)
        region_figures(dest,note)


if __name__=='__main__':
    main()
