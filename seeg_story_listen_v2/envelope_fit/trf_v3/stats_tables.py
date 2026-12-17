"""Group estimates and exploratory, two-sided tests. All effects are signed."""
from functools import lru_cache
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from trf import OUT,SEED,LAGS,LAYERS,NAMES,EFFECTS

MS = [str(t*20) for t in LAGS]
FEATURES = list(EFFECTS)


@lru_cache(maxsize=18)
def signs(n):
    # Symmetry makes half the patterns sufficient for a two-sided test.
    a = np.arange(2**(n-1))[:,None]
    return 1.-2.*((a >> np.arange(n)) & 1)


def describe(x,interval=True):
    """One value per independent unit. No p value for a single unit."""
    x = np.asarray(x,dtype=float)
    n = len(x)
    r = dict(n=n,mean=x.mean() if n else np.nan,p=np.nan)
    if interval:
        r.update(lo=np.nan,hi=np.nan)
    if not np.isfinite(x).all():
        raise ValueError('Non-finite score')
    if n>=2:
        scale = max(abs(x).max(),1.e-30)
        u = x/scale
        r['p'] = np.mean(abs(signs(n)@u)>=abs(u.sum())-1.e-12)
        if interval:
            b = np.random.default_rng(SEED).choice(x,(10000,n)).mean(1)
            r['lo'],r['hi'] = np.percentile(b,[2.5,97.5])
    return r


def fdr(d):
    d = d.copy()
    d['q'] = np.nan
    ok = d.p.notna()
    if ok.any():
        d.loc[ok,'q'] = false_discovery_control(d.loc[ok,'p'].to_numpy(),method='bh')
    return d


def filters(t):
    # Each listener has the same weight. The difference uses paired standardized slopes.
    f = t.groupby(['subject','family','feature'])[MS].mean().groupby(level=[0,2]).mean()
    waves = {k:f.xs(k,level=1) for k in ('E','G','L')}
    waves['L-G'] = waves['L']-waves['G']
    out = []
    for k,w in waves.items():
        for ms in MS:
            out.append(dict(feature=k,ms=int(ms),**describe(w[ms])))
    return pd.DataFrame(out)


def regional(d,t,pairs,dest):
    # Keep all represented areas. Individual pair tests summarize held-out families only.
    points = []
    for (sub,j),g in d.groupby(['subject','pair']):
        for k in FEATURES:
            points.append(dict(subject=sub,pair=j,effect=k,**describe(g[k],False)))
    pts = fdr(pd.DataFrame(points)).merge(pairs,on=['subject','pair'],validate='many_to_one')
    pts.rename(columns={'n':'families'}).to_csv(dest/'electrodes.csv',index=False)
    within,between,waves,series = [],[],[],{}
    for roi,candidates in pairs.groupby('roi'):
        x = d[d.roi==roi]
        fam = x.groupby(['subject','family'])[FEATURES].mean()
        listeners = fam.groupby(level=0).mean()
        for k in FEATURES:
            within.append(dict(roi=roi,effect=k,anatomical_n=candidates.subject.nunique(),
                               pairs=x[['subject','pair']].drop_duplicates().shape[0],
                               **describe(listeners[k])))
        if len(listeners):
            series[roi] = fam
            waves.append(filters(t[t.roi==roi]).assign(roi=roi))
    # Within each listener, compare the very same test families in both regions.
    for a,b in combinations(series,2):
        delta = (series[a]-series[b]).dropna()
        matched = delta.groupby(level=0).mean()
        for k in FEATURES:
            between.append(dict(first=a,second=b,effect=k,shared_folds=len(delta),
                                **describe(matched[k])))
    cols = ['first','second','effect','shared_folds','n','mean','p','lo','hi']
    fdr(pd.DataFrame(within)).to_csv(dest/'region_tests.csv',index=False)
    fdr(pd.DataFrame(between,columns=cols)).to_csv(dest/'between_regions.csv',index=False)
    fdr(pd.concat(waves,ignore_index=True)).to_csv(dest/'region_filters.csv',index=False)


def cohorts(cv):
    count = cv.groupby('subject').family.nunique()
    subjects = count[count>=4].index.tolist()
    if len(subjects)<2:
        raise ValueError('Fewer than two listeners have four scored families')
    yield OUT/'full', subjects, ''
    v = pd.read_csv(OUT/'v2_influence.csv')
    match = v.loc[v.old_figure_match==True,'subject'].tolist()
    if len(match)==1 and match[0] in subjects and len(subjects)>2:
        yield OUT/'sensitivity', [s for s in subjects if s!=match[0]], match[0]


def neural():
    cv = pd.read_csv(OUT/'pair_folds.csv')
    trf = pd.read_csv(OUT/'pair_filters.csv')
    pairs = pd.read_csv(OUT/'pairs_used.csv')
    metrics = NAMES+['E_only']
    metrics += ['r_'+k for k in metrics]
    metrics += ['offset_'+m for m in ['M1','M2','M3','M4','E_only']]
    for dest,subjects,excluded in cohorts(cv):
        dest.mkdir(exist_ok=True)
        d = cv[cv.subject.isin(subjects)]
        t = trf[trf.subject.isin(subjects)]
        family = d.groupby(['subject','family'])[metrics].mean()
        people = family.groupby(level=0).mean()
        family.to_csv(dest/'listener_families.csv')
        people.to_csv(dest/'listener_scores.csv')
        tests = [dict(effect=k,**describe(people[k])) for k in metrics if not k.startswith('offset_')]
        fdr(pd.DataFrame(tests)).to_csv(dest/'group_tests.csv',index=False)
        fdr(filters(t)).to_csv(dest/'filters.csv',index=False)
        regional(d,t,pairs[pairs.subject!=excluded],dest)
        yield dest,people,excluded


def networks():
    d = pd.read_csv(OUT/'layer_scores.csv')
    keys = ['network','family','layer']
    if (set(d.network)!=set(LAYERS) or set(d.layer)!=set(range(1,13)) or
        d.family.nunique()!=8 or len(d)!=192 or d.duplicated(keys).any() or
        not np.isfinite(d[NAMES]).all().all()):
        raise ValueError('Incomplete speech network scores')
    d['block'] = (d.layer-1)//4 + 1
    for column,filename in [('layer','layer_summary'),('block','depth_tests')]:
        rows = []
        for index,group in d.groupby(column):
            for k in NAMES:
                a = group.groupby(['family','network'])[k].mean().unstack()
                a['difference'] = a.HuBERT-a.wav2vec2
                for net in a:
                    rows.append(dict(network=net,effect=k,**{column:index},**describe(a[net])))
        fdr(pd.DataFrame(rows)).to_csv(OUT/(filename+'.csv'),index=False)
    diagnostics = []
    for (name,layer),g in d.groupby(['network','layer']):
        for f in g.family:
            others = g.loc[g.family!=f,'L-G']
            diagnostics.append(dict(network=name,layer=layer,omitted=f,
                                    mean_all=g['L-G'].mean(),mean_without=others.mean(),
                                    shift=others.mean()-g['L-G'].mean()))
    pd.DataFrame(diagnostics).to_csv(OUT/'network_influence.csv',index=False)
