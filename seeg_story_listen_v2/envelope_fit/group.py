"""Inference units are listeners for sEEG and held-out families for fixed encoders."""
from itertools import combinations
from functools import lru_cache
from scipy.stats import false_discovery_control
import numpy as np
import pandas as pd
from design import SEED, OUT, CACHE, SUBJECTS

MIN_FAMILIES = 4
MIN_REGION_N = 6
LAGS = [str(k) for k in range(0,401,20)]
REGIONAL = ['M1','L-G','C gain']


@lru_cache(maxsize=18)
def signs(n):
    # A sign pattern and its negative are identical in a two-sided test.
    a = np.arange(2**(n-1),dtype=np.int32)[:,None]
    return 1.-2.*((a >> np.arange(n)) & 1)


def summary(x,minimum=2):
    x = np.asarray(x,float)
    x = x[np.isfinite(x)]
    n = len(x)
    result = dict(n=n,mean=x.mean() if n else np.nan,lo=np.nan,hi=np.nan,p=np.nan)
    if n>=2:
        boot = np.random.default_rng(SEED).choice(x,(10000,n)).mean(1)
        result['lo'],result['hi'] = np.percentile(boot,[2.5,97.5])
    if n>=minimum:
        result['p'] = np.mean(abs(signs(n)@x)>=abs(x.sum())-1e-12)
    return result


def holm(table):
    order = table.p.dropna().sort_values().index
    table['p_adj'] = np.nan
    p = table.loc[order,'p'].to_numpy()
    table.loc[order,'p_adj'] = np.minimum(1,np.maximum.accumulate(p*np.arange(len(p),0,-1)))
    return table


def max_test(x):
    """One sign per independent unit across all columns, max over planned effects."""
    x = np.asarray(x,float)
    n = len(x)
    if n<2:
        return np.full(x.shape[1],np.nan)
    z = x/np.maximum(np.linalg.norm(x,axis=0),1e-15)
    null = abs(signs(n)@z).max(1)
    return (null[:,None]>=abs(z.sum(0))-1e-12).mean(0)


def effects(df):
    d = df.copy()
    d['L-G'] = d.L-d.G
    d['C gain'] = d.GC-d.G
    d['G-B'] = d.G-d.B
    d['L-B'] = d.L-d.B
    d['free-L'] = d.free-d.L
    d['unique E'] = d.rich-d.M5
    d['beyond E'] = d.rich-d.M1
    d['L-G extra'] = d.Lx-d.Gx
    d['C extra'] = d.GCx-d.Gx
    for k in ['M2','M3','M4','M5','pool']:
        d[k+'-M1'] = d[k]-d.M1
    d['event'] = d.high-d.low
    return d


def aggregate(d):
    # Average eligible pairs inside each listener and family, then families equally.
    family = d.groupby(['subject','family']).mean(numeric_only=True)
    n = family.groupby(level=0).size()
    return family.loc[family.index.get_level_values(0).isin(n[n>=MIN_FAMILIES].index)]


def curves_for(trf,subjects):
    t = trf[trf.subject.isin(subjects)]
    m = t.groupby(['subject','feature','family'])[LAGS].mean().groupby(level=[0,1]).mean()
    waves = {k:m.xs(k,level=1).loc[subjects].to_numpy() for k in ['E','G','L','C','G_joint']}
    waves['C-G_joint'] = waves['C']-waves['G_joint']
    del waves['G_joint']
    x = np.hstack(list(waves.values()))
    pmax = max_test(x)
    # Average bootstrap samples in batches to limit memory.
    rng = np.random.default_rng(SEED)
    boot = np.vstack([rng.choice(x,(250,len(x)),axis=0).mean(1) for _ in range(20)])
    lo,hi = np.percentile(boot,[2.5,97.5],axis=0)
    return pd.DataFrame(dict(feature=np.repeat(list(waves),21),ms=np.tile(np.arange(0,401,20),len(waves)),
                          n=len(x),mean=x.mean(0),lo=lo,hi=hi,p_max=pmax))


def fdr(df):
    df['q'] = np.nan
    ok = df.p.notna()
    if ok.any():
        df.loc[ok,'q'] = false_discovery_control(df.loc[ok,'p'].to_numpy(),method='bh')
    return df


def regions(rows,trf,pairs):
    # All planned areas appear, including those with zero usable responders.
    within,between,curves,series,representation = [],[],[],{},[]
    for roi in sorted(pairs.roi.unique()):
        candidate = pairs[pairs.roi==roi]
        data = rows[rows.roi==roi]
        fam = aggregate(data)
        people = fam.groupby(level=0).mean()
        for k in REGIONAL:
            within.append(dict(roi=roi,effect=k,anatomical_n=candidate.subject.nunique(),
                pairs=len(candidate),**summary(people[k],MIN_REGION_N)))
        for k in ['M1','M2','M3','M4','M5','G','L','GC','B']:
            s = summary(people[k],minimum=100)
            representation.append(dict(roi=roi,model=k,**{a:s[a] for a in ['n','mean','lo','hi']}))
        if len(people)>=MIN_REGION_N:
            series[roi] = fam[REGIONAL]
            curves.append(curves_for(trf[trf.roi==roi],people.index).assign(roi=roi))
    for first,second in combinations(series,2):
        # Subtract only after matching both listener and held-out family.
        diff = (series[first]-series[second]).dropna()
        n = diff.groupby(level=0).size()
        d = diff.groupby(level=0).mean().reindex(n[n>=MIN_FAMILIES].index)
        for k in REGIONAL:
            between.append(dict(first=first,second=second,effect=k,**summary(d[k],MIN_REGION_N)))
    w = fdr(pd.DataFrame(within))
    b = fdr(pd.DataFrame(between,columns=['first','second','effect','n','mean','lo','hi','p']))
    c = pd.concat(curves,ignore_index=True) if curves else pd.DataFrame(
        columns=['feature','ms','n','mean','lo','hi','p_max','roi'])
    c['p_corrected'] = (c.p_max*len(curves)).clip(upper=1.)
    w.to_csv(OUT/'region_tests.csv',index=False)
    b.to_csv(OUT/'between_regions.csv',index=False)
    c.to_csv(OUT/'region_filters.csv',index=False)
    pd.DataFrame(representation).to_csv(OUT/'region_scores.csv',index=False)
    return w,b,c


def neural():
    rows = effects(pd.read_csv(CACHE/'cv.csv'))
    trf = pd.read_csv(CACHE/'trf.csv')
    pairs = pd.read_csv(OUT/'pairs_used.csv')
    fam = aggregate(rows)
    people = fam.groupby(level=0).mean()
    if len(people)<2:
        raise ValueError('Fewer than two eligible listeners. Inspect alignment, coverage and screen_qc.csv.')
    measures = ['L-G','C gain','G-B','L-B','free-L','L-G extra','C extra','event',
                'M1','pool-M1','M2-M1','M3-M1','M4-M1','M5-M1','unique E','beyond E']
    test = pd.DataFrame({k:summary(people[k]) for k in measures}).T
    test['p_adj'] = holm(test.drop(index='L-G')).p_adj
    test.loc['L-G','p_adj'] = test.loc['L-G','p']
    test.to_csv(OUT/'group_tests.csv',index_label='contrast')
    scores = ['M1','M2','M3','M4','M5','pool','rich','B','G','L','GC','free','high','low']
    pd.DataFrame({k:summary(people[k],minimum=100) for k in scores}).T.drop(columns='p').to_csv(
        OUT/'group_scores.csv',index_label='model')
    fam.reset_index().to_csv(CACHE/'listener_families.csv',index=False)
    sensitivity = []
    for f in fam.index.get_level_values('family').unique():
        sub = fam.drop(f,level=1).groupby(level=0).mean()
        for k in ['L-G','C gain']:
            sensitivity.append(dict(omitted=f,effect=k,**summary(sub[k])))
    pd.DataFrame(sensitivity).to_csv(OUT/'omit_family_scores.csv',index=False)
    fam.groupby(level=1)[measures].agg(['mean','count']).to_csv(OUT/'family_scores.csv')
    q = pd.read_csv(OUT/'screen_qc.csv')
    counts = q.groupby(['subject','family']).selected.agg(['size','sum'])
    actual = rows.groupby(['subject','family']).size().reindex(fam.index)
    counts['used'] = actual.reindex(counts.index,fill_value=0)
    counts.to_csv(OUT/'coverage.csv')
    curves = curves_for(trf,people.index)
    curves.to_csv(OUT/'filters.csv',index=False)
    spatial = pairs.merge(rows[rows.subject.isin(people.index)].groupby(['subject','pair']).size()
                          .rename('folds').reset_index(),on=['subject','pair'],how='left')
    spatial.folds = spatial.folds.fillna(0).astype(int)
    spatial.to_csv(OUT/'pair_coverage.csv',index=False)
    return people,test,counts,curves,spatial,regions(rows,trf,pairs)


def networks():
    d = pd.read_csv(OUT/'layer_scores.csv')
    if (set(d.context)!={'past','symmetric'} or set(d.network)!={'HuBERT','wav2vec2'}
        or set(d.layer)!=set(range(1,13)) or d.family.nunique()!=8 or len(d)!=384 or d.duplicated(['context','network','family','layer']).any()
        or d[['G','L','GC']].isna().any().any()):
        raise ValueError('Incomplete network run')
    d['L-G'] = d.L-d.G
    d['C gain'] = d.GC-d.G
    d['block'] = (d.layer-1)//4
    plots,tests = [],[]
    for (ctx,net,layer),g in d.groupby(['context','network','layer']):
        for k in ['L-G','C gain']:
            s = summary(g[k],minimum=100)
            del s['p']
            plots.append(dict(context=ctx,network=net,layer=layer,effect=k,**s))
    for ctx,t in d.groupby('context'):
        vals,meta = [],[]
        for block,g in t.groupby('block'):
            for k in ['L-G','C gain']:
                a = g.groupby(['family','network'])[k].mean().unstack()
                a['difference'] = a.HuBERT-a.wav2vec2
                for net in a:
                    vals.append(a[net].to_numpy())
                    meta.append(dict(context=ctx,network=net,block=block,effect=k,**summary(a[net])))
        for row,p in zip(meta,max_test(np.array(vals).T)):
            tests.append(dict(row,p_max=p))
    plots,tests = pd.DataFrame(plots),pd.DataFrame(tests)
    plots.to_csv(OUT/'layer_summary.csv',index=False)
    tests.to_csv(OUT/'depth_tests.csv',index=False)
    return plots,tests
