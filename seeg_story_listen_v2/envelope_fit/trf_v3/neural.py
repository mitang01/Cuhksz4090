"""Fit V3 to the exact folds passing V2's training-only envelope screen."""
import numpy as np
import pandas as pd
from trf import OUT,OLD,CACHE,LAGS,design,models,moments,total,sst,require


def legacy_check():
    # Identify the old Fig. 1g point by its numerical value, never by a V3 result.
    path = CACHE/'cv.csv'
    if not path.exists():
        path = CACHE/'listener_families.csv'
    if not path.exists():
        print('Old listener scores absent. Only the complete cohort will be plotted.')
        return pd.DataFrame(columns=['subject','old_gain_pp','old_figure_match'])
    v = pd.read_csv(path,usecols=['subject','family','rich','M5'])
    v['old_gain_pp'] = 100*(v.rich-v.M5)
    fam = v.groupby(['subject','family']).old_gain_pp.mean()
    tab = fam.groupby(level=0).agg(['mean','size']).query('size>=4').reset_index()
    tab = tab.rename(columns={'mean':'old_gain_pp','size':'families'})
    match = np.isclose(tab.old_gain_pp,4.493592,atol=.001,rtol=0)
    verified = (len(tab)==16 and match.sum()==1 and
                abs(tab.old_gain_pp.mean()-.4826985)<.0001)
    tab['old_figure_match'] = match & verified
    print('V2 sensitivity exclusion',tab.loc[tab.old_figure_match,'subject'].tolist())
    return tab


def screen_index(data,pairs):
    qc = pd.read_csv(OLD/'screen_qc.csv')
    audit = pd.read_csv(OLD/'alignment_audit.csv')
    if audit.duplicated(['subject','audio']).any() or not audit.ok.all():
        raise ValueError('Check the v2 alignment audit')
    if qc.duplicated(['subject','pair','family']).any() or not np.array_equal(qc.selected,qc.q<.05):
        raise ValueError('Check the v2 screen table')
    order = pd.read_csv(OLD/'order.csv').sort_values('order')
    for sub,tab in pairs.groupby('subject'):
        a = audit[audit.subject==sub].sort_values('order')
        expected = order.audio.iloc[:12 if sub=='sub011' else 14].tolist()
        if a.audio.tolist()!=expected:
            raise ValueError(f'{sub} unexpected presentation order')
        heard = {k:d for k,d in data.items() if k in expected}
        families = {v[0] for v in heard.values()}
        rows = qc[qc.subject==sub]
        if (set(rows.family)!=families or len(rows)!=len(tab)*len(families)
                or set(zip(rows.pair,rows.roi))!=set(zip(tab.pair,tab.roi))):
            raise ValueError(f'{sub} stale screen, pairs or family list')
        yield sub,tab.sort_values('pair'),heard,rows[rows.selected]


def subject(sub,tab,data,selected):
    keys = tab[['first','second']].to_numpy(str)
    if not np.array_equal(tab.pair, np.arange(len(keys))):
        raise ValueError(f'{sub} bipolar index mismatch')
    signals = {}
    for a,(_,i,_) in data.items():
        with np.load(CACHE/f'{sub}_{a}.npz') as z:
            if not np.array_equal(keys,z['pairs']):
                raise ValueError(f'{sub} {a} bipolar order mismatch')
            signals[a] = z['y'][i].astype(float)
    for j,rows in selected.groupby('pair'):
        by_family = {}
        for a,(f,_,x) in data.items():
            y = signals[a][:,j:j+1]
            ok = np.isfinite(y[:,0])
            if ok.mean()>=.8 and np.std(y[ok])>1.e-8:
                by_family.setdefault(f,[]).append(moments(x[ok],y[ok]))
        parts = {f:total(v) for f,v in by_family.items()}
        wanted = set(rows.family) & set(parts)
        if len(parts)>=6 and wanted:
            yield j,rows.roi.iloc[0],parts,wanted


def main():
    require('neural')
    data,cols = design()
    pairs = pd.read_csv(OLD/'pairs_used.csv',keep_default_na=False)
    legacy_check().to_csv(OUT/'v2_influence.csv',index=False)
    scores,filters = [],[]
    for args in screen_index(data,pairs):
        sub = args[0]
        print('Fitting',sub,flush=True)
        for pair,roi,parts,wanted in subject(*args):
            for f,result,coef,train in models(parts,cols,wanted,benchmark=True):
                meta = dict(subject=sub,pair=pair,roi=roi)
                scores.append(dict(meta,**result))
                xx = train[0]
                ynorm = np.sqrt(sst(train))
                for key,m in [('E','M2'),('G','M3'),('L','M4')]:
                    idx,w = coef[m]
                    loc = cols[key]
                    # Slopes expressed in training target SD per training predictor SD.
                    scale = np.sqrt(np.maximum(0,xx.diagonal()[loc]-xx[0,loc]**2/xx[0,0])) / ynorm
                    curve = w[np.searchsorted(idx,loc),0] * scale
                    filters.append(dict(meta,family=f,feature=key,
                                        **{str(20*t):v for t,v in zip(LAGS,curve)}))
        print('Scored pair-folds so far',len(scores),flush=True)
    if not scores:
        raise ValueError('No valid responsive pair-folds')
    cv = pd.DataFrame(scores)
    old = CACHE/'cv.csv'
    if old.is_file():
        keys = ['subject','pair','family','frames']
        prior = pd.read_csv(old,usecols=keys)
        if set(map(tuple,prior[keys].values)) != set(map(tuple,cv[keys].values)):
            raise ValueError('V3 usable rows differ from V2. Check the caches before comparing.')
    cv.to_csv(OUT/'pair_folds.csv',index=False)
    pd.DataFrame(filters).to_csv(OUT/'pair_filters.csv',index=False)
    pairs.to_csv(OUT/'pairs_used.csv',index=False)


if __name__=='__main__':
    main()
