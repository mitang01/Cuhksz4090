"""Refit both speech readouts. Retain every family and audit the old HuBERT anomaly."""
import numpy as np
import pandas as pd
import h5py
from scipy.signal import lfilter
from trf import OLD,CACHE,OUT,LAYERS,design,models,moments,total,fit,score,subset,require
from stats_tables import describe


def activations(h,data,layer):
    for a,(_,i,_) in data.items():
        y = h[a][layer-1,i[0]:i[-1]+1].astype(float)
        if y.shape!=(len(i),768) or not np.isfinite(y).all() or np.var(y,axis=0).sum()<1.e-10:
            raise ValueError(f'Invalid activation array for {a}, layer {layer}')
        yield a,y


def reproduce_v2(h,data):
    """Isolate the alpha change with identical old predictors, lags and target rows."""
    lags = np.arange(21)[:,None]
    basis = np.exp(-.5*((lags-np.arange(2,21,4))/2)**2)
    basis /= basis.sum(0)
    old = {}
    for a,(_,i,_) in data.items():
        with np.load(CACHE/f'{a}.npz') as z:
            x = np.column_stack([z[k] for k in 'ESPMFGL'])
        y = np.stack([lfilter(b,[1.],np.nan_to_num(x),axis=0)[i] for b in basis.T],axis=2)
        old[a] = np.column_stack([np.ones(len(i)),y.reshape(len(i),-1)])
    saved = OLD/'layer_scores.csv'
    prior = pd.read_csv(saved) if saved.is_file() else None
    rows,intervals = [],[]
    for layer in [1,2]:
        stats = {a:moments(old[a],y) for a,y in activations(h,data,layer)}
        train = total(s for a,s in stats.items() if data[a][0]!='szdt')
        test = total(s for a,s in stats.items() if data[a][0]=='szdt')
        result = {'layer':layer,'family':'szdt'}
        for suffix,alpha in [('weak',.001),('strong',.01)]:
            for key,j in [('G',186),('L',191)]:
                idx = np.r_[0:186,j:j+5]
                w = fit(subset(train,idx),alpha)
                result[f'{key}_{suffix}'] = score(subset(test,idx),w)[0]
            result['matched_'+suffix] = result['L_'+suffix]-result['G_'+suffix]
        result['mismatched'] = result['L_weak'] - result['G_strong']
        # Exact decomposition of the old difference with alpha_G as the reference.
        result['penalty_component'] = result['L_weak'] - result['L_strong']
        if prior is not None:
            r = prior[(prior.network=='HuBERT') & (prior.context=='past') &
                      (prior.layer==layer) & (prior.family=='szdt')].iloc[0]
            result['saved_delta'] = r.L-r.G
            result['matches_saved'] = bool(np.allclose(
                [r.G,r.L],[result['G_strong'],result['L_weak']],atol=1.e-6,rtol=0))
            if not result['matches_saved']:
                print('WARNING: cached activations do not reproduce the reported V2 anomaly. Check run identity.')
            else:
                # Change only the anomalous fold to quantify its effect on the old CI.
                same = prior[(prior.network=='HuBERT') & (prior.context=='past') & (prior.layer==layer)]
                same = same.set_index('family')
                if len(same)!=8 or not same.index.is_unique:
                    raise ValueError('Unexpected V2 HuBERT family count')
                for variant in ('mismatched','matched_weak','matched_strong'):
                    delta = same.L-same.G
                    delta.loc['szdt'] = result[variant]
                    est = describe(delta.to_numpy())
                    intervals.append(dict(layer=layer,szdt_variant=variant,mean=est['mean'],
                                          lo=est['lo'],hi=est['hi'],width=est['hi']-est['lo']))
        rows.append(result)
    pd.DataFrame(intervals,columns=['layer','szdt_variant','mean','lo','hi','width']).to_csv(
        OUT/'hubert_v2_intervals.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/'hubert_v2_replay.csv',index=False)
    print('V2 replay, fixed penalties and original difference',pd.DataFrame(rows).to_string(index=False))


def run():
    require('extract')
    data,cols = design()
    scores,clips = [],[]
    for name in LAYERS:
        with h5py.File(CACHE/f'{name}.h5','r') as h:
            if h.attrs['model']!=name or set(h)!=set(data):
                raise ValueError(f'Unexpected v2 checkpoint or clips in {h.filename}')
            if name=='HuBERT':
                reproduce_v2(h,data)
            for layer in range(1,13):
                print(name,layer,flush=True)
                pieces = {a:moments(data[a][2],y) for a,y in activations(h,data,layer)}
                parts = {f:total(s for a,s in pieces.items() if data[a][0]==f)
                         for f in sorted({v[0] for v in data.values()})}
                for f,row,coef,_ in models(parts,cols,parts.keys()):
                    scores.append(dict(network=name,layer=layer,**row))
                    for a,s in pieces.items():
                        if data[a][0]!=f:
                            continue
                        one = {m:score(subset(s,idx),w)[0] for m,(idx,w) in coef.items()}
                        one['L-G'] = one['M4']-one['M3']
                        clips.append(dict(network=name,layer=layer,family=f,clip=a,
                                          alpha=row['alpha'],**one))
    pd.DataFrame(clips).to_csv(OUT/'network_clip_qc.csv',index=False)
    pd.DataFrame(scores).to_csv(OUT/'layer_scores.csv',index=False)


if __name__=='__main__':
    run()
