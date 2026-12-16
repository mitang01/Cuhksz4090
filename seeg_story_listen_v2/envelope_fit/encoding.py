"""Cross-fitted screening, nested grouped ridge and paired held-out comparisons."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import linalg, stats
from design import OUT, CACHE, SEED, SUBJECTS, design

ALPHAS = (.0001,.001,.01,.1,1.,10.)
N_SHIFT = 9999
B = 'ESPMF'
CORE = {'B':B,'G':B+'G','L':B+'L','GC':B+'GC'}
MODELS = dict(CORE,M1='E',pool='S',M2='G',M3='A',M4='D',M5='AD',
              rich='EAD',free=B+'D',Gx=B+'XG',Lx=B+'XL',GCx=B+'XGC')


def screen(data,ys,families):
    """Max absolute lag correlation, null from independent circular shifts per clip."""
    rng = np.random.default_rng(SEED)
    q = np.ones((len(families),next(iter(ys.values())).shape[1]))
    shifts = {a:np.r_[0,rng.integers(100,len(i)-100,N_SHIFT)] for a,(_,i,_,_) in data.items()}
    for j in range(q.shape[1]):
        by = {}
        for a,(f,i,_,_) in data.items():
            y = ys[a][i,j].astype(float)
            good = np.isfinite(y)
            if good.mean()<.8 or np.std(y[good])<1e-8:
                continue
            good[:20] = False  # uninterrupted histories for the observed 0–400 ms lag scan
            e = np.load(CACHE/f'{a}.npz')['E'][i]
            y = np.where(good,y-np.mean(y[good]),0)
            # corr[k] compares y[t] with E[t-k]. Keep the neural mask fixed.
            def cross(u,v):
                return np.fft.irfft(np.fft.rfft(u)*np.conj(np.fft.rfft(v)),n=len(y))
            ss = cross(good,e**2)-cross(good,e)**2/good.sum()
            r = cross(y,e)/np.sqrt(np.maximum(ss,1e-16)*(y@y))
            values = r[(shifts[a][:,None]+np.arange(21))%len(y)]
            by.setdefault(f,[]).append(values)
        by = {f:np.mean(v,axis=0) for f,v in by.items()}
        for k,f in enumerate(families):
            train = [v for g,v in by.items() if g!=f]
            if len(train)>=5:
                z = abs(np.mean(train,axis=0)).max(1)
                q[k,j] = np.mean(z>=z[0])
    return stats.false_discovery_control(q,axis=1,method='bh')


def moments(x,y):
    return x.T@x,x.T@y,float(np.sum(y*y))


def combine(parts):
    return tuple(sum(v) for v in zip(*parts))


def sst(s):
    gram,cross,yy = s
    return yy-cross[0]@cross[0]/gram[0,0]


def fit(train,alpha):
    """Unpenalized intercept. Equivalent to training-only column standardization."""
    gram,xy,_ = train
    scale = np.diag(gram)-gram[0]**2/gram[0,0]
    scale = np.maximum(scale,1e-10)
    scale[0] = 0.
    return linalg.solve(gram+np.diag(alpha*scale),xy,assume_a='pos',check_finite=False)


def loss(s,w):
    gram,xy,yy = s
    return yy+np.sum(w*(gram@w-2*xy))


def nested(parts,columns,wanted,models):
    """Reuse training fits when swapping inner-validation and outer-test families."""
    scores = {f:{} for f in sorted(wanted)}
    for name,spec in models.items():
        idx = np.concatenate(([0],*[columns[k] for k in spec]))
        local = {f:(v[0][np.ix_(idx,idx)],v[1][idx],v[2]) for f,v in parts.items()}
        errors = {f:np.zeros(len(ALPHAS)) for f in wanted}
        for a,b in combinations(local,2):
            if a not in errors and b not in errors:
                continue
            train = combine(v for f,v in local.items() if f not in (a,b))
            for k,alpha in enumerate(ALPHAS):
                w = fit(train,alpha)
                if a in errors:
                    errors[a][k] += loss(local[b],w)/sst(local[b])
                if b in errors:
                    errors[b][k] += loss(local[a],w)/sst(local[a])
        for f,err in errors.items():
            train = combine(v for g,v in local.items() if g!=f)
            alpha = ALPHAS[np.argmin(err)]
            w = fit(train,alpha)
            score = 1-loss(local[f],w)/sst(local[f])
            scores[f][name] = (score,alpha,idx,w)
    return scores


def event_effect(test,models,var):
    # Pilot pairs are later feature frames. Look 40–200 ms after that timestamp.
    gains = []
    for x,y,pairs in test:
        for pair in pairs:
            j = pair[:,None]+np.arange(2,11)
            if j.min()<0 or j.max()>=len(y) or not np.isfinite(y[j]).all():
                continue
            def mse(key):
                _,_,idx,w = models[key]
                return ((y[j]-x[j][:,:,idx]@w)**2).mean((1,2))
            gains.append((mse('G')-mse('L'))/var)
    return np.mean(gains,axis=0) if gains else (np.nan,np.nan),len(gains)


def heard_design(sub,data):
    """Restrict sub011 to audited presentations, even if old cache files exist."""
    if sub!='sub011':
        return data
    audit = pd.read_csv(OUT/'alignment_audit.csv',usecols=['subject','audio'])
    heard = set(audit.loc[audit.subject==sub,'audio'])
    if len(heard)!=12:
        raise ValueError('Expected 12 audited clips for sub011. Rerun 01_audit.sh and 02_neural.sh.')
    return {a:v for a,v in data.items() if a in heard}


def person(sub,tab,data,cols,h):
    keys = list(zip(tab['first'],tab.second))
    if not keys:
        return [],[],[]
    data = heard_design(sub,data)
    ys = {}
    for a in data:
        z = dict(np.load(CACHE/f'{sub}_{a}.npz'))
        if not np.array_equal(keys,z['pairs']):
            raise ValueError(f'{sub}: stale pair order')
        ys[a] = z['y']
    fam = sorted(set(v[0] for v in data.values()))
    q = screen(data,ys,fam)
    checks,rows,trfs = [],[],[]
    for j,p in enumerate(tab.itertuples()):
        eligible = {f for k,f in enumerate(fam) if q[k,j]<.05}
        for k,f in enumerate(fam):
            checks.append([sub,j,p.roi,f,q[k,j],f in eligible])
        if not eligible:
            continue
        clips = {}
        for a,(f,i,x,pairs) in data.items():
            y = ys[a][i,j:j+1].astype(float)
            if np.isfinite(y).mean()>=.8 and np.nanstd(y)>1e-8:
                clips.setdefault(f,[]).append((x,y,pairs-i[0]))
        parts = {}
        for f,items in clips.items():
            parts[f] = combine(moments(x[ok],y[ok]) for x,y,_ in items
                               for ok in [np.isfinite(y[:,0])])
        if len(parts)<6:
            continue
        if not eligible.intersection(parts):
            continue
        results = nested(parts,cols,eligible.intersection(parts),MODELS)
        for f,mods in results.items():
            train = combine(s for key,s in parts.items() if key!=f)
            sd = np.sqrt(sst(train)/train[0][0,0])
            var = sst(parts[f])/parts[f][0][0,0]
            (high,low),count = event_effect(clips[f],mods,var)
            meta = dict(subject=sub,pair=j,roi=p.roi,family=f)
            row = dict(meta,frames=int(parts[f][0][0,0]),high=high,low=low,n_pairs=count)
            row.update({k:v[0] for k,v in mods.items()})
            row.update({'alpha_'+k:v[1] for k,v in mods.items()})
            rows.append(row)
            # Slopes returned by fit are already in original acoustic units.
            for model,keys2 in [('G','G'),('L','L'),('GC','GC'),('M1','E')]:
                _,_,idx,w = mods[model]
                for key in keys2:
                    trf = (h@w[np.isin(idx,cols[key])])[:,0]/sd
                    feature = 'G_joint' if (model,key)==('GC','G') else key
                    trfs.append(dict(meta,feature=feature,**{str(k*20):v for k,v in enumerate(trf)}))
    return rows,trfs,checks


def main():
    data,cols,h = design()
    pairs = pd.read_csv(OUT/'pairs_used.csv',keep_default_na=False)
    rows,trfs,qc = [],[],[]
    for sub in SUBJECTS:
        print('Fitting',sub,flush=True)
        a,b,c = person(sub,pairs[pairs.subject==sub],data,cols,h)
        print(f'{sub}: {len(a)} valid pair/family scores',flush=True)
        rows.extend(a)
        trfs.extend(b)
        qc.extend(c)
    pd.DataFrame(qc,columns=['subject','pair','roi','family','q','selected']).to_csv(OUT/'screen_qc.csv',index=False)
    if not rows:
        raise RuntimeError('No usable responsive pair. Check signal and alignment, do not lower the threshold post hoc.')
    pd.DataFrame(rows).to_csv(CACHE/'cv.csv',index=False)
    pd.DataFrame(trfs).to_csv(CACHE/'trf.csv',index=False)


if __name__=='__main__':
    main()
