"""Forward TRFs shared by sEEG and frozen speech networks. Read v2 caches only."""
import os
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.linalg import solve

HOME = Path(os.environ.get('TRF_HOME', Path(__file__).resolve().parents[1]))
OLD = HOME / 'results_v2'
CACHE = OLD / 'cache'
OUT = HOME / 'results_v3'
OUT.mkdir(exist_ok=True, parents=True)
RAW = Path(os.environ.get('STORY_ROOT', '/share/workspace3/ieeg/seeg/story_listen_v2'))
LAYERS = ('HuBERT', 'wav2vec2')
ALPHAS = 10. ** np.arange(-4, 3)
LAGS = np.arange(21)                 # 0 to 400 ms at 50 Hz
MODELS = {'M1':'M', 'M2':'ME', 'M3':'MEG', 'M4':'MEL'}
EFFECTS = {'E':('M2','M1'), 'G':('M3','M2'), 'L':('M4','M2'), 'L-G':('M4','M3')}
NAMES = list(MODELS) + list(EFFECTS)
SEED = 1216


def require(stage):
    p = OLD / (stage + '.status')
    if not p.exists() or p.read_text().strip() != 'COMPLETE':
        raise RuntimeError(f'Missing completed v2 stage {stage}. See README.md for cache rebuilds.')


def design():
    require('audit')
    order = pd.read_csv(OLD/'order.csv')
    stories = order[order.material_role == 'natural_story']
    if (len(stories) != 12 or stories.family.nunique() != 8 or
        set(order.audio)-set(stories.audio) != {'story17','story18'}):
        raise ValueError('Unexpected stimulus list. Check v2 order.csv')
    data = {}
    for r in stories.itertuples():
        tick = np.arange(r.native_frames)
        keep = ((tick >= 50) & (tick < len(tick)-50) & (tick/50 >= r.leading_silence_s)
                & (tick/50 < r.content_end_wav_s))
        i = tick[keep]
        if len(i) != r.analysis_frames or len(i) <= 200 or np.any(np.diff(i) != 1):
            raise ValueError(f'{r.audio} v2 clock mismatch')
        with np.load(CACHE/f'{r.audio}.npz') as z:
            # All columns come from the original full-clip clock, including lag history.
            a = np.column_stack([z[k] for k in 'MEGL'])
        if a.shape != (len(tick),35):
            raise ValueError(f'Unexpected features in {r.audio}')
        amps = 10**(a[:, :32]/2)
        change = amps[i] - amps[i-2]
        if not (np.allclose(a[i,33],change.sum(1).clip(0)) and
                np.allclose(a[i,34],change.clip(0).sum(1))):
            raise ValueError(f'{r.audio} G/L feature mismatch')
        # Flatten in feature-major order. No lag crosses a WAV boundary.
        x = a[i[:,None]-LAGS].transpose(0,2,1).reshape(len(i),-1)
        if not np.isfinite(x).all():
            raise ValueError(f'{r.audio} invalid lag history')
        data[r.audio] = (r.family, i, np.column_stack([np.ones(len(i)),x]))
    edges = 1 + np.array([0,32,33,34,35])*len(LAGS)
    cols = {k:np.arange(lo,hi) for k,lo,hi in zip('MEGL',edges[:-1],edges[1:])}
    return data,cols


def moments(x,y):
    # First column is 1. Sufficient statistics avoid concatenating whole recordings.
    return x.T @ x, x.T @ y, float(np.sum(y*y))


def total(items):
    return tuple(sum(v) for v in zip(*items))


def subset(s,idx):
    xx,xy,yy = s
    return xx[np.ix_(idx,idx)],xy[idx],yy


def sst(s):
    xx,xy,yy = s
    return yy - xy[0] @ xy[0] / xx[0,0]


def fit(s,alpha):
    """Ridge with training-only z scaling, unpenalized intercept, raw-unit output."""
    xx,xy,_ = s
    n = xx[0,0]
    mu = xx[0,1:]/n
    gram = xx[1:,1:] - np.outer(mu,xx[0,1:])
    sd = np.sqrt(np.maximum(gram.diagonal()/n,1.e-20))
    gram /= sd[:,None]
    gram /= sd
    gram.flat[::len(sd)+1] += n*alpha
    cross = (xy[1:] - np.outer(mu,xy[0])) / sd[:,None]
    w = solve(gram,cross,assume_a='pos',overwrite_a=True,check_finite=False) / sd[:,None]
    return np.vstack([xy[0]/n-mu@w,w])


def score(s,w):
    """Raw R², correlation after centering, and error from a held-out mean mismatch."""
    xx,xy,yy = s
    n = xx[0,0]
    ss = sst(s)
    if ss <= 1.e-12:
        raise ValueError('Constant held-out target')
    sy = xy[0]
    sp = xx[0] @ w
    pp = np.sum(w*(xx@w))
    yp = np.sum(w*xy)
    loss = yy - 2*yp + pp
    off = (sp-sy) @ (sp-sy) / n / ss
    corr = (yp - sy@sp/n) / np.sqrt(max(pp-sp@sp/n,1.e-20)*ss)
    return 1-loss/ss, np.clip(corr,-1.,1.), off


def choose(parts,wanted):
    """Inner leave-one-family-out validation. Each pair of held-out families shares a fit."""
    errors = {f:np.zeros(len(ALPHAS)) for f in wanted}
    for a,b in combinations(parts,2):
        if a not in errors and b not in errors:
            continue
        train = total(s for f,s in parts.items() if f not in (a,b))
        for j,alpha in enumerate(ALPHAS):
            w = fit(train,alpha)
            if a in errors:
                errors[a][j] += 1-score(parts[b],w)[0]
            if b in errors:
                errors[b][j] += 1-score(parts[a],w)[0]
    return {f:ALPHAS[np.argmin(v)] for f,v in errors.items()}


def models(parts,cols,wanted,benchmark=False):
    """M2 tunes one shared penalty without seeing G, L or the test family."""
    specs = dict(MODELS)
    if benchmark:
        specs['E_only'] = 'E'
    ids = {m:np.concatenate(([0],*[cols[k] for k in keys])) for m,keys in specs.items()}
    def tune(m):
        return choose({f:subset(s,ids[m]) for f,s in parts.items()},wanted)
    common = tune('M2')
    if benchmark:
        single = tune('E_only')
    for f in sorted(wanted):
        train = total(s for a,s in parts.items() if a != f)
        result = dict(family=f,alpha=common[f],frames=int(parts[f][0][0,0]))
        coeffs = {}
        for m,idx in ids.items():
            alpha = single[f] if m == 'E_only' else common[f]
            if m == 'E_only':
                result['alpha_E_only'] = alpha
            w = fit(subset(train,idx),alpha)
            r2,r,cost = score(subset(parts[f],idx),w)
            result[m],result['r_'+m],result['offset_'+m] = r2,r,cost
            coeffs[m] = (idx,w)
        for k,(j,i) in EFFECTS.items():
            result[k] = result[j]-result[i]
            result['r_'+k] = result['r_'+j]-result['r_'+i]
        yield f,result,coeffs,train
