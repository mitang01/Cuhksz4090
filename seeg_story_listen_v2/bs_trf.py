"""Continuous TRFs. Clip boundaries are never crossed by a lag or a previous syllable."""

import numpy as np
from scipy import sparse
from scipy.linalg import solve

from bs_config import CACHE, HZ, LAGS, mask, check
from bs_context import pc_file, LAYERS

# Concatenated feature blocks. D = previous B, X = current B*C, Y = previous B*C.
# K = midpoint impulse, M = midpoint prominence, S = acoustic interactions.
MODELS = {
    "M0":"A", "M1":"AB", "M2":"AP", "M3":"ABP",
    "mid0":"ABK", "midP":"ABKM",
    "noC":"ABPD", "MA":"ABPDC", "MB":"ABPDCX", "MC":"ABPDCY", "MD":"ABPDCXY",
    "SB":"ABPDCXS", "SC":"ABPDCYS", "SD":"ABPDCXYS",
}
ALPHA = np.array([.001,.01,.1,1.,10.])  # penalty divided by number of training frames
KNOTS = np.arange(0,21,5)              # 0 to 400 ms at 50 Hz
BOTH = np.arange(-25,26,5)


def basis(n, times, knots):
    """Sparse FIR or linear tent basis. Output is stacked by latency within each frame."""
    idx = np.rint(np.asarray(times)*HZ).astype(int)
    lag = np.arange(knots[0], knots[-1]+1)
    u = idx[:,None] + lag
    w = np.maximum(0, 1-abs(lag[:,None]-knots)/(knots[1]-knots[0]))
    i,j = np.nonzero(w)
    row = (u[:,i]*len(knots)+j).ravel()
    col = np.repeat(np.arange(len(idx)), len(i))
    v = np.tile(w[i,j], len(idx))
    ok = (row>=0) & (row<n*len(knots))
    return sparse.csr_matrix((v[ok],(row[ok],col[ok])), shape=(n*len(knots),len(idx)))


def apply(op, x, n):
    return np.asarray(op @ np.asarray(x, float)).reshape(n, -1)


def standard(x, ref):
    return (x-ref.mean(0))/np.maximum(ref.std(0), 1e-8)


class Clip:
    def __init__(self, row, events, sub, pairs):
        self.name, self.family = row.clip, row.family
        self.d = d = events[events["clip"]==row.clip]
        self.n = n = row.frames
        self.keep = mask(row)
        self.y = np.load(CACHE / f"{sub}_{row.clip}.npy")[:,pairs].astype(float)
        self.sound = np.load(CACHE / f"{row.clip}_audio.npy").astype(float)
        self.mid = (d.start + d.end).to_numpy()/2
        self.times = d.end.to_numpy()
        self.duration = np.log(d.duration.to_numpy())
        self.nuis = np.column_stack([self.duration, np.log1p(d.pause), d.energy, d.after, d.pitch,
                                     d.voiced, d.terminal, (d.pause>.001).astype(int),
                                     *(d.tone==i for i in range(1,5))])
        self.off = basis(n,d.end,KNOTS)
        self.middle = basis(n,self.mid,KNOTS)
        self.on = basis(n,d.start,KNOTS)
        a = apply(basis(n,np.arange(n)/HZ,KNOTS),self.sound,n)
        self.A = np.column_stack([a, apply(self.on,np.ones(len(d)),n),
                                 apply(self.off,np.column_stack([np.ones(len(d)),self.nuis]),n)])
        self.K = apply(self.middle,np.ones(len(d)),n)
        self.idx = d.index.to_numpy()

    def blocks(self, z, pc, layer_only):
        n, rows = self.n, self.idx
        b,p,e,pause = z[rows].T
        c = pc[rows]
        first = np.zeros(len(b))
        first[0] = 1
        previous = np.r_[0,b[:-1]]
        off = lambda x: apply(self.off,x,n)
        x = dict(A=self.A, B=off(b), P=off(p), D=off(np.c_[previous, first, np.r_[0,e[:-1]], np.r_[0,pause[:-1]]]), C=off(c))
        if not layer_only:
            sound = [e, pause, np.r_[0,e[:-1]], np.r_[0,pause[:-1]]]
            x.update(K=self.K, M=apply(self.middle,p,n), X=off(b[:,None]*c),
                     Y=off(previous[:,None]*c), S=off(np.hstack([s[:,None]*c for s in sound])))
        return np.hstack([v[self.keep] for v in x.values()]), {k:v.shape[1] for k,v in x.items()}


def score(y, pred):
    """One out-of-sample R² per pair and penalty. The denominator is the test-set SST."""
    err = y[:,:,None] - pred
    sst = np.nansum((y-np.nanmean(y,0))**2,0)
    check((sst>0).all() and np.isfinite(pred).all(), "Invalid response or prediction")
    return 1 - np.nansum(err*err,0) / sst[:,None]


def ridge(train, y, test, sizes, configs):
    """Sufficient statistics with exact per-pair deletion of artifact samples."""
    blocks = {}
    start = 0
    for k,m in sizes.items():
        blocks[k] = np.arange(start,start+m)
        start += m
    ids = {k:np.concatenate([blocks[v] for v in MODELS[k]]) for k in configs}
    output = {k:np.empty((len(test), y.shape[1], len(a))) for k,a in configs.items()}
    gram = train.T @ train
    sums = train.sum(0)
    xy = train.T @ np.nan_to_num(y)
    for j,t in enumerate(y.T):
        bad = ~np.isfinite(t)
        n = len(t) - bad.sum()
        check(n>100, "Insufficient clean training data")
        lost = train[bad]
        mu = (sums-lost.sum(0))/n
        avg = np.nanmean(t)
        cov = gram/n - np.outer(mu,mu)
        if len(lost):
            cov -= (lost.T @ lost)/n
        sd = np.sqrt(np.maximum(cov.diagonal(),0))
        sd[sd<1e-7] = 1
        cov /= sd[:,None]
        cov /= sd[None,:]
        rhs = (xy[:,j]/n-mu*avg)/sd
        for name,alpha in configs.items():
            ind = ids[name]
            g = cov[np.ix_(ind,ind)]
            weights = []
            for a in alpha:
                h = g.copy()
                h.flat[::len(h)+1] += a
                weights.append(solve(h,rhs[ind],assume_a="pos",check_finite=False))
            w = np.column_stack(weights) / sd[ind,None]
            output[name][:,j,:] = test[:,ind] @ w + (avg-mu[ind] @ w)
    return output


def evaluate(clips, events, train, validation, layer, configs):
    """Only the train list sets scaling, PCs and fitted coefficients."""
    values = events[["B","P","energy","pause"]].to_numpy(copy=True)
    values[:,3] = np.log1p(values[:,3])
    z = standard(values,values[events.family.isin(train)])
    pc = np.load(pc_file(train,layer)).astype(float)
    xx, yy, vv, target = [], [], [], []
    for c in clips:
        if c.family not in train and c.family != validation:
            continue
        part,sizes = c.blocks(z, pc, list(configs)==["MA"])
        if c.family in train:
            xx.append(part)
            yy.append(c.y[c.keep])
        else:
            vv.append(part)
            target.append(c.y[c.keep])
    pred = ridge(np.vstack(xx),np.vstack(yy),np.vstack(vv),sizes,configs)
    truth = np.vstack(target)
    return {k:score(truth,p) for k,p in pred.items()}, pred, truth


def nested(clips, events):
    """All tuning is internal to each outer training set. Share one additive layer across models."""
    families = sorted({c.family for c in clips})
    for held in families:
        pool = sorted(set(families)-{held})
        splits = [(sorted(set(pool)-{v}), v) for v in pool]
        def validate(layer, models):
            config = {k:ALPHA for k in models}
            scores = [evaluate(clips,events,t,v,layer,config)[0] for t,v in splits]
            return {k:np.mean([s[k] for s in scores],axis=(0,1)) for k in models}
        search = np.array([validate(k,["MA"])["MA"] for k in LAYERS])
        layer = LAYERS[int(np.argmax(search.max(1)))]
        inner = validate(layer,MODELS)
        best = {k:[ALPHA[np.argmax(v)]] for k,v in inner.items()}
        scores,pred,truth = evaluate(clips,events,pool,held,layer,best)
        print("Held out",held,"layer",layer,"penalties",best,flush=True)
        yield held,layer,best,search,{k:v[:,0] for k,v in scores.items()}, {
            k:v[:,:,0] for k,v in pred.items()},truth


def modulation(clips, variant):
    """Simultaneous continuous deconvolution. No epoch baseline, no prediction tuning."""
    frames, signals = [], []
    bp = np.vstack([c.d[["B","P"]].values for c in clips])
    for c in clips:
        n, d = c.n, c.d
        z = standard(d[["B","P"]].to_numpy(),bp)
        fir = basis(n,d.end,LAGS)
        features = [apply(fir,z,n)]
        extra = np.ones((len(d),1))
        if variant == "no_pause":
            # Separate FIRs for uninterrupted and all other events, retaining their overlap.
            eligible = d.continuous.to_numpy(bool)
            features = [apply(fir,z*eligible[:,None],n), apply(fir,z*(~eligible)[:,None],n)]
            extra = np.c_[extra,eligible]
        features.append(apply(fir,extra,n))
        if variant != "raw":
            features.extend([apply(basis(n, d.end, BOTH),c.nuis,n),
                             apply(basis(n, d.start, BOTH),np.ones(len(d)),n),
                             apply(basis(n,np.arange(n)/HZ,KNOTS),c.sound,n)])
        x = np.column_stack(features)[c.keep]
        y = c.y[c.keep]
        # Standardize the continuous within-clip HGA for this descriptive/explanatory fit only.
        y = (y-np.nanmean(y,0))/np.nanstd(y,0)
        frames.append(x)
        signals.append(y)
    x, y = np.vstack(frames), np.vstack(signals)
    # Clip intercepts with per-channel artifact masks. Solve the unpenalized normal equations.
    tags = np.repeat(np.arange(len(frames)),[len(a) for a in frames])
    x = np.column_stack([x,np.eye(len(frames))[tags]])
    gram = x.T @ x
    rhs = x.T @ np.nan_to_num(y)
    results = []
    for j,signal in enumerate(y.T):
        missing = x[~np.isfinite(signal)]
        g = gram - missing.T @ missing
        scale = np.sqrt(np.maximum(g.diagonal(),1e-10))
        w = np.linalg.lstsq(g / scale[:,None] / scale, rhs[:,j]/scale, rcond=1e-10)[0] / scale
        results.append(w[:2*len(LAGS)].reshape(-1,2).T)
    return np.array(results)
