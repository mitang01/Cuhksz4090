"""Array job intermediates only. Inference and plotting occur exclusively at group level."""
import numpy as np
import pandas as pd

from bs_config import (QC, FIT, LAGS, HZ, read_events, available, check, status, task_subject)
from bs_trf import Clip, nested, modulation

VARIANTS = ("raw","adjusted","no_pause")


def epochs(clips):
    """Display only. Tied values stay together, and an epoch must be fully observed."""
    curves, labels = [], []
    for c in clips:
        h = c.y[c.keep]
        z = (c.y-np.nanmean(h,0))/np.nanstd(h,0)
        ix = np.rint(c.times[:,None]*HZ).astype(int) + LAGS
        ok = (ix[:,0]>=0) & (ix[:,-1]<len(z))
        v = z[ix[ok]]
        v = np.where(np.isfinite(v).all(1,keepdims=True),v,np.nan)
        curves.append(v)
        labels.append(c.d.loc[ok,["qB","qP"]].values)
    ep, q = np.concatenate(curves), np.vstack(labels)
    values = {}
    for j,k in enumerate(("B","P")):
        for level in range(1,5):
            x = ep[q[:,j]==level]
            values[k+str(level)] = np.nanmean(x,axis=0).T
    return values


def matching(d, which):
    """Equal total weight for all quartiles in each retained acoustic stratum."""
    previous = which == "previous"
    q = d["qPrev" if previous else "qB"].to_numpy()
    pause = d.pause.shift(1) if previous else d.pause
    features = dict(duration=d.duration, energy=d.energy, after=d.after, pitch=d.pitch)
    keys = {"pause": (pause > .001).astype(int)}
    for key,x in features.items():
        keys[key] = (x > x.median()).astype(int)
    strata = pd.DataFrame(keys)
    strata["q"] = q
    strata = strata[(q>0) & (d.terminal==0)]
    indices, weights = [], []
    for _,s in strata.groupby(list(keys)):
        n = s.q.value_counts().reindex([1,2,3,4],fill_value=0)
        if n.min() > 0:
            indices.extend(s.index)
            weights.extend(n.min()/s.q.map(n))
    return np.array(indices, int), np.array(weights), q


def matched_gain(clips, held, pred, y):
    """Held-out MD versus noC in post-offset windows. Keep identical samples for both."""
    res = (y-pred["noC"])**2 - (y-pred["MD"])**2
    variance = np.nanvar(y, axis=0)
    pos, tables = 0, []
    for c in clips:
        if c.family != held:
            continue
        count = int(c.keep.sum())
        x = np.full_like(c.y,np.nan)
        x[c.keep] = res[pos:pos+count] / variance
        pos += count
        ix = np.rint(c.times[:,None]*HZ).astype(int) + np.arange(15)
        good = ix[:,-1] < len(x)
        gain = np.full((len(c.d),x.shape[1]), np.nan)
        gain[good] = x[ix[good]].mean(axis=1)
        for j in range(x.shape[1]):
            d = c.d.reset_index(drop=True)
            # Flag censored events without changing the identity of their previous syllable.
            d.loc[~np.isfinite(gain[:,j]),"terminal"] = 1
            for direction in ("current","previous"):
                idx,w,q = matching(d,direction)
                if not len(idx):
                    continue
                a = d.loc[idx,["duration","energy","after","pitch","pause"]].copy()
                a["prev_pause"] = d.pause.shift(1).fillna(0).loc[idx]
                a["direction"],a["j"],a["clip"] = direction,j,c.name
                a["q"],a["weight"],a["gain"] = q[idx],w,gain[idx,j]
                tables.append(a)
    check(pos == len(y), "Held-out clip ordering")
    return tables


def run(sub):
    pairs = pd.read_csv(QC / f"{sub}_screen.csv")
    pairs = pairs.loc[pairs.selected == True].reset_index(drop=True)
    if not len(pairs):
        print("No qualifying pairs", sub)
        status(sub+"_fit","EMPTY")
        return
    tab = available(sub)
    events = read_events()
    clips = [Clip(r,events,sub,pairs.pair.to_list()) for r in tab[tab.role=="natural"].itertuples()]
    meta = pairs[["subject","pair","roi"]].copy()
    curves = epochs(clips)
    for name in VARIANTS:
        bp = modulation(clips,name)
        curves[name+"_B"],curves[name+"_P"] = bp[:,0],bp[:,1]
        curves[name+"_diff"] = bp[:,0]-bp[:,1]
    check(all(np.isfinite(a).all() for a in curves.values()), "Missing epoch or regression estimates")
    np.savez(FIT/f"{sub}_curves.npz", pair=meta.pair.values, **curves)
    folds, matched, tuning = [], [], []
    for held,layer,best,search,scores,pred,y in nested(clips,events):
        fold = meta.assign(family=held, layer=layer, **scores)
        folds.append(fold)
        for j,row in enumerate(search):
            tuning.append(dict(held=held,layer=j+1,best_inner_MA=row.max(),
                               chosen=(layer==j+1),**{k:a[0] for k,a in best.items() if layer==j+1}))
        matched.extend(matched_gain(clips,held,pred,y))
    pd.concat(folds).to_csv(FIT/f"{sub}_scores.csv",index=False)
    pd.DataFrame(tuning).to_csv(FIT/f"{sub}_tuning.csv",index=False)
    check(bool(matched), f"No matched events for {sub}")
    matched = pd.concat(matched,ignore_index=True)
    matched["pair"] = meta.pair.to_numpy()[matched.j]
    matched.to_csv(FIT/f"{sub}_matched.csv",index=False)
    status(sub+"_fit","COMPLETE")


if __name__ == "__main__":
    status("audit")
    status("context")
    subject = task_subject()
    status(subject+"_neural")
    status(subject+"_fit","RUNNING")
    run(subject)
