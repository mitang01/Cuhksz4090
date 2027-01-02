"""Participant-weighted regional tests. All p values are two-sided unless stated otherwise."""
from functools import lru_cache

import numpy as np
import pandas as pd
from bs_config import (OUT, QC, FIT, MS, MIN_N, PRIMARY, SEED, SUBJECTS, check,
                       status, available)
from bs_fit import VARIANTS
from bs_trf import MODELS

CONTRASTS = {
    "boundary":("M3","M2"), "prominence":("M3","M1"), "prosody":("M3","M0"),
    "midpoint":("midP","mid0"), "joint":("MD","MA"),
    "current":("MD","MC"), "previous":("MD","MB"),
    "current_control":("SD","SC"), "previous_control":("SD","SB")
}
FAMILIES = {
    "RQ1":["boundary","prominence","prosody"],
    "RQ2":[f"adjusted_{k}_{w}" for k in ("B","P","diff") for w in ("pre","post")],
    "RQ3":["joint","current","previous"],
    "sensitivity":["midpoint","current_control","previous_control",
                   "current_Q4-Q1","previous_Q4-Q1"] +
        [f"{v}_{k}_{w}" for v in ("raw","no_pause") for k in ("B","P","diff") for w in ("pre","post")]
}
FAMILY_OF = {k:v for v,keys in FAMILIES.items() for k in keys}
KEY = ["subject","roi"]


def weighted(d):
    return np.average(d.gain,weights=d.weight)


def collect():
    scores, curves, audit, balance = [], [], [], []
    for sub in SUBJECTS:
        status(sub+"_neural")
        screen = pd.read_csv(QC / f"{sub}_screen.csv")
        audit.append(screen)
        pairs = screen.loc[screen.selected==True,["subject","pair","roi"]]
        if pairs.empty:
            check((QC / f"{sub}_fit.status").read_text().strip()==
                  (QC/"run_id").read_text().strip()+" EMPTY", f"Submit job 04 for {sub}")
            continue
        status(sub+"_fit")
        d = pd.read_csv(FIT / f"{sub}_scores.csv")
        tab = available(sub)
        families = set(tab.loc[tab.role=="natural","family"])
        check(not d.duplicated(["pair","family"]).any() and set(d.pair)==set(pairs.pair)
              and all(set(a.family)==families for _,a in d.groupby("pair"))
              and np.isfinite(d[list(MODELS)]).all().all(), f"Incomplete folds for {sub}")
        pts = d.groupby("pair")[list(MODELS)].mean()
        for k,(a,b) in CONTRASTS.items():
            pts[k] = pts[a]-pts[b]
        matched = pd.read_csv(FIT / f"{sub}_matched.csv")
        for (pair,direction,q),g in matched.groupby(["pair","direction","q"]):
            pts.loc[pair, f"{direction}_Q{q}"] = weighted(g)
            covs = {k:np.average(g[k],weights=g.weight)
                    for k in ["energy","duration","pitch","pause","prev_pause","after"]}
            balance.append(dict(subject=sub,pair=pair,direction=direction,q=q,
                                events=len(g),matched_weight=g.weight.sum(),**covs))
        for direction in ("current","previous"):
            for q in range(1,5):
                if f"{direction}_Q{q}" not in pts:
                    pts[f"{direction}_Q{q}"] = np.nan
            pts[direction+"_Q4-Q1"] = pts[direction+"_Q4"] - pts[direction+"_Q1"]
        with np.load(FIT / f"{sub}_curves.npz") as data:
            check(np.array_equal(data["pair"],pairs.pair.values), f"Pair alignment for {sub}")
            for name in data.files:
                if name=="pair":
                    continue
                arr = data[name]
                part = pd.DataFrame(arr,columns=MS)
                part["subject"],part["roi"],part["effect"] = sub,pairs.roi.values,name
                curves.append(part.groupby(KEY+["effect"],as_index=False)[list(MS)].mean())
                if "_" in name:
                    for window,a,b in (("pre",-200,0),("post",0,300)):
                        pts.loc[data["pair"],name+"_"+window] = arr[:,(MS>=a)&(MS<b)].mean(1)
        scores.append(pairs.join(pts,on="pair").drop(columns="pair").groupby(KEY,as_index=False).mean())
    screen = pd.concat(audit, ignore_index=True)
    screen.to_csv(OUT/"localizer.csv",index=False)
    count = screen.groupby("roi").agg(anatomical_n=("subject","nunique"),candidates=("pair","size"))
    hits = screen.loc[screen.selected==True].groupby("roi").agg(n=("subject","nunique"),pairs=("pair","size"))
    coverage = count.join(hits).fillna(0).astype(int)
    coverage["tested"] = coverage.n >= MIN_N
    coverage.to_csv(OUT/"coverage.csv")
    check(bool(scores), "No responsive pairs. Coverage written. No inferential figures possible.")
    pd.DataFrame(balance).to_csv(OUT/"matching_diagnostics.csv",index=False)
    return pd.concat(scores,ignore_index=True), pd.concat(curves,ignore_index=True)


@lru_cache(None)
def signs(n):
    # One fixed sign by symmetry. All-positive, hence the observed assignment, is first.
    k = np.arange(1 << (n-1))[:,None]
    return 1. - 2.*((k >> np.arange(n)) & 1)


def estimate(x):
    n = len(x)
    if n < 2:
        null = np.full(x.shape[1], np.nan)
        return x.mean(0) if n else null, null, null
    rng = np.random.default_rng(SEED)
    w = rng.multinomial(n,np.ones(n)/n,10000)/n
    lo,hi = np.percentile(w @ x,[2.5,97.5],axis=0)
    return x.mean(0),lo,hi


def scalar_tests(d):
    rows = []
    for roi,g in d.groupby("roi"):
        for k in d.columns.drop(KEY):
            x = g[k].dropna().to_numpy(float)
            n = len(x)
            mu,lo,hi = estimate(x[:,None])
            family = FAMILY_OF.get(k, "display")
            p = np.nan
            if family != "display" and n>=MIN_N:
                v = x/max(abs(x).max(),1e-30)
                p = np.mean(abs(signs(n) @ v) >= abs(v.sum())-1e-11)
                family = ("STG_" if roi==PRIMARY else "regional_") + family
            rows.append(dict(roi=roi,effect=k,n=n,mean=mu[0],lo=lo[0],hi=hi[0],p=p,family=family))
    tab = pd.DataFrame(rows)
    tab["p_holm"] = np.nan
    tab["tests"] = 0
    for _,g in tab.dropna(subset=["p"]).groupby("family"):
        p = g.p.sort_values()
        tab.loc[p.index,"p_holm"] = np.minimum(1,np.maximum.accumulate(p.values*np.arange(len(p),0,-1)))
        tab.loc[p.index,"tests"] = len(p)
    tab["significant"] = tab.p_holm<.05
    return tab


def abs_t(x, flips):
    x = x / np.maximum(abs(x).max(axis=0),1e-30)
    n = len(x)
    s = flips @ x
    return abs(s)*np.sqrt(n-1)/np.sqrt(np.maximum(n*(x*x).sum(0)-s*s,1e-14))


def time_tests(d):
    """Max |t| across every lag and contrast in a family, with synchronized subject flips."""
    parts, families = [], {}
    for (roi,effect),g in d.groupby(["roi","effect"]):
        g = g.sort_values("subject")
        check(g.subject.is_unique, "Duplicate listener time course")
        x = g[list(MS)].to_numpy(float)
        mu,lo,hi = estimate(x)
        part = pd.DataFrame(dict(roi=roi,effect=effect,n=len(g),ms=MS,mean=mu,lo=lo,hi=hi,
                                 p_maxT=np.nan,family="display"))
        parts.append(part)
        if "_" not in effect or len(g)<MIN_N:
            continue
        family = ("STG_" if roi==PRIMARY else "regional_") + (
            "adjusted" if effect.startswith("adjusted_") else "sensitivity")
        part["family"] = family
        families.setdefault(family,[]).append((part,list(g.subject),x))
    for tests in families.values():
        subjects = sorted(set().union(*(set(ids) for _,ids,_ in tests)))
        flips = signs(len(subjects))
        peak = np.zeros(len(flips))
        for part,ids,x in tests:
            loc = [subjects.index(s) for s in ids]
            for start in range(0,len(flips),4096):
                idx = slice(start,start+4096)
                stat = abs_t(x,flips[idx][:,loc])
                peak[idx] = np.maximum(peak[idx],stat.max(1))
        for part,ids,x in tests:
            obs = abs_t(x,np.ones((1,len(x))))[0]
            part["p_maxT"] = [np.mean(peak>=v-1e-10*max(1,v)) for v in obs]
    res = pd.concat(parts,ignore_index=True)
    res["significant"] = res.p_maxT<.05
    return res


if __name__=="__main__":
    status("audit")
    status("context")
    status("group","RUNNING")
    status("figures","PENDING")
    scores, curves = collect()
    scores.to_csv(OUT / "listener_contributions.csv", index=False)
    stats = scalar_tests(scores)
    stats.to_csv(OUT / "group_tests.csv", index=False)
    if scores.loc[scores.roi==PRIMARY,"subject"].nunique()<MIN_N:
        print("Primary STG has fewer than six listeners. No STG significance testing.")
    times = time_tests(curves)
    times.to_csv(OUT / "time_tests.csv", index=False)
    print(stats[stats.significant][["roi","effect","n","mean","p_holm"]].to_string(index=False))
    print("Significant max-T samples", times.significant.sum())
    status("group","COMPLETE")
