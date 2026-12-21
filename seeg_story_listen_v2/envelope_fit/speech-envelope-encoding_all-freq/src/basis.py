"""Cross-fitted screening, nested grouped ridge and paired held-out comparisons."""

from itertools import combinations

import numpy as np
import pandas as pd
from config import SEED, SUBJECTS
from config import V2 as OUT
from scipy import linalg, stats

from .acoustic_features import basis_design

CACHE = OUT / "cache"

ALPHAS = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0)
N_SHIFT = 9999
B = "ESPMF"

CORE = {"B": B, "G": B + "G", "L": B + "L"}
MODELS = {"M1": "E", "G": CORE["G"], "L": CORE["L"]}


def screen(data, ys, families):
    """Max absolute lag correlation, null from independent circular shifts per clip."""
    rng = np.random.default_rng(SEED)
    q = np.ones((len(families), next(iter(ys.values())).shape[1]))
    shifts = {a: np.r_[0, rng.integers(100, len(i) - 100, N_SHIFT)] for a, (_, i, _) in data.items()}
    envelopes = {}
    for a, (_, idx, _) in data.items():
        with np.load(CACHE / f"{a}.npz") as z:
            envelopes[a] = z["E"][idx]
    for j in range(q.shape[1]):
        by = {}
        for a, (f, i, _) in data.items():
            y = ys[a][i, j].astype(float)
            good = np.isfinite(y)
            if good.mean() < 0.8 or np.std(y[good]) < 1e-8:
                continue
            good[:20] = False  # uninterrupted histories for the observed 0–400 ms lag scan
            e = envelopes[a]
            y = np.where(good, y - np.mean(y[good]), 0)

            # corr[k] compares y[t] with E[t-k]. Keep the neural mask fixed.
            def cross(u, v):
                return np.fft.irfft(np.fft.rfft(u) * np.conj(np.fft.rfft(v)), n=len(y))

            ss = cross(good, e**2) - cross(good, e) ** 2 / good.sum()
            r = cross(y, e) / np.sqrt(np.maximum(ss, 1e-16) * (y @ y))
            values = r[(shifts[a][:, None] + np.arange(21)) % len(y)]
            by.setdefault(f, []).append(values)
        by = {f: np.mean(v, axis=0) for f, v in by.items()}
        for k, f in enumerate(families):
            train = [v for g, v in by.items() if g != f]
            if len(train) >= 5:
                z = abs(np.mean(train, axis=0)).max(1)
                q[k, j] = np.mean(z >= z[0])
    return stats.false_discovery_control(q, axis=1, method="bh")


def moments(x, y):
    return x.T @ x, x.T @ y, float(np.sum(y * y))


def combine(parts):
    return tuple(sum(v) for v in zip(*parts))


def sst(s):
    gram, cross, yy = s
    return yy - cross[0] @ cross[0] / gram[0, 0]


def fit(train, alpha):
    """Unpenalized intercept. Equivalent to training-only column standardization."""
    gram, xy, _ = train
    scale = np.diag(gram) - gram[0] ** 2 / gram[0, 0]
    scale = np.maximum(scale, 1e-10)
    scale[0] = 0.0
    return linalg.solve(gram + np.diag(alpha * scale), xy, assume_a="pos", check_finite=False)


def loss(s, w):
    gram, xy, yy = s
    return yy + np.sum(w * (gram @ w - 2 * xy))


def nested(parts, columns, wanted, models):
    """Reuse training fits when swapping inner-validation and outer-test families."""
    scores = {f: {} for f in sorted(wanted)}
    for name, spec in models.items():
        idx = np.concatenate(([0], *[columns[k] for k in spec]))
        local = {f: (v[0][np.ix_(idx, idx)], v[1][idx], v[2]) for f, v in parts.items()}
        errors = {f: np.zeros(len(ALPHAS)) for f in wanted}
        for a, b in combinations(local, 2):
            if a not in errors and b not in errors:
                continue
            train = combine(v for f, v in local.items() if f not in (a, b))
            for k, alpha in enumerate(ALPHAS):
                w = fit(train, alpha)
                if a in errors:
                    errors[a][k] += loss(local[b], w) / sst(local[b])
                if b in errors:
                    errors[b][k] += loss(local[a], w) / sst(local[a])
        for f, err in errors.items():
            train = combine(v for g, v in local.items() if g != f)
            alpha = ALPHAS[np.argmin(err)]
            w = fit(train, alpha)
            score = 1 - loss(local[f], w) / sst(local[f])
            scores[f][name] = (score, alpha, idx, w)
    return scores


def heard_design(sub, data):
    """Restrict sub011 to audited presentations, even if old cache files exist."""
    if sub != "sub011":
        return data
    audit = pd.read_csv(OUT / "alignment_audit.csv", usecols=["subject", "audio"])
    heard = set(audit.loc[audit.subject == sub, "audio"])
    if len(heard) != 12:
        raise ValueError("Expected 12 audited clips for sub011. Rerun the audit.")
    return {a: v for a, v in data.items() if a in heard}


def person(sub, tab, data, cols, h):
    keys = list(zip(tab["first"], tab.second))
    if not keys:
        return [], [], []
    data = heard_design(sub, data)
    ys = {}
    for a in data:
        z = dict(np.load(CACHE / f"{sub}_{a}.npz"))
        if not np.array_equal(keys, z["pairs"]):
            raise ValueError(f"{sub}: stale pair order")
        ys[a] = z["y"]
    fam = sorted(set(v[0] for v in data.values()))
    q = screen(data, ys, fam)
    checks, rows, trfs = [], [], []
    for j, p in enumerate(tab.itertuples()):
        eligible = {f for k, f in enumerate(fam) if q[k, j] < 0.05}
        for k, f in enumerate(fam):
            checks.append([sub, j, p.roi, f, q[k, j], f in eligible])
        if not eligible:
            continue
        clips = {}
        for a, (f, i, x) in data.items():
            y = ys[a][i, j : j + 1].astype(float)
            if np.isfinite(y).mean() >= 0.8 and np.nanstd(y) > 1e-8:
                clips.setdefault(f, []).append((x, y))
        parts = {}
        for f, items in clips.items():
            parts[f] = combine(moments(x[ok], y[ok]) for x, y in items for ok in [np.isfinite(y[:, 0])])
        if len(parts) < 6:
            continue
        if not eligible.intersection(parts):
            continue
        results = nested(parts, cols, eligible.intersection(parts), MODELS)
        for f, mods in results.items():
            train = combine(s for key, s in parts.items() if key != f)
            sd = np.sqrt(sst(train) / train[0][0, 0])
            meta = dict(subject=sub, pair=j, roi=p.roi, family=f)
            row = dict(meta, frames=int(parts[f][0][0, 0]))
            row.update({k: v[0] for k, v in mods.items()})
            row.update({"alpha_" + k: v[1] for k, v in mods.items()})
            rows.append(row)
            # Slopes returned by fit are already in original acoustic units.
            for model, key in [("G", "G"), ("L", "L"), ("M1", "E")]:
                _, _, idx, w = mods[model]
                trf = (h @ w[np.isin(idx, cols[key])])[:, 0] / sd
                trfs.append(dict(meta, feature=key, **{str(k * 20): v for k, v in enumerate(trf)}))
    return rows, trfs, checks


def main():
    data, cols, h = basis_design()
    pairs = pd.read_csv(OUT / "pairs_used.csv", keep_default_na=False)
    rows, trfs, qc = [], [], []
    for sub in SUBJECTS:
        print("Fitting", sub, flush=True)
        a, b, c = person(sub, pairs[pairs.subject == sub], data, cols, h)
        print(f"{sub}: {len(a)} valid pair/family scores", flush=True)
        rows.extend(a)
        trfs.extend(b)
        qc.extend(c)
    pd.DataFrame(qc, columns=["subject", "pair", "roi", "family", "q", "selected"]).to_csv(
        OUT / "screen_qc.csv", index=False
    )

    fields = ["subject", "pair", "roi", "family"]
    cv = pd.DataFrame(rows, columns=fields + ["frames", *MODELS, *("alpha_" + k for k in MODELS)])
    cv.to_csv(CACHE / "cv.csv", index=False)
    pd.DataFrame(trfs, columns=fields + ["feature", *(str(i) for i in range(0, 401, 20))]).to_csv(
        CACHE / "trf.csv", index=False
    )
    counts = cv.groupby("subject").family.nunique()
    keep = cv[cv.subject.isin(counts[counts >= 4].index)]
    n = keep.groupby(["subject", "pair"]).size().rename("folds")
    spatial = pairs.join(n, on=["subject", "pair"])
    spatial["folds"] = spatial.folds.fillna(0).astype(int)
    spatial.to_csv(OUT / "pair_coverage.csv", index=False)
    # Historical scores are descriptive. Use the Pearson fits for prediction tests.
    summaries = []
    for roi, group in cv.groupby("roi"):
        x = (group.L - group.G).groupby([group.subject, group.family]).mean()
        v = x[x.groupby(level=0).transform("size") >= 4].groupby(level=0).mean()
        summaries.append(dict(roi=roi, effect="L-G", n=len(v), mean=v.mean()))
    pd.DataFrame(summaries, columns=["roi", "effect", "n", "mean"]).to_csv(
        OUT / "region_tests.csv", index=False
    )
