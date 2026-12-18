"""Forward ridge TRFs. Prediction accuracy is squared Pearson correlation at the fold level."""

import os
import sys
from itertools import combinations
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.stats import false_discovery_control

HOME = Path(os.environ.get("TRF_HOME", Path(__file__).resolve().parents[1]))
OLD = HOME / "results_v2"
OUT = HOME / "results_v4"
CACHE = OUT / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
RAW = Path(os.environ.get("STORY_ROOT", "/share/workspace3/ieeg/seeg/story_listen_v2"))
ARCHIVE = Path(os.environ.get("STORY_FEATURES", HOME.parent / "envelope_mel_features_decode"))
LAYERS = ("HuBERT", "wav2vec2")
ALPHAS = 10.0 ** np.arange(-4, 4)
HZ = 50
CENTER_DELAY = 0.038  # Original feature labels are 38 ms later than window centers.
LAGS = np.arange(-5, 26)
MS = [str(20 * t) for t in LAGS]
MODELS = {"M1": "M", "M2": "ME", "M3": "MEG", "M4": "MEL"}
EFFECTS = {"E": ("M2", "M1"), "G": ("M3", "M2"), "L": ("M4", "M2"), "L-G": ("M4", "M3")}
SEED = 1216
N_SHIFT = 1999
SCREEN_SHIFTS = 9999


def require(stage):
    path = OLD / (stage + ".status")
    if not path.exists() or path.read_text().strip() != "COMPLETE":
        raise RuntimeError(f"Expected completed V2 {stage} stage. See README.")


def stories():
    order = pd.read_csv(OLD / "order.csv").sort_values("order")
    natural = order[order.material_role == "natural_story"]
    if (
        len(order) != 14
        or len(natural) != 12
        or natural.family.nunique() != 8
        or set(order.audio) - set(natural.audio) != {"story17", "story18"}
    ):
        raise ValueError("Unexpected V2 schedule")
    return natural


def design():
    """Column order is feature, then lag. Every lag stays inside its own WAV."""
    data = {}
    for row in stories().itertuples():
        with np.load(CACHE / (row.audio + ".npz")) as z:
            frames, idx = z["features"], z["ticks"]
            if len(frames) != row.native_frames or z["hz"] != HZ or z["delay"] != CENTER_DELAY:
                raise ValueError(f"Stale acoustic cache for {row.audio}")
        if idx[0] - LAGS.max() < 0 or idx[-1] - LAGS.min() >= len(frames):
            raise ValueError(f"Incomplete clock support for {row.audio}")
        x = np.empty((len(idx), 1 + 35 * len(LAGS)))
        x[:, 0] = 1
        for j, lag in enumerate(LAGS):
            x[:, 1 + j :: len(LAGS)] = frames[idx - lag, :35]
        if not np.isfinite(x).all():
            raise ValueError(f"Invalid acoustic history in {row.audio}")
        data[row.audio] = (row.family, idx, x)
    bounds = 1 + np.array([0, 32, 33, 34, 35]) * len(LAGS)
    cols = {k: np.arange(lo, hi) for k, lo, hi in zip("MEGL", bounds[:-1], bounds[1:])}
    return data, cols


def moments(x, y):
    return x.T @ x, x.T @ y, float(np.sum(y * y))


def total(items):
    return tuple(sum(v) for v in zip(*items))


def subset(s, idx):
    xx, xy, yy = s
    return xx[np.ix_(idx, idx)], xy[idx], yy


def sst(s):
    xx, xy, yy = s
    return yy - xy[0] @ xy[0] / xx[0, 0]


def fit(s, alpha):
    """Column scaling and intercept estimated entirely from training rows."""
    xx, xy, _ = s
    n = xx[0, 0]
    mu = xx[0, 1:] / n
    gram = xx[1:, 1:] - np.outer(mu, xx[0, 1:])
    sd = np.sqrt(np.maximum(gram.diagonal() / n, 1.0e-20))
    gram /= sd[:, None]
    gram /= sd
    gram.flat[:: len(sd) + 1] += n * alpha
    cross = (xy[1:] - np.outer(mu, xy[0])) / sd[:, None]
    w = solve(gram, cross, assume_a="pos", overwrite_a=True, check_finite=False) / sd[:, None]
    return np.vstack([xy[0] / n - mu @ w, w])


def score(s, w, by_lag=False):
    """Square the held-out correlation after centering each output over time.

    For the optional one-output decomposition each lag gets its share of the
    numerator times the complete numerator, divided by the same joint energy.
    """
    xx, xy, _ = s
    n = xx[0, 0]
    cross = xy - np.outer(xx[0], xy[0]) / n
    cov = np.sum(w * cross)
    pred_sum = xx[0] @ w
    power = np.sum(w * (xx @ w)) - pred_sum @ pred_sum / n
    if power <= 0 or sst(s) <= 0:
        raise ValueError("Undefined held-out correlation. Check constant data or prediction.")
    denom = power * sst(s)
    if by_lag:
        terms = (w[1:, 0] * cross[1:, 0]) * cov / denom
        return terms.reshape(-1, len(LAGS)).sum(0)
    return np.clip(cov * cov / denom, 0.0, 1.0)


def choose(parts, wanted):
    """Maximize mean inner-fold squared correlation without seeing the outer test."""
    merit = {f: np.zeros(len(ALPHAS)) for f in wanted}
    for a, b in combinations(parts, 2):
        if a not in merit and b not in merit:
            continue
        tr = total(v for f, v in parts.items() if f not in (a, b))
        for j, alpha in enumerate(ALPHAS):
            w = fit(tr, alpha)
            if a in merit:
                merit[a][j] += score(parts[b], w)
            if b in merit:
                merit[b][j] += score(parts[a], w)
    return {f: ALPHAS[np.argmax(r)] for f, r in merit.items()}


def models(parts, cols, wanted):
    specs = dict(MODELS, E_only="E")
    ids = {m: np.concatenate(([0], *[cols[k] for k in keys])) for m, keys in specs.items()}

    def tune(m):
        return choose({f: subset(s, ids[m]) for f, s in parts.items()}, wanted)

    common = tune("M2")
    single = tune("E_only")
    for f in sorted(wanted):
        train = total(s for a, s in parts.items() if a != f)
        row = {"family": f, "alpha": common[f], "alpha_E_only": single[f], "frames": int(parts[f][0][0, 0])}
        coeffs = {}
        for m, idx in ids.items():
            alpha = single[f] if m == "E_only" else common[f]
            w = fit(subset(train, idx), alpha)
            row["r2_" + m] = score(subset(parts[f], idx), w)
            coeffs[m] = idx, w
        for k, (a, b) in EFFECTS.items():
            row["gain_" + k] = row["r2_" + a] - row["r2_" + b]
        yield f, row, coeffs, train


def slopes(train, w, loc):
    xx = train[0]
    norm = np.sqrt(np.maximum(0, xx.diagonal()[loc] - xx[0, loc] ** 2 / xx[0, 0]))
    return w[:, 0] * norm / np.sqrt(sst(train))


def speech():
    """Score all 12 layers of each cached network using the shared acoustic design."""
    require("extract")
    data, cols = design()
    scores, clips = [], []
    for name in LAYERS:
        with h5py.File(OLD / "cache" / f"{name}.h5", "r") as h:
            if h.attrs["model"] != name or set(h) != set(data):
                raise ValueError(f"Unexpected checkpoint or clip set in {h.filename}")
            for layer in range(1, 13):
                print(name, layer, flush=True)
                pieces = {}
                for a, (_, i, x) in data.items():
                    # Map time-aligned cached activations to the original 50 Hz
                    # acoustic centers. No interpolation of the acoustic features.
                    pos = i - CENTER_DELAY * HZ
                    lo = np.floor(pos).astype(int)
                    if lo[0] < 50 or lo[-1] + 1 >= h[a].shape[1] - 50 or not (np.diff(lo) == 1).all():
                        raise ValueError(f"Network support mismatch for {a}")
                    y0 = h[a][layer - 1, lo[0] : lo[-1] + 2].astype(float)
                    y = y0[:-1] + (pos - lo)[:, None] * np.diff(y0, axis=0)
                    if y.shape != (len(i), 768) or not np.isfinite(y).all() or np.var(y, axis=0).sum() < 1.0e-10:
                        raise ValueError(f"Check {name} layer {layer}, {a}")
                    pieces[a] = moments(x, y)
                parts = {
                    f: total(s for a, s in pieces.items() if data[a][0] == f)
                    for f in sorted({v[0] for v in data.values()})
                }
                for f, row, coef, _ in models(parts, cols, parts.keys()):
                    scores.append(dict(network=name, layer=layer, **row))
                    for a, s in pieces.items():
                        if data[a][0] != f:
                            continue
                        one = {}
                        for m, (idx, w) in coef.items():
                            one["r2_" + m] = score(subset(s, idx), w)
                        for k, (j, i) in EFFECTS.items():
                            one["gain_" + k] = one["r2_" + j] - one["r2_" + i]
                        clips.append(dict(network=name, layer=layer, family=f, clip=a, alpha=row["alpha"], **one))
    pd.DataFrame(clips).to_csv(OUT / "network_clip_qc.csv", index=False)
    pd.DataFrame(scores).to_csv(OUT / "layer_scores.csv", index=False)


def shifted_terms(y, p, shifts):
    """Masked sufficient statistics of y versus roll(p,shift), rotating within this clip."""
    ok = np.isfinite(y)
    y = np.where(ok, y, 0.0)

    def cross(a, b):
        z = np.fft.rfft(a) * np.conj(np.fft.rfft(b))
        return np.fft.irfft(z, n=len(y))[shifts % len(y)]

    return (ok.sum(), y.sum(), y @ y, cross(ok, p), cross(ok, p * p), cross(y, p))


def shifted_r2(terms):
    n, y, yy, p, pp, yp = terms
    variance = (yy - y * y / n) * (pp - p * p / n)
    if np.any(variance <= 0):
        raise ValueError("Constant signal or prediction in shift test")
    return np.clip((yp - y * p / n) ** 2 / variance, 0.0, 1.0)


def envelope_gain_curve(stats, clips, w, offsets):
    """Split each r² across lags before subtracting the shifted baseline.

    With C = total centered cross-product and V = product of centered energies,
    each lag contributes C_lag * C / V. The contributions sum to C² / V.
    """
    n, sy, yy, sp, pp, yp = stats
    factor = (yp - sy * sp / n) / ((yy - sy * sy / n) * (pp - sp * sp / n))
    factor[1:] *= -1 / (len(factor) - 1)
    result = np.zeros(len(LAGS))
    for a, x, y in clips:
        centered = np.where(np.isfinite(y), y - sy / n, 0.0)
        by_offset = np.bincount(offsets[a], weights=factor, minlength=len(y))
        # Rotate predictions within this clip and keep the target mask fixed.
        target = np.fft.irfft(np.fft.rfft(centered) * np.conj(np.fft.rfft(by_offset)), n=len(y))
        result += (target @ x[:, 1:]) * w[1:, 0]
    return result


def shifts(data, count, seed):
    rng = np.random.default_rng(seed)
    # Zero = actual alignment. Same random offsets for every electrode and listener.
    return {a: np.r_[0, rng.integers(2 * HZ, len(i) - 2 * HZ + 1, count)] for a, (_, i, _) in data.items()}


def screen(data, ys, cols, offsets):
    """Only training families vote. Scan 0–400 ms, excluding anticipatory lags."""
    fam = sorted({v[0] for v in data.values()})
    p = np.ones((len(fam), next(iter(ys.values())).shape[1]))
    lag = np.arange(round(0.4 * HZ) + 1)
    now = cols["E"][np.where(LAGS == 0)[0][0]]
    for j in range(p.shape[1]):
        by = {}
        for a, (f, _, x) in data.items():
            y = ys[a][:, j].copy()
            if np.isfinite(y).mean() < 0.8 or np.nanstd(y) < 1.0e-8:
                continue
            y[: lag.max()] = np.nan
            # Correlations at all circular offsets in O(n log n).
            r2 = shifted_r2(shifted_terms(y, x[:, now], np.arange(len(y))))
            values = r2[(offsets[a][:, None] + lag) % len(r2)]
            by.setdefault(f, []).append(values)
        by = {f: np.mean(v, axis=0) for f, v in by.items()}
        for k, test in enumerate(fam):
            train = [v for f, v in by.items() if f != test]
            if len(train) >= 5:
                stat = np.mean(train, axis=0).max(1)
                p[k, j] = np.mean(stat >= stat[0])
    return fam, p, false_discovery_control(p, axis=1, method="bh")


def subjects(data):
    audit = pd.read_csv(OUT / "alignment_audit.csv")
    pairs = pd.read_csv(OUT / "pairs_used.csv", keep_default_na=False)
    for sub, tab in pairs.groupby("subject"):
        tab = tab.sort_values("pair")
        heard = audit[(audit.subject == sub) & audit.include_in_fit].audio
        local = {a: data[a] for a in heard}
        if len(local) != (11 if sub == "sub011" else 12):
            raise ValueError(f"{sub} missing natural clips")
        ys, original = {}, {}
        for a, (_, i, _) in local.items():
            with np.load(CACHE / f"{sub}_{a}.npz") as z:
                if not np.array_equal(z["pairs"], tab[["first", "second"]].to_numpy(str)) or z["y"].shape != (
                    len(i),
                    len(tab),
                ):
                    raise ValueError(f"{sub} {a} stale HFA")
                ys[a], original[a] = z["y"].astype(float), z["original"].astype(float)
        yield sub, tab, local, ys, original


def alternate(parts, wanted, name):
    alpha = choose(parts, wanted)
    for f in sorted(wanted):
        train = total(v for a, v in parts.items() if a != f)
        w = fit(train, alpha[f])
        row = {"alpha_" + name: alpha[f]}
        row["r2_" + name] = score(parts[f], w)
        yield f, row, slopes(train, w[1:], np.arange(1, len(w)))


def curve(meta, f, key, v):
    return dict(meta, family=f, feature=key, **dict(zip(MS, v)))


def pair(meta, data, ys, original, cols, bank, eligible, offsets):
    j = meta["pair"]
    main, alt, control, clips = {}, {}, {}, {}
    eid = np.r_[0, cols["E"]]
    for a, (f, _, x) in data.items():
        y = ys[a][:, j]
        keep = np.isfinite(y)
        if keep.mean() < 0.8 or np.nanstd(y) < 1.0e-8:
            continue
        clean = x if keep.all() else x[keep]
        main.setdefault(f, []).append(moments(clean, y[keep, None]))
        alt.setdefault(f, []).append(moments(bank[a][keep], y[keep, None]))
        control.setdefault(f, []).append(moments(clean[:, eid], original[a][keep, j : j + 1]))
        clips.setdefault(f, []).append((a, x, y))
    wanted = eligible & set(main)
    if len(main) < 6 or not wanted:
        return

    def pool(d):
        return {f: total(v) for f, v in d.items()}

    extra = {f: ({}, []) for f in wanted}
    for label, variant in [("auditory", alt), ("E_15Hz", control)]:
        for f, metrics, w in alternate(pool(variant), wanted, label):
            extra[f][0].update(metrics)
            extra[f][1].append(curve(meta, f, label, w))
    parts = pool(main)
    for f, row, coef, train in models(parts, cols, wanted):
        metrics, filters = extra[f]
        row.update(metrics)
        for key, m, feature in [
            ("E_only", "E_only", "E"),
            ("E_M2", "M2", "E"),
            ("G", "M3", "G"),
            ("L", "M4", "L"),
        ]:
            idx, w = coef[m]
            loc = cols[feature]
            v = slopes(train, w[np.searchsorted(idx, loc)], loc)
            filters.append(curve(meta, f, key, v))
        # Each nonnegative score has its own nonzero chance baseline.
        gains = {}
        lag_terms = {}
        for m, (idx, w) in coef.items():
            tests = [(a, x[:, idx], y) for a, x, y in clips[f]]
            terms = total(shifted_terms(y, (x @ w)[:, 0], offsets[a]) for a, x, y in tests)
            values = shifted_r2(terms)
            if not np.isclose(values[0], row["r2_" + m], atol=1.0e-8, rtol=1.0e-8):
                raise RuntimeError(f"Shift-zero score mismatch {meta} {f} {m}")
            row["null_r2_" + m] = values[1:].mean()
            if m == "E_only":
                null = values[1:]
                row["gain_tracking"] = row["r2_E_only"] - row["null_r2_E_only"]
                gains["gain_tracking"] = envelope_gain_curve(terms, tests, w, offsets)
            else:
                row["above_null_" + m] = row["r2_" + m] - row["null_r2_" + m]
                if m in ("M3", "M4"):
                    lag_terms[m] = score(subset(parts[f], idx), w, by_lag=True)
        gains["gain_L-G"] = lag_terms["M4"] - lag_terms["M3"]
        for key, v in gains.items():
            if not np.isfinite(v).all() or abs(v.sum() - row[key]) > 1.0e-7:
                raise ValueError(f"Failed Δr² reconstruction {meta} {f} {key}")
        by_time = [curve(meta, f, key, v) for key, v in gains.items()]
        yield dict(meta, **row), filters, null, by_time


def neural():
    """Select pairs in training folds, score held-out families, and save the lag terms."""
    data, cols = design()
    bank = {}
    for a, (_, i, _) in data.items():
        with np.load(CACHE / f"{a}.npz") as z:
            bank[a] = np.c_[np.ones(len(i)), z["features"][i[:, None] - LAGS, 35]]
    test_shift = shifts(data, N_SHIFT, SEED + 1)
    train_shift = shifts(data, SCREEN_SHIFTS, SEED)
    rows, curves, nulls, qc, gains = [], [], [], [], []
    for sub, tab, local, ys, original in subjects(data):
        fam, p, q = screen(local, ys, cols, train_shift)
        print(sub, "screened", len(tab), "responsive in any fold", sum((q < 0.05).any(0)), flush=True)
        for item in tab.itertuples():
            meta = {"subject": sub, "pair": item.pair, "roi": item.roi}
            wanted = set()
            for k, f in enumerate(fam):
                passed = q[k, item.pair] < 0.05
                qc.append(dict(meta, family=f, p=p[k, item.pair], q=q[k, item.pair], selected=passed))
                if passed:
                    wanted.add(f)
            if wanted:
                for row, waves, null, by_time in pair(meta, local, ys, original, cols, bank, wanted, test_shift):
                    rows.append(row)
                    curves.extend(waves)
                    nulls.append(null)
                    gains.extend(by_time)
        print("Total scored pair-folds", len(rows), flush=True)
    screened = pd.DataFrame(qc, columns=["subject", "pair", "roi", "family", "p", "q", "selected"])
    screened.to_csv(OUT / "screen_qc.csv", index=False)
    scored = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["subject", "pair", "family"])
    audit = pd.read_csv(OUT / "alignment_audit.csv")
    coverage = audit.groupby("subject").agg(presentations=("audio", "size"), natural=("include_in_fit", "sum"))
    coverage["candidate_pairs"] = screened.groupby("subject").pair.nunique()
    coverage["passed_any_fold"] = screened[screened.selected.eq(True)].groupby("subject").pair.nunique()
    coverage["scored_pairs"] = scored.groupby("subject").pair.nunique()
    coverage["scored_families"] = scored.groupby("subject").family.nunique()
    coverage = coverage.fillna(0).astype(int)
    coverage["included"] = coverage.scored_families >= 4
    coverage.to_csv(OUT / "coverage.csv")
    print(coverage.to_string(), flush=True)
    if not rows:
        raise RuntimeError("No responsive neural pairs. Inspect screen_qc.csv and timing.")
    scored.to_csv(OUT / "pair_folds.csv", index_label="null_row")
    pd.DataFrame(curves).to_csv(OUT / "pair_filters.csv", index=False)
    pd.DataFrame(gains).to_csv(OUT / "pair_gains.csv", index=False)
    np.save(OUT / "shift_r2.npy", np.asarray(nulls))


def segments(x, y):
    # Keep complete non-overlapping 5 s training segments inside an artifact-free run.
    edges = np.flatnonzero(np.diff(np.r_[False, np.isfinite(y), False].astype(int)))
    step = HZ * 5
    for lo, hi in edges.reshape(-1, 2):
        for i in range(lo, hi - step + 1, step):
            yield x[i : i + step], y[i : i + step]


def estimate(eb, blocks):
    x, y = [np.stack(v) for v in zip(*blocks)]
    dims = (eb.Case, eb.UTS(0, 1 / HZ, x.shape[1]))
    res = eb.boosting(
        eb.NDVar(y, dims, "HFA"),
        eb.NDVar(x, dims, "Envelope"),
        LAGS[0] / HZ,
        (LAGS[-1] + 1) / HZ,
        partitions=4,
        error="l2",
        scale_data=True,
    )
    if not np.allclose(res.h.time.times, LAGS / HZ):
        raise ValueError("Unexpected Eelbrain lag convention")
    return res.h.x


def boost():
    """Optional E-only estimator check on the same held-out samples."""
    try:
        import eelbrain as eb
    except ImportError as exc:
        raise RuntimeError(
            "Optional comparison requires Eelbrain. See README.md for the interpreter setting."
        ) from exc
    eb.configure(n_workers=1)
    print("Eelbrain", eb.__version__, flush=True)
    cv = pd.read_csv(OUT / "pair_folds.csv")
    audit = pd.read_csv(OUT / "alignment_audit.csv")
    families = stories().set_index("audio").family.to_dict()
    acoustics = {}
    for a in families:
        with np.load(CACHE / f"{a}.npz") as z:
            acoustics[a] = z["ticks"], z["features"][:, 32]
    rows = []
    for sub, table in cv.groupby("subject"):
        ys = {}
        for a in audit[(audit.subject == sub) & audit.include_in_fit].audio:
            with np.load(CACHE / f"{sub}_{a}.npz") as z:
                ys[a] = z["y"].astype(float)
        for pair, d in table.groupby("pair"):
            chunks, tests = {}, {}
            for a, y in ys.items():
                i, x = acoustics[a]
                v = y[:, pair]
                ok = np.isfinite(v)
                if ok.mean() < 0.80 or np.nanstd(v) < 1.0e-8:
                    continue
                f = families[a]
                chunks.setdefault(f, []).extend(segments(x[i], v))
                tests.setdefault(f, []).append((x[i[ok, None] - LAGS], v[ok]))
            for row in d.itertuples():
                blocks = [b for f, items in chunks.items() if f != row.family for b in items]
                if len(blocks) < 8:
                    raise ValueError(f"Insufficient clean training blocks for {sub} {pair}")
                w = estimate(eb, blocks)
                x, y = (np.concatenate(v) for v in zip(*tests[row.family]))
                if len(y) != row.frames:
                    raise ValueError("Ridge and Eelbrain must use identical held-out frames")
                pred = x @ w
                # A zero kernel predicts a constant. Leave its correlation undefined.
                r2 = np.corrcoef(pred, y)[0, 1] ** 2 if pred.std() > 1.0e-12 else np.nan
                rows.append(
                    dict(
                        subject=sub,
                        pair=pair,
                        family=row.family,
                        train_blocks=len(blocks),
                        r2_ridge=row.r2_E_only,
                        r2_boost=r2,
                        **dict(zip(MS, w)),
                    )
                )
        print(sub, "total folds", len(rows), flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "eelbrain_folds.csv", index=False)


if __name__ == "__main__":
    actions = {"neural": neural, "speech": speech, "boost": boost}
    actions[sys.argv[1]]()
