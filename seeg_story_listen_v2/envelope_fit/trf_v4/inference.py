"""Group inference for squared prediction scores, their differences, TRFs and gain trajectories."""

from functools import lru_cache
from itertools import combinations, pairwise

import numpy as np
import pandas as pd
from scipy.stats import t as student
from trf import EFFECTS, LAYERS, MODELS, MS, N_SHIFT, OUT, SEED

CONTRASTS = ["gain_tracking", "gain_E", "gain_G", "gain_L", "gain_L-G"]
LAG_EFFECTS = ["gain_tracking", "gain_L-G"]

FORM = 0.10
FINAL = 0.05
MIN_N = 6  # Smallest possible two-sided p for 5 sign-symmetric units is 2/32.
CLUSTER_COLUMNS = [
    "roi",
    "feature",
    "n",
    "cluster_id",
    "start_ms",
    "end_ms",
    "samples",
    "direction",
    "mass",
    "t_cut",
    "patterns",
    "p_fwer",
    "significant",
]


def holm(table, family):
    """Step-down adjustment within named families, retaining the original p for auditing."""
    d = table.rename(columns={"p": "p_raw"}).copy()
    d["test_family"] = family
    d["p_holm"] = np.nan
    d["family_size"] = 0
    eligible = (d.n >= MIN_N) & d.p_raw.notna()
    for _, group in d[eligible].groupby("test_family"):
        v = group.p_raw.sort_values()
        d.loc[v.index, "p_holm"] = np.minimum(1, np.maximum.accumulate(v.values * np.arange(len(v), 0, -1)))
        d.loc[v.index, "family_size"] = len(v)
    d["significant"] = d.p_holm < FINAL
    return d


def scores(x):
    """T statistics for all sign patterns, fixing one sign by two-sided symmetry."""
    n = len(x)
    # Scale each column to avoid loss of precision for small coefficients.
    scale = np.max(abs(x), axis=0)
    x = x / np.where(scale > 0, scale, 1.0)
    bits = (np.arange(1 << (n - 1))[:, None] >> np.arange(n)) & 1
    sums = (1.0 - 2.0 * bits) @ x
    ss = n * (x * x).sum(0)
    den = np.sqrt(np.maximum(ss - sums * sums, 0.0))
    # Constant nonzero columns have infinite t. Cap only this degenerate case.
    return np.sqrt(n - 1) * sums / np.maximum(den, 1.0e-12)


def max_mass(t, cut):
    """Maximum absolute sum of t over consecutive supra-threshold bins of ONE sign."""
    peak = np.zeros(len(t))
    previous = np.zeros(len(t))
    for v in t.T:
        run = np.where(abs(v) > cut, v, 0.0)
        run += np.where(previous * run > 0, previous, 0.0)
        np.maximum(peak, abs(run), out=peak)
        previous = run
    return peak


def runs(v, cut):
    sign = np.where(abs(v) > cut, np.sign(v), 0)
    edges = np.flatnonzero(np.diff(np.r_[0, sign, 0]))
    for begin, end in pairwise(edges):
        if sign[begin]:
            yield begin, end


def local_index(global_bits, places):
    """Map a global sign assignment to this ROI, respecting missing listeners."""
    bits = (global_bits[:, None] >> places) & 1
    bits ^= bits[:, [-1]]
    return bits[:, :-1] @ (1 << np.arange(len(places) - 1))


def cluster_test(curves, ms):
    """curves maps (ROI, feature) to listener-by-time DataFrames. No spatial merging."""
    ms = np.asarray(ms, int)
    if len(ms) < 2 or np.diff(ms)[0] <= 0 or not (np.diff(ms) == np.diff(ms)[0]).all():
        raise ValueError("Lag grid must be contiguous and uniformly spaced")
    tested = {k: w for k, w in curves.items() if len(w) >= MIN_N}
    subjects = sorted({s for x in tested.values() for s in x.index})
    if len(subjects) > 18:
        raise ValueError("This exhaustive implementation supports the 18-listener cohort")
    patterns = np.arange(1 << (len(subjects) - 1)) if subjects else np.array([], int)
    null = np.zeros(len(patterns))
    candidates, rows = [], []
    for (roi, feature), frame in curves.items():
        if not frame.index.is_unique or not np.array_equal(np.asarray(frame.columns, int), ms):
            raise ValueError("Expected one trajectory per listener on the given lag grid")
        w = frame.sort_index()
        x = w.to_numpy(float)
        n = len(x)
        if not n or not np.isfinite(x).all():
            raise ValueError("Incomplete trajectory")
        result = pd.DataFrame(
            {
                "roi": roi,
                "feature": feature,
                "ms": ms,
                "n": n,
                "mean": x.mean(0),
                "tested": n >= MIN_N,
                "t": np.nan,
                "cluster_id": 0,
                "cluster_p_fwer": np.nan,
            }
        )
        if n >= 2:
            rng = np.random.default_rng(SEED)
            sample = rng.integers(n, size=(10000, n))
            boot = x[sample].mean(1)
            result["lo"], result["hi"] = np.percentile(boot, [2.5, 97.5], axis=0)
        else:
            result["lo"], result["hi"] = np.nan, np.nan
        rows.append(result)
        if n < MIN_N:
            continue
        stat = scores(x)
        cut = student.ppf(1 - FORM / 2, n - 1)
        observed = stat[0]
        result["t"] = observed
        places = np.array([subjects.index(s) for s in w.index])
        index = local_index(patterns, places)
        np.maximum(null, max_mass(stat, cut)[index], out=null)
        for start, stop in runs(observed, cut):
            tag = len(candidates) + 1
            result.loc[start : stop - 1, "cluster_id"] = tag
            candidates.append(
                {
                    "roi": roi,
                    "feature": feature,
                    "n": n,
                    "cluster_id": tag,
                    "start_ms": ms[start],
                    "end_ms": ms[stop - 1],
                    "samples": stop - start,
                    "direction": "positive" if observed[start] > 0 else "negative",
                    "mass": abs(observed[start:stop].sum()),
                    "t_cut": cut,
                    "patterns": len(null),
                }
            )
    clusters = pd.DataFrame(candidates, columns=CLUSTER_COLUMNS)
    if candidates:
        # The all-positive observed pattern is included. Count ties conservatively.
        clusters["p_fwer"] = [np.mean(null >= mass - 1.0e-10 * max(1, mass)) for mass in clusters.mass]
        clusters["significant"] = clusters.p_fwer < FINAL
    if not rows:
        return pd.DataFrame(), clusters
    values = pd.concat(rows, ignore_index=True)
    if candidates:
        values["cluster_p_fwer"] = values.cluster_id.map(clusters.set_index("cluster_id").p_fwer)
    values["in_significant_cluster"] = values.cluster_p_fwer < FINAL
    return values, clusters


def trajectories(t, ms):
    """Average pairs within listener-family, then families within listener."""
    cols = [str(m) for m in ms]
    curves = {}

    def add(roi, frame):
        fam = frame.groupby(["subject", "family", "feature"])[cols].mean()
        people = fam.groupby(level=[0, 2]).mean()
        for feature in people.index.get_level_values("feature").unique():
            curves[roi, feature] = people.xs(feature, level="feature")
        curves[roi, "L-G"] = curves[roi, "L"] - curves[roi, "G"]

    add("ALL", t)
    for roi, group in t.groupby("roi"):
        add(roi, group)
    return curves


@lru_cache(maxsize=18)
def signs(n):
    # Symmetry makes half the patterns sufficient for a two-sided test.
    a = np.arange(2 ** (n - 1))[:, None]
    return 1.0 - 2.0 * ((a >> np.arange(n)) & 1)


def describe(x, test=True):
    """One value per independent unit. No p value for a single unit."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    r = {"n": n, "mean": x.mean() if n else np.nan, "p": np.nan}
    r.update(lo=np.nan, hi=np.nan)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite score")
    if n >= 2:
        scale = max(abs(x).max(), 1.0e-30)
        u = x / scale
        if test and n >= MIN_N:
            r["p"] = np.mean(abs(signs(n) @ u) >= abs(u.sum()) - 1.0e-12)
        b = np.random.default_rng(SEED).choice(x, (10000, n)).mean(1)
        r["lo"], r["hi"] = np.percentile(b, [2.5, 97.5])
    return r


def regional(d, pairs, dest):
    # Individual pairs are descriptive. Inferential units are listeners.
    points = d.groupby(["subject", "pair"])[CONTRASTS].mean().reset_index()
    pts = points.melt(id_vars=["subject", "pair"], var_name="effect", value_name="mean")
    pts.merge(pairs, on=["subject", "pair"], validate="many_to_one").to_csv(dest / "electrodes.csv", index=False)
    within, between, series = [], [], {}
    for roi, candidates in pairs.groupby("roi"):
        x = d[d.roi == roi]
        fam = x.groupby(["subject", "family"])[CONTRASTS].mean()
        listeners = fam.groupby(level=0).mean()
        for k in CONTRASTS:
            within.append(
                dict(
                    roi=roi,
                    effect=k,
                    anatomical_n=candidates.subject.nunique(),
                    pairs=x[["subject", "pair"]].drop_duplicates().shape[0],
                    **describe(listeners[k]),
                )
            )
        if len(listeners):
            series[roi] = fam
    # Within each listener, compare the very same test families in both regions.
    for a, b in combinations(series, 2):
        delta = (series[a] - series[b]).dropna()
        matched = delta.groupby(level=0).mean()
        for k in CONTRASTS:
            between.append(dict(first=a, second=b, effect=k, shared_folds=len(delta), **describe(matched[k])))
    cols = ["first", "second", "effect", "shared_folds", "n", "mean", "p", "lo", "hi"]
    holm(pd.DataFrame(within), "region_tests").to_csv(dest / "region_tests.csv", index=False)
    holm(pd.DataFrame(between, columns=cols), "between_regions").to_csv(dest / "between_regions.csv", index=False)


def cohorts(cv):
    count = cv.groupby("subject").family.nunique()
    subjects = count[count >= 4].index.tolist()
    if len(subjects) < 2:
        raise ValueError("Fewer than two listeners have four scored families")
    yield OUT / "full", subjects, ""
    # The completed V3 run identified the historical Fig. 1g point as sub008.
    if "sub008" in subjects and len(subjects) > 2:
        yield OUT / "sensitivity", [s for s in subjects if s != "sub008"], "sub008"


def shift_test(d, people, nulls, dest):
    # Replicate b always uses the same offset for one clip across all listeners and pairs.
    listener = []
    for _, subject in d.groupby("subject"):
        by_family = [nulls[g.null_row].mean(0) for _, g in subject.groupby("family")]
        listener.append(np.mean(by_family, axis=0))
    dist = np.mean(listener, axis=0)
    observed = people.r2_E_only.mean()
    if not np.isclose(dist.mean(), people.null_r2_E_only.mean(), atol=1e-10):
        raise ValueError("Inconsistent null averaging")
    pd.DataFrame({"shifted_r2": dist}).to_csv(dest / "shift_distribution.csv", index=False)
    row = {
        "n": len(people),
        "observed_r2": observed,
        "null_mean_r2": dist.mean(),
        "null_lo": np.percentile(dist, 2.5),
        "null_hi": np.percentile(dist, 97.5),
        "draws": len(dist),
        "diagnostic_p_upper": (1 + (dist >= observed).sum()) / (len(dist) + 1),
    }
    pd.DataFrame([row]).to_csv(dest / "shift_test.csv", index=False)


def temporal(weights, gains, scores, dest):
    # Correct across all TRFs jointly. No ROI selection occurs before either test.
    curves = trajectories(weights, MS)
    est, clusters = cluster_test(curves, MS)
    clusters.to_csv(dest / "trf_clusters.csv", index=False)
    est[est.roi == "ALL"].to_csv(dest / "filters.csv", index=False)
    est[est.roi != "ALL"].to_csv(dest / "region_filters.csv", index=False)

    decomposition = {}
    for (roi, feature), g in gains.groupby(["roi", "feature"]):
        v = g.groupby(["subject", "family"])[MS].mean().groupby(level=0).mean()
        x = scores[scores.roi == roi].groupby(["subject", "family"])[feature].mean().groupby(level=0).mean()
        if not v.index.equals(x.index) or not np.allclose(v.sum(axis=1), x, atol=1.0e-7, rtol=0):
            raise ValueError(f"Gain curve mismatch for {roi} {feature}")
        decomposition[roi, feature] = v
    est, clusters = cluster_test(decomposition, MS)
    est.to_csv(dest / "gain_by_lag.csv", index=False)
    clusters.to_csv(dest / "gain_clusters.csv", index=False)


def booster(dest, subjects):
    table = pd.read_csv(OUT / "eelbrain_folds.csv")
    matched = table[table.subject.isin(subjects)].dropna(subset=["r2_boost"])
    v = matched.groupby(["subject", "family"])[["r2_ridge", "r2_boost"] + MS].mean().groupby(level=0).mean()
    if len(v) < 2:
        raise ValueError("Insufficient listeners with nonconstant boosting predictions")
    v["gain_boost"] = v.r2_boost - v.r2_ridge
    v.to_csv(dest / "eelbrain_listeners.csv")
    # One paired estimator contrast. Absolute squared correlations are descriptive.
    tests = pd.DataFrame([dict(metric="gain_boost", **describe(v.gain_boost))])
    holm(tests, "boost_comparison").to_csv(dest / "eelbrain_comparison.csv", index=False)
    estimates, clusters = cluster_test({("ALL", "boost"): v[MS]}, MS)
    estimates.to_csv(dest / "eelbrain_filter.csv", index=False)
    clusters.to_csv(dest / "eelbrain_clusters.csv", index=False)


def complete(stage):
    f = OUT / (stage + ".status")
    return f.exists() and f.read_text().strip() == "COMPLETE"


def neural_tables():
    cv = pd.read_csv(OUT / "pair_folds.csv")
    weights = pd.read_csv(OUT / "pair_filters.csv")
    gains = pd.read_csv(OUT / "pair_gains.csv")
    pairs = pd.read_csv(OUT / "pairs_used.csv", keep_default_na=False)
    nulls = np.load(OUT / "shift_r2.npy")
    if (
        nulls.shape != (len(cv), N_SHIFT)
        or not np.array_equal(cv.null_row, np.arange(len(cv)))
        or not np.allclose(nulls.mean(1), cv.null_r2_E_only)
        or (nulls < 0).any()
        or (nulls > 1).any()
    ):
        raise ValueError("Stale or invalid squared-correlation null")
    for table, features in [
        (weights, {"E_only", "E_M2", "G", "L", "auditory", "E_15Hz"}),
        (gains, set(LAG_EFFECTS)),
    ]:
        keys = ["subject", "pair", "family", "roi"]
        if (
            set(table.feature) != features
            or len(table) != len(features) * len(cv)
            or table.duplicated(keys + ["feature"]).any()
            or len(table.merge(cv[keys], on=keys, validate="many_to_one")) != len(table)
        ):
            raise ValueError("Saved gains or filters do not match the current held-out samples")
    cv["gain_auditory_vs_E"] = cv.r2_auditory - cv.r2_E_only
    cv["gain_clean_vs_15Hz"] = cv.r2_E_only - cv.r2_E_15Hz
    metrics = [m for m in cv if m.startswith(("gain_", "above_null_", "r2_", "null_r2_"))]
    for dest, subjects, excluded in cohorts(cv):
        dest.mkdir(exist_ok=True)
        d = cv[cv.subject.isin(subjects)]
        family = d.groupby(["subject", "family"])[metrics].mean()
        people = family.groupby(level=0).mean()
        family.to_csv(dest / "listener_families.csv")
        people.to_csv(dest / "listener_scores.csv")
        shift_test(d, people, nulls, dest)
        # Never sign-flip uncentered, nonnegative squared correlations against zero.
        absolute = ["above_null_" + m for m in MODELS]
        checks = ["gain_auditory_vs_E", "gain_clean_vs_15Hz"]
        groups = {"group_contrasts": CONTRASTS, "models_vs_shift": absolute, "diagnostics": checks}
        tests = []
        for name, items in groups.items():
            rows = [dict(effect=k, **describe(people[k])) for k in items]
            tests.append(holm(pd.DataFrame(rows), name))
        group = pd.concat(tests, ignore_index=True).set_index("effect")
        group.to_csv(dest / "group_tests.csv")
        scores = []
        for model in ["E_only", *MODELS]:
            key = "gain_tracking" if model == "E_only" else "above_null_" + model
            observed = describe(people["r2_" + model], test=False)
            scores.append(
                {
                    "model": model,
                    "n": observed["n"],
                    "mean_r2": observed["mean"],
                    "lo": observed["lo"],
                    "hi": observed["hi"],
                    "mean_shifted_r2": people["null_r2_" + model].mean(),
                    "gain_vs_shift": group.loc[key, "mean"],
                    "p_holm": group.loc[key, "p_holm"],
                    "test_family": group.loc[key, "test_family"],
                }
            )
        pd.DataFrame(scores).to_csv(dest / "group_scores.csv", index=False)
        regional(d, pairs[pairs.subject != excluded], dest)
        temporal(weights[weights.subject.isin(subjects)], gains[gains.subject.isin(subjects)], d, dest)
        if complete("boost"):
            booster(dest, subjects)
        print(dest.name, len(people), "listeners", flush=True)


def networks():
    d = pd.read_csv(OUT / "layer_scores.csv")
    metrics = ["r2_" + k for k in [*MODELS, "E_only"]] + ["gain_" + k for k in EFFECTS]
    keys = ["network", "family", "layer"]
    if (
        set(d.network) != set(LAYERS)
        or set(d.layer) != set(range(1, 13))
        or d.family.nunique() != 8
        or len(d) != 192
        or d.duplicated(keys).any()
        or not np.isfinite(d[metrics]).all().all()
    ):
        raise ValueError("Incomplete speech network scores")
    d["block"] = (d.layer - 1) // 4 + 1
    rows = []
    for field in ("layer", "block"):
        for index, group in d.groupby(field):
            for k in metrics:
                a = group.groupby(["family", "network"])[k].mean().unstack()
                a["difference"] = a.HuBERT - a.wav2vec2
                for net in a:
                    test = k.startswith("gain_") or net == "difference"
                    rows.append(dict(network=net, effect=k, field=field, index=index, **describe(a[net], test)))
    t = pd.DataFrame(rows)
    t = holm(t, np.where(t.effect == "gain_L-G", "network_preference", "network_diagnostics"))
    for field, filename in [("layer", "layer_summary"), ("block", "depth_tests")]:
        tab = t[t.field == field].drop(columns="field").rename(columns={"index": field})
        tab.to_csv(OUT / (filename + ".csv"), index=False)
    diagnostics = []
    for (name, layer), g in d.groupby(["network", "layer"]):
        for f in g.family:
            others = g.loc[g.family != f, "gain_L-G"]
            diagnostics.append(
                {
                    "network": name,
                    "layer": layer,
                    "omitted": f,
                    "mean_all": g["gain_L-G"].mean(),
                    "mean_without": others.mean(),
                    "shift": others.mean() - g["gain_L-G"].mean(),
                }
            )
    pd.DataFrame(diagnostics).to_csv(OUT / "network_influence.csv", index=False)


if __name__ == "__main__":
    if complete("speech"):
        networks()
    neural_tables()
