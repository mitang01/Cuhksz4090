"""Group inference for squared prediction scores, their differences, TRFs and gain trajectories."""

import os
from functools import lru_cache
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from scipy.stats import t as student

HOME = Path(os.environ.get("TRF_HOME", Path(__file__).resolve().parents[1]))
V2, V3, V4 = (HOME / f"results_v{j}" for j in [2, 3, 4])
OUT = Path(os.environ.get("V5_OUT", HOME / "results_v5"))
RAW = Path(os.environ.get("STORY_ROOT", "/share/workspace3/ieeg/seeg/story_listen_v2"))
MS = np.arange(-100, 501, 20)
OLD_MS = np.arange(0, 401, 20)
LAYERS = ("HuBERT", "wav2vec2")
SEED = 1216
KEYS = ["subject", "pair", "roi", "family"]
TARGET = "gain_L-G"
MODELS = ["M1", "M2", "M3", "M4"]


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
    within = holm(pd.DataFrame(within), "region_tests")
    between = holm(pd.DataFrame(between, columns=cols), "between_regions")
    for name, frame in [("region_tests", within), ("between_regions", between)]:
        # The complete V4 family is unchanged. Show both tests and state which controls which error rate.
        ok = frame.p_raw.notna()
        frame["q_bh"] = np.nan
        if ok.any():
            frame.loc[ok, "q_bh"] = false_discovery_control(frame.loc[ok, "p_raw"].to_numpy(), method="bh")
        frame["exploratory_fdr05"] = frame.q_bh < FINAL
        frame = frame.rename(columns={"significant": "holm_fwer05"})
        frame.to_csv(dest / (name + ".csv"), index=False)
        previous = V4 / dest.name / (name + ".csv")
        if previous.is_file():
            keys = ["roi", "effect"] if name == "region_tests" else ["first", "second", "effect"]
            original = pd.read_csv(previous).set_index(keys).sort_index()
            actual = frame.set_index(keys).sort_index()
            fields = ["n", "mean", "p_raw", "p_holm"]
            if not original.index.equals(actual.index) or not np.allclose(
                original[fields], actual[fields], atol=1e-10, equal_nan=True
            ):
                raise ValueError(f"Disagreement with archived V4 {name} estimates. Check the input run.")


def cohorts(cv):
    count = cv.groupby("subject").family.nunique()
    subjects = count[count >= 4].index.tolist()
    if len(subjects) < 2:
        raise ValueError("Fewer than two listeners have four scored families")
    yield OUT / "full", subjects, ""
    # The completed V3 run identified the historical Fig. 1g point as sub008.
    if "sub008" in subjects and len(subjects) > 2:
        yield OUT / "sensitivity", [s for s in subjects if s != "sub008"], "sub008"


def v2_filters(dest, subjects):
    """Use actual V2 slopes. An aggregate archive supports the original full-cohort marks only."""
    old = pd.read_csv(V2 / "filters.csv").assign(roi="ALL")
    ref = pd.concat([old, pd.read_csv(V2 / "region_filters.csv")], ignore_index=True)
    ref = ref[ref.feature.isin(["E", "G", "L"])].copy()
    matches = pd.read_csv(V2 / "pair_coverage.csv").query("folds>0")
    if set(matches.subject) != (set(subjects) | ({"sub008"} if dest.name == "sensitivity" else set())):
        raise ValueError("The V2 and V4 eligible listener sets differ.")
    if not (ref[ref.roi == "ALL"].n == matches.subject.nunique()).all():
        raise ValueError("Inconsistent V2 cohort size")
    cache = V2 / "cache/trf.csv"
    if not cache.exists():
        print("V2 pair-level cache not found. Only archived, corrected V2 ticks are available.", flush=True)
        if dest.name == "sensitivity":
            print("No V2 pair filters available locally for the leave-one-listener-out curves.")
            ref = ref.iloc[:0].copy()
        ref["in_significant_cluster"] = False
        ref["cluster_id"] = 0
        ref["test"] = "archived_max"
        ref["archived_adjusted_p"] = ref.p_corrected.where(ref.roi != "ALL", ref.p_max)
        ref.to_csv(dest / "filters.csv", index=False)
        pd.DataFrame(columns=CLUSTER_COLUMNS).to_csv(dest / "trf_clusters.csv", index=False)
        return
    # V2 uses four or more families per listener within each region.
    weights = pd.read_csv(cache)
    weights = weights[weights.feature.isin(["E", "G", "L"]) & weights.subject.isin(subjects)]
    if weights.duplicated(KEYS + ["feature"]).any() or (weights.groupby(KEYS).size() != 3).any():
        raise ValueError("Incomplete V2 cache/trf.csv")
    coverage = pd.read_csv(V2 / "pair_coverage.csv")
    coverage = coverage[(coverage.folds > 0) & coverage.subject.isin(subjects)]
    counts = weights[weights.feature == "E"].groupby(KEYS[:3]).size()
    if not counts.sort_index().equals(coverage.set_index(KEYS[:3]).folds.sort_index()):
        raise ValueError("V2 TRF and pair coverage disagree")
    cols = list(map(str, OLD_MS))
    curves = {}
    for roi, frame in [("ALL", weights), *weights.groupby("roi")]:
        z = frame.groupby(["subject", "feature", "family"])[cols].mean()
        z = z[z.groupby(level=[0, 1])[cols[0]].transform("size") >= 4].groupby(level=[0, 1]).mean()
        if z.empty or len(z) < 3 * MIN_N:
            continue
        for key in ("E", "G", "L"):
            curves[roi, key] = z.xs(key, level="feature")
        # Both predictors have amplitude units. This slope difference is distinct from a prediction gain.
        curves[roi, "L-G"] = curves[roi, "L"] - curves[roi, "G"]
    est, clusters = cluster_test(curves, OLD_MS)
    if dest.name == "full":
        # Ensure exact recovery of the old amplitudes before drawing any coefficient.
        keys = ["roi", "feature", "ms"]
        historical = ref.set_index(keys).sort_index()
        actual = est[est.feature != "L-G"].set_index(keys).sort_index()
        if not actual.index.equals(historical.index) or not np.allclose(
            actual[["n", "mean"]], historical[["n", "mean"]], rtol=0, atol=1e-10
        ):
            raise ValueError("V2 curves did not reproduce. Check results_v2/cache/trf.csv.")
        # Use V2's archived intervals on the original three curves and paired resampling on L minus G.
        est = est.set_index(keys)
        est.update(historical[["lo", "hi"]])
        est = est.reset_index()
    est["test"] = "two_stage_cluster"
    est.to_csv(dest / "filters.csv", index=False)
    clusters.to_csv(dest / "trf_clusters.csv", index=False)


def lag_contributions(dest, d, gains):
    """Retain V4's additive r² contributions on their own grid. Check every fold."""
    cols = list(map(str, MS))
    curves = {}
    for feature in LAG_EFFECTS:
        part = gains[gains.feature == feature]
        a = part.set_index(KEYS).sort_index()
        b = d.set_index(KEYS).sort_index()
        if not a.index.equals(b.index) or not np.allclose(
            a[cols].to_numpy().sum(1), b[feature], rtol=0, atol=1e-7
        ):
            raise ValueError(f"Gain reconstruction failed for {feature}")
        for roi, group in part.groupby("roi"):
            curves[roi, feature] = group.groupby(["subject", "family"])[cols].mean().groupby(level=0).mean()
    est, clusters = cluster_test(curves, MS)
    est.to_csv(dest / "gain_by_lag.csv", index=False)
    clusters.to_csv(dest / "gain_clusters.csv", index=False)


def validate_scores(data, neural=False):
    if not np.isfinite(data[["r2_" + k for k in MODELS]]).all().all():
        raise ValueError("Invalid r²")
    for col in (k for k in data if k.startswith(("r2_", "null_r2_"))):
        if not data[col].between(0, 1).all():
            raise ValueError("Invalid " + col)
    expected = {
        "gain_E": data.r2_M2 - data.r2_M1,
        "gain_G": data.r2_M3 - data.r2_M2,
        "gain_L": data.r2_M4 - data.r2_M2,
        TARGET: data.r2_M4 - data.r2_M3,
    }
    if neural:
        expected["gain_tracking"] = data.r2_E_only - data.null_r2_E_only
        for m in MODELS:
            expected["above_null_" + m] = data["r2_" + m] - data["null_r2_" + m]
    for name, diff in expected.items():
        if not np.allclose(data[name], diff, atol=1e-12, rtol=0):
            raise ValueError("Mismatched " + name)


def neural():
    cv = pd.read_csv(V4 / "pair_folds.csv")
    gains = pd.read_csv(V4 / "pair_gains.csv")
    pairs = pd.read_csv(V4 / "pairs_used.csv", keep_default_na=False)
    if cv.duplicated(KEYS).any() or not np.isfinite(pairs[["mni_x", "mni_y", "mni_z"]]).all().all():
        raise ValueError("Check V4 pairs and fold identifiers")
    validate_scores(cv, True)
    metrics = [m for m in cv if m.startswith(("gain_", "above_null_", "r2_", "null_r2_"))]
    summary = []
    for dest, subjects, excluded in cohorts(cv):
        print("Computing", dest.name, len(subjects), flush=True)
        dest.mkdir(exist_ok=True)
        d = cv[cv.subject.isin(subjects)]
        families = d.groupby(["subject", "family"])[metrics].mean()
        people = families.groupby(level=0).mean()
        people.to_csv(dest / "listener_scores.csv")
        families.to_csv(dest / "listener_families.csv")
        tests = []
        for name, items in [
            ("group_contrasts", CONTRASTS),
            ("models_vs_shift", ["above_null_" + m for m in MODELS]),
        ]:
            tab = pd.DataFrame([dict(effect=k, **describe(people[k])) for k in items])
            tests.append(holm(tab, name))
        test = pd.concat(tests, ignore_index=True).set_index("effect")
        test.to_csv(dest / "group_tests.csv")
        rows = []
        for model in ["E_only", *MODELS]:
            k = "gain_tracking" if model == "E_only" else "above_null_" + model
            row = describe(people["r2_" + model], False)
            rows.append(
                {
                    "model": model,
                    "n": row["n"],
                    "mean_r2": row["mean"],
                    "lo": row["lo"],
                    "hi": row["hi"],
                    "mean_shifted_r2": people["null_r2_" + model].mean(),
                    "gain_vs_shift": test.loc[k, "mean"],
                    "p_holm": test.loc[k, "p_holm"],
                }
            )
        pd.DataFrame(rows).to_csv(dest / "group_scores.csv", index=False)
        regional(d, pairs[pairs.subject != excluded], dest)
        lag_contributions(dest, d, gains[gains.subject.isin(subjects)])
        v2_filters(dest, subjects)
        summary.append(
            {
                "cohort": dest.name,
                "omitted": excluded,
                "n": len(people),
                "pairs": len(d.drop_duplicates(["subject", "pair"])),
                "mean_E_r2": people.r2_E_only.mean(),
                "gain_tracking": people.gain_tracking.mean(),
                "mean_L_minus_G": people[TARGET].mean(),
                "p_holm": test.loc[TARGET, "p_holm"],
            }
        )
    pd.DataFrame(summary).to_csv(OUT / "cohorts.csv", index=False)


def networks():
    """Each sign follows the same held-out family across networks and layers."""
    data = pd.read_csv(V4 / "layer_scores.csv")
    validate_scores(data)
    if (
        set(data.network) != set(LAYERS)
        or set(data.layer) != set(range(1, 13))
        or data.family.nunique() != 8
        or len(data) != 192
    ):
        raise ValueError("Incomplete V4 layer_scores.csv")
    data.to_csv(OUT / "layer_scores.csv", index=False)
    arrays = {
        net: data[data.network == net].pivot(index="family", columns="layer", values=TARGET) for net in LAYERS
    }
    arrays["difference"] = arrays["HuBERT"] - arrays["wav2vec2"]
    curves = {(name, TARGET): a for name, a in arrays.items()}
    est, clusters = cluster_test(curves, np.arange(1, 13))
    clusters.rename(columns={"roi": "network", "start_ms": "start_layer", "end_ms": "end_layer"}).to_csv(
        OUT / "layer_clusters.csv", index=False
    )
    rows, columns = [], []
    for name, a in arrays.items():
        blocks = a.T.groupby((a.columns - 1) // 4 + 1).mean().T
        for field, x in [
            ("layer", a),
            ("block", blocks),
            ("early_minus_late", pd.DataFrame({1: blocks[1] - blocks[3]})),
        ]:
            for i in x.columns:
                v = x[i].to_numpy()
                rows.append(dict(network=name, field=field, index=i, **describe(v)))
                columns.append(v)
    # Single-step max |t| for all isolated layers, depth blocks and early-minus-late comparisons.
    stat = abs(scores(np.column_stack(columns)))
    largest = stat.max(1)
    t = pd.DataFrame(rows).rename(columns={"p": "p_raw"})
    t["p_max"] = [np.mean(largest >= v - 1e-10 * max(1, v)) for v in stat[0]]
    # Keep the corresponding V4 corrections for comparison. New tests have no V4 value.
    t["v4_p_holm"] = np.nan
    for field, filename in [("layer", "layer_summary"), ("block", "depth_tests")]:
        path = V4 / (filename + ".csv")
        if path.is_file():
            prior = pd.read_csv(path)
            ix = prior[prior.effect == TARGET].set_index(["network", field])
            for i, rec in t[t.field == field].iterrows():
                match = ix.loc[(rec.network, rec["index"])]
                if abs(match["mean"] - rec["mean"]) > 1.0e-10:
                    raise ValueError("V4 network summary mismatch")
                t.at[i, "v4_p_holm"] = match.p_holm
    t["family_size"] = len(t)
    t["significant"] = t.p_max < FINAL
    for field, fname in [
        ("layer", "layer_summary"),
        ("block", "depth_tests"),
        ("early_minus_late", "depth_change"),
    ]:
        sub = t[t.field == field].drop(columns="field").rename(columns={"index": field})
        if field == "layer":
            extra = est.rename(columns={"roi": "network", "ms": "layer"})
            sub = sub.merge(
                extra[["network", "layer", "cluster_id", "cluster_p_fwer", "in_significant_cluster"]],
                on=["network", "layer"],
                validate="one_to_one",
            )
        sub.to_csv(OUT / (fname + ".csv"), index=False)


def history():
    """Historical descriptive comparison. Never substitute the old error-based R² for Pearson r²."""
    rows = []

    def save(version, metric, domain, key, n, value):
        rows.append(
            {
                "version": version,
                "source_metric": metric,
                "domain": domain,
                "name": key,
                "n": n,
                "difference_pp": 100 * value,
                "preference": "L" if value > 0 else "G" if value < 0 else "tie",
            }
        )

    for version, root in [(2, V2), (3, V3), (4, V4)]:
        if version == 3 and not (root / "pair_folds.csv").is_file():
            continue
        label = "V" + str(version)
        metric = "1 - SSE/SST" if version == 2 else "Pearson r²"
        if version == 2:
            reg = pd.read_csv(V2 / "region_tests.csv")
            for row in reg[(reg.effect == "L-G") & (reg.n > 0)].itertuples():
                save(label, metric, "region", row.roi, row.n, row.mean)
            d = pd.read_csv(root / "layer_scores.csv").query("context=='past'").copy()
            d["delta"] = d.L - d.G
        else:
            cv = pd.read_csv(root / "pair_folds.csv")
            subjects = next(cohorts(cv))[1]
            cv = cv[cv.subject.isin(subjects)].copy()
            cv["delta"] = cv.r_M4**2 - cv.r_M3**2 if version == 3 else cv[TARGET]
            for roi, sub in cv.groupby("roi"):
                v = sub.groupby(["subject", "family"]).delta.mean().groupby(level=0).mean()
                save(label, metric, "region", roi, len(v), v.mean())
            d = pd.read_csv(root / "layer_scores.csv")
            d["delta"] = d.r_M4**2 - d.r_M3**2 if version == 3 else d[TARGET]
        for (net, layer), sub in d.groupby(["network", "layer"]):
            save(label, metric, net, str(layer), len(sub), sub.delta.mean())
    pd.DataFrame(rows).to_csv(OUT / "version_comparison.csv", index=False)


if __name__ == "__main__":
    if (V4 / "pipeline.version").read_text().strip() != "native50-squared-v4":
        raise ValueError("Expected the completed 50 Hz V4 analysis.")
    for name in ["neural", "speech", "report"]:
        if (V4 / (name + ".status")).read_text().strip() != "COMPLETE":
            raise ValueError("Incomplete V4 stage " + name)
    OUT.mkdir(exist_ok=True, parents=True)
    if OUT.resolve() in {p.resolve() for p in [V2, V3, V4]}:
        raise ValueError("Choose a separate V5 destination")
    print(
        "V2 TRF mode:",
        "two-stage cluster" if (V2 / "cache/trf.csv").is_file() else "archived full-cohort max test",
    )
    neural()
    networks()
    history()
    print("V5 statistics complete")
