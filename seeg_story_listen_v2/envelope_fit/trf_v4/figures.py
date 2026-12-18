"""Plot corrected scores, temporal filters, anatomy and the additive gain decompositions."""

import json
from functools import lru_cache
from pathlib import Path
from textwrap import fill

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import itertools

import matplotlib.pyplot as plt
from inference import cohorts, complete
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as Curve
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
from scipy.io.wavfile import read
from scipy.signal import stft
from trf import HZ, LAGS, LAYERS, OUT, RAW

MS = LAGS * (1000 // HZ)
SCALE = 100  # Absolute r² in percent and gains in percentage points.
UNIT = "Δr² (pp)"
TARGET = "gain_L-G"
BRAIN = Path(__file__).resolve().parent / "brain"

BLUE, ORANGE, INK, GRAY, RULE = "#176987", "#c24d20", "#152c42", "#455f71", "#dce5ea"
PURPLE = "#6b5198"
DIVERGE = LinearSegmentedColormap.from_list("preference", [BLUE, "#f8f9f9", ORANGE])
KEY = "Two-sided Holm-adjusted tests    * p < .05    ** p < .01    *** p < .001    – fewer than six units"
BARS = "Bars mark clusters with corrected p < .05. Their extent does not establish significant individual lags. Bands give pointwise 95% intervals."
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": GRAY,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "axes.edgecolor": RULE,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.axisbelow": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "axes.titlepad": 12,
        "pdf.fonttype": 42,
    }
)


def mark(p):
    if not np.isfinite(p):
        return "–"
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def ptext(p):
    return "untested" if not np.isfinite(p) else ("Holm p < .001" if p < 0.001 else f"Holm p = {p:.3g}")


def save(fig, dest, name, lines):
    for j, line in enumerate(lines[::-1]):
        fig.text(0.057, (0.20 + 0.165 * j) / fig.get_figheight(), line, fontsize=8, color=GRAY)
    fig.savefig(dest / (name + ".pdf"), bbox_inches="tight", pad_inches=0.16)
    fig.savefig(dest / (name + ".png"), bbox_inches="tight", pad_inches=0.16, dpi=360)
    plt.close(fig)


def heading(fig, title, subtitle):
    h = fig.get_figheight()
    fig.text(0.057, 1 - 0.30 / h, title, fontsize=16, weight="bold")
    fig.text(0.057, 1 - 0.54 / h, subtitle, fontsize=9.2, color=GRAY)


def title(ax, text, axis="y"):
    ax.set_title(text, loc="left")
    if axis:
        ax.grid(axis=axis, color=RULE, lw=0.65)


def rain(ax, i, v, color, sideways=False):
    """Half violin, median/IQR with 1.5 IQR whiskers and every observation."""
    v = np.asarray(v, float)

    def xy(x, y):
        return (y, x) if sideways else (x, y)

    def line(x, y, **kw):
        ax.plot(*xy(x, y), **kw)

    if len(v) > 1 and np.ptp(v) > 1.0e-14:
        width = 0.75 * v.std(ddof=1) * len(v) ** (-0.2)
        grid = np.linspace(v.min() - 2.35 * width, v.max() + 2.35 * width, 220)
        density = np.exp(-0.5 * ((grid[:, None] - v) / width) ** 2).mean(1)
        fill = ax.fill_betweenx if not sideways else ax.fill_between
        fill(
            grid,
            i + 0.082,
            i + 0.082 + 0.305 * density / density.max(),
            facecolor=color,
            edgecolor=color,
            alpha=0.82,
            lw=0.7,
        )
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    half = 1.5 * (q3 - q1)
    lo, hi = v[v >= q1 - half].min(), v[v <= q3 + half].max()
    line([i, i], [lo, hi], color=INK, lw=0.8, zorder=3)
    ax.fill(
        *xy([i - 0.051, i + 0.051, i + 0.051, i - 0.051], [q1, q1, q3, q3]), fc="white", ec=INK, lw=0.85, zorder=4
    )
    line([i - 0.063, i + 0.063], [med, med], color=INK, lw=1.5, zorder=5)
    # Spread neighboring points across the available strip in rank order.
    offsets = 0.112 + 0.25 * ((np.argsort(np.argsort(v)) * 0.618 + i * 0.29) % 1)
    ax.scatter(
        *xy(i - offsets, v),
        s=14 if sideways else 19,
        facecolors=color,
        alpha=0.86,
        edgecolors="white",
        linewidths=0.35,
        zorder=6,
    )


def audio(a, b):
    sr, w = read(RAW / "stimuli_wav/story01.wav")
    if sr != 44100 or w.ndim != 1 or w.dtype != np.int16:
        raise ValueError("Use the original story01 mono 44.1 kHz PCM16 WAV")
    edges = [80, 180, 350, 600, 1000, 1600, 2500, 4000, 8000]
    f, _, z = stft(w.astype("f4") / 32768, fs=sr, window="hann", nperseg=1764, noverlap=1323, nfft=2048)
    amp = np.array(
        [np.sqrt((abs(z[(f >= l) & (f < r)]) ** 2).sum(0)) for l, r in itertools.pairwise(edges)], float
    ).T
    amp /= np.percentile(amp.sum(1), 95)
    title(a, "A    Overall amplitude")
    a.axvspan(-20, 20, fc="#eaf0f3")
    title(b, "B    Change within each band", "x")
    b.axvline(0, c=GRAY, lw=0.8)
    example = []
    for j, (i, c) in enumerate([(3921, BLUE), (9078, ORANGE)]):
        t = np.arange(-6, 7)
        v = amp[i + t].sum(1)
        delta = amp[i + 2] - amp[i - 2]
        example.append({"boundary_s": i / 100, "net": delta.sum(), "rises": delta.clip(0).sum()})
        a.plot(t * 10, v, c=c, ls="--" if j else "-", lw=2.4, label=f"{i / 100:.2f} s")
        a.scatter([-20, 20], v[[4, 8]], c=c, zorder=4, s=26)
        b.barh(np.arange(8) + (0.2 if j == 0 else -0.2), delta, 0.33, color=c)
    a.legend(frameon=False, fontsize=8, loc="lower center")
    a.set(
        xlabel="Time from phone boundary (ms)",
        ylabel="Summed amplitude",
        xlim=(-60, 60),
        ylim=(0, max(1.08, a.get_ylim()[1])),
        xticks=np.arange(-60, 61, 20),
    )
    b.set_yticks(range(8), [f"{l}–{r}" for l, r in itertools.pairwise(edges)])
    b.set(xlabel="Amplitude change from −20 to +20 ms", ylabel="Band (Hz)")
    pd.DataFrame(example).to_csv(OUT / "illustration.csv", index=False)


def wave(ax, t, keys, labels, colors):
    ax.axhline(0, c=GRAY, lw=0.65)
    for j, (k, label, c) in enumerate(zip(keys, labels, colors)):
        v = t[t.feature == k].sort_values("ms")
        ax.fill_between(v.ms, v.lo, v.hi, color=c, alpha=0.16, lw=0)
        ax.plot(v.ms, v["mean"], c=c, lw=1.9, label=label, ls="--" if j else "-")
        half = 0.41 * (MS[1] - MS[0])
        for _, h in v[v.in_significant_cluster].groupby("cluster_id"):
            hpos = 0.044 + 0.064 * j
            ax.plot(
                [h.ms.min() - half, h.ms.max() + half],
                [hpos, hpos],
                transform=ax.get_xaxis_transform(),
                solid_capstyle="butt",
                color=c,
                lw=2.8,
                clip_on=False,
            )
    ax.margins(y=0.29)
    ax.axvline(0, c=GRAY, lw=0.7, ls=":")
    ax.set(
        xlim=(MS[0], MS[-1]),
        xlabel="Lag from feature center (ms)",
        ylabel="Standardized weight",
        xticks=np.arange(MS[0], MS[-1] + 1, 100),
    )
    if len(keys) > 1:
        low, high = ax.get_ylim()
        ax.set_ylim(low, high + 0.18 * (high - low))
        ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=8)


def distribution(ax, vals, tests, keys, labels, colors, ylabel):
    ax.axhline(0, color=GRAY, lw=0.7)
    for j, (k, c) in enumerate(zip(keys, colors)):
        rain(ax, j, SCALE * vals[k], c)
        key = k.replace("r2_", "above_null_") if isinstance(k, str) else k
        p = tests.loc[key, "p_holm"]
        ax.text(
            j,
            0.965,
            mark(p) or "ns",
            ha="center",
            va="top",
            color=INK,
            fontsize=9,
            weight="bold",
            transform=ax.get_xaxis_transform(),
        )
    lo, hi = ax.get_ylim()
    ax.set(
        ylim=(lo, hi + 0.19 * (hi - lo)),
        xticks=range(len(keys)),
        xticklabels=labels,
        xlim=(-0.55, len(keys) - 0.45),
        ylabel=ylabel,
    )


def fig1(dest, people, note):
    fig = plt.figure(figsize=(11.35, 10.5))
    g = fig.add_gridspec(3, 2, left=0.09, right=0.96, bottom=0.125, top=0.89, hspace=0.65, wspace=0.36)
    heading(
        fig,
        "Envelope tracking across stories",
        note + "     /     Story 01 example     /     Two pronunciations of tā",
    )
    audio(fig.add_subplot(g[0, 0]), fig.add_subplot(g[0, 1]))
    mid = g[1, :].subgridspec(1, 3, width_ratios=[0.82, 1.6, 1.05], wspace=0.51)
    c = fig.add_subplot(mid[0])
    title(c, "C    Decoding", None)
    c.set(xticks=[], yticks=[], facecolor="#f2f6f8")
    c.text(0.5, 0.73, "Envelope decoding", transform=c.transAxes, ha="center", weight="bold", fontsize=10)
    c.text(
        0.5,
        0.37,
        "Awaiting reconstruction\non held-out stories\nand a shifted baseline",
        ha="center",
        transform=c.transAxes,
        color=GRAY,
        fontsize=8.4,
        linespacing=1.4,
    )
    d = fig.add_subplot(mid[1])
    title(d, "D    Envelope-only TRF")
    wave(d, pd.read_csv(dest / "filters.csv"), ["E_only"], ["E"], [BLUE])
    tests = pd.read_csv(dest / "group_tests.csv").set_index("effect")
    e = fig.add_subplot(mid[2])
    title(e, "E    Envelope prediction")
    e.axhline(0, color=GRAY, lw=0.7)
    for j, k in enumerate(["null_r2_E_only", "r2_E_only"]):
        rain(e, j, SCALE * people[k], [GRAY, BLUE][j])
    lo, hi = e.get_ylim()
    e.set(
        xticks=[0, 1],
        xticklabels=["Shifted", "Aligned"],
        ylabel="Held-out r² (%)",
        ylim=(lo, hi + 0.26 * (hi - lo)),
        xlim=(-0.55, 1.55),
    )
    e.plot([0, 0, 1, 1], [0.825, 0.85, 0.85, 0.825], c=INK, lw=0.8, transform=e.get_xaxis_transform())
    e.text(
        0.5, 0.90, ptext(tests.loc["gain_tracking", "p_holm"]), transform=e.transAxes, ha="center", weight="bold"
    )
    f = fig.add_subplot(g[2, 0])
    title(f, "F    Prediction on held-out stories")
    distribution(
        f,
        people,
        tests,
        ["r2_M1", "r2_M2", "r2_M3", "r2_M4"],
        ["M1\nMel", "M2\nMel + E", "M3\nM2 + G", "M4\nM2 + L"],
        [GRAY, PURPLE, BLUE, ORANGE],
        "Held-out r² (%)",
    )
    a = fig.add_subplot(g[2, 1])
    title(a, "G    Incremental prediction")
    distribution(
        a,
        people,
        tests,
        ["gain_E", "gain_G", "gain_L"],
        ["E\nM2 − M1", "G\nM3 − M2", "L\nM4 − M2"],
        [PURPLE, BLUE, ORANGE],
        "Δr² (percentage points)",
    )
    save(
        fig,
        dest,
        "Fig1_encoding",
        [
            "A–B illustrate eight bands scaled to the clip’s 95th percentile. Fits use 32 log-Mel bands. E is log RMS, G global rise, L summed band rises.",
            BARS,
            "E–F compare held-out r² with 1,999 within-clip shifts per model. G tests differences in r² against zero. Points represent listeners.",
            KEY + "    ns p ≥ .05",
        ],
    )


def checks(dest, note):
    fig = plt.figure(figsize=(10.8, 4.6))
    heading(fig, "Envelope sensitivity checks", note + "     /     Same outer folds and electrode selection")
    g = fig.add_gridspec(1, 2, left=0.10, right=0.97, top=0.72, bottom=0.23, wspace=0.36)
    curves = pd.read_csv(dest / "filters.csv")
    ax = fig.add_subplot(g[0])
    title(ax, "A    Adding the spectrogram")
    wave(ax, curves, ["E_only", "E_M2"], ["E alone", "E in M2"], [BLUE, ORANGE])
    ax = fig.add_subplot(g[1])
    title(ax, "B    Filterbank and HFA preprocessing")
    wave(ax, curves, ["auditory", "E_15Hz"], ["ERB bands", "E, 15 Hz HFA"], [BLUE, ORANGE])
    save(
        fig,
        dest,
        "FigS1_checks",
        [
            "A compares standardized envelope slopes. B compares an auditory-filterbank envelope at 0.01–8 Hz HFA with log RMS at the original 15 Hz low-pass.",
            BARS,
        ],
    )


def layer_plot(ax, df):
    d = df.sort_values("layer")
    x, lo, hi = (d[k].to_numpy() * SCALE for k in ["mean", "lo", "hi"])
    colors = [ORANGE if v > 0 else BLUE if v < 0 else GRAY for v in x]
    y = d.layer.to_numpy()
    ax.axvline(0, c=GRAY, lw=0.8)
    ax.barh(y, x, height=0.6, color=colors, alpha=0.88)
    ax.hlines(y, lo, hi, lw=0.95, color=INK)
    ax.vlines(np.r_[lo, hi], np.tile(y, 2) - 0.10, np.tile(y, 2) + 0.10, lw=0.9, color=INK)
    for j in [4.5, 8.5]:
        ax.axhline(j, c=RULE, lw=0.8)
    for layer, p in zip(y, d.p_holm):
        ax.text(1.018, layer, mark(p), transform=ax.get_yaxis_transform(), va="center", fontsize=9)
    ax.set(yticks=y, ylim=(12.7, 0.3), ylabel="Transformer layer", xlabel="← G       " + UNIT + "       L →")
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)


def fig2(dest, people, note):
    fig = plt.figure(figsize=(10.1, 13.5))
    gs = fig.add_gridspec(
        4,
        2,
        left=0.108,
        right=0.94,
        top=0.918,
        bottom=0.095,
        height_ratios=[1, 1.50, 1, 0.96],
        wspace=0.39,
        hspace=0.61,
    )
    test = pd.read_csv(dest / "group_tests.csv").set_index("effect").loc[TARGET]
    heading(
        fig,
        "Global or within-band amplitude rises?",
        note + f"     /     Neural M4 − M3    {SCALE * test['mean']:+.4g} {UNIT},  " + ptext(test.p_holm),
    )
    curves = pd.read_csv(dest / "filters.csv")
    a, b = [fig.add_subplot(gs[0, j]) for j in range(2)]
    title(a, "A    Neural response to rises")
    wave(a, curves, ["G", "L"], ["G in M3", "L in M4"], [BLUE, ORANGE])
    title(b, "B    Paired difference in weights")
    wave(b, curves, ["L-G"], ["L − G"], [PURPLE])
    b.set_ylabel("Standardized L − G weight")
    layers = pd.read_csv(OUT / "layer_summary.csv").query("effect==@TARGET")
    depths = pd.read_csv(OUT / "depth_tests.csv").query("effect==@TARGET")
    scores = pd.read_csv(OUT / "layer_scores.csv")
    for j, name in enumerate(LAYERS):
        ax = fig.add_subplot(gs[1, j])
        title(ax, ("C" if j == 0 else "D") + "    " + name + " by layer", "x")
        layer_plot(ax, layers[layers.network == name])
        ax = fig.add_subplot(gs[2, j])
        title(ax, ("E" if j == 0 else "F") + "    " + name + " by depth")
        sub = scores[scores.network == name]
        values = sub.groupby(["family", (sub.layer - 1) // 4 + 1])[TARGET].mean().unstack()
        tests = depths[depths.network == name].set_index("block")
        colors = [ORANGE if values[k].mean() > 0 else BLUE for k in values]
        distribution(
            ax, values, tests, [1, 2, 3], ["Layers 1–4", "Layers 5–8", "Layers 9–12"], colors, "M4 − M3  " + UNIT
        )
    ax = fig.add_subplot(gs[3, :])
    title(ax, "G    Difference in L preference by depth   ·   HuBERT minus wav2vec2")
    averages = scores.groupby(["family", (scores.layer - 1) // 4 + 1, "network"])[TARGET].mean().unstack()
    delta = (averages.HuBERT - averages.wav2vec2).unstack()
    distribution(
        ax,
        delta,
        depths[depths.network == "difference"].set_index("block"),
        [1, 2, 3],
        ["Layers 1–4", "Layers 5–8", "Layers 9–12"],
        [PURPLE] * 3,
        "Paired " + UNIT,
    )
    save(
        fig,
        dest,
        "Fig2_G_vs_L",
        [
            BARS,
            "C–F show speech models. Blue favors G and orange favors L. Layer axes scale independently. Network tests are exploratory because folds overlap.",
            "Whiskers show 95% bootstrap intervals over eight families. E–G show family values, medians and quartiles over four-layer averages.",
            KEY + "    ns p ≥ .05",
        ],
    )


def symmetric(v):
    v = np.abs(np.asarray(v, float))
    return max(v[np.isfinite(v)].max(initial=0), 1.0e-12)


def region_rain(a, points, table, order, k):
    title(
        a,
        {
            "gain_tracking": "Envelope tracking",
            "gain_E": "Envelope gain",
            "gain_G": "Global rise gain",
            "gain_L": "Within-band gain",
            "gain_L-G": "L − G preference",
        }[k],
        "x",
    )
    a.axvline(0, color=GRAY, lw=0.7)
    rows = table[table.effect == k].set_index("roi")
    for j, r in enumerate(order):
        v = points[(points.effect == k) & (points.roi == r)]
        color = ORANGE if rows.loc[r, "mean"] >= 0 else BLUE
        rain(a, j, v["mean"] * SCALE, color, True)
        p = rows.loc[r, "p_holm"]
        a.text(
            1.012,
            j,
            mark(p) if np.isfinite(p) else "–",
            transform=a.get_yaxis_transform(),
            va="center",
            ha="left",
            fontsize=8,
        )
    labels = [f"{r}   {int(rows.loc[r, 'n'])}/{int(rows.loc[r, 'pairs'])}" for r in order]
    a.set_yticks(range(len(order)), labels, fontsize=7.8)
    a.set(ylim=(len(order) - 0.5, -0.5), xlabel="Test " + UNIT)
    a.grid(axis="y", color="#edf1f3", lw=0.55)


def heat(a, curves, order, k):
    v = curves[curves.feature == k]
    m = v.pivot(index="roi", columns="ms", values="mean").reindex(order).to_numpy()
    bound = symmetric(m)
    im = a.imshow(m, aspect="auto", cmap=DIVERGE, vmin=-bound, vmax=bound, interpolation="nearest")
    zero = int(np.flatnonzero(MS == 0)[0])
    a.axvline(zero, color="#596d78", lw=0.45, ls=":")
    for _, h in v[v.in_significant_cluster].groupby("cluster_id"):
        x = int(np.flatnonzero(MS == h.ms.min())[0])
        y = order.index(h.roi.iloc[0])
        a.add_patch(Rectangle((x - 0.45, y - 0.44), len(h) - 0.10, 0.88, fill=False, edgecolor=INK, lw=1.15))
    ticks = np.flatnonzero(MS % 100 == 0)
    a.set(yticks=[], xticks=ticks, xticklabels=MS[ticks], xlabel="Lag (ms)")
    title(a, "Standardized TRF  ·  " + {"E_only": "E alone", "E_M2": "E in M2", "L-G": "L − G"}[k], None)
    return im


def region_page(dest, note, k, name, order, table, pts, curves):
    caption, contrast, feature = {
        "gain_tracking": ("Envelope tracking across regions", "Aligned minus shifted", "E_only"),
        "gain_E": ("Envelope gain beyond Mel", "M2 − M1", "E_M2"),
        "gain_L-G": ("Within-band versus global rises across regions", "M4 − M3", "L-G"),
    }[k]
    h = 5.98 + len(order) * 0.30
    fig = plt.figure(figsize=(11.3, h))
    heading(fig, caption, note + "     /     " + contrast + "     /     Bipolar midpoints in MNI space")
    grid = fig.add_gridspec(
        2,
        2,
        left=0.218,
        right=0.958,
        top=1 - 1.05 / h,
        bottom=1.37 / h,
        wspace=0.22,
        hspace=1.6 / (h - 3.25),
        height_ratios=[2.2, h - 5.3],
    )
    sub = pts[pts.effect == k]
    vmax = symmetric(sub["mean"] * SCALE)
    for j, (x, y, label) in enumerate([("x", "y", "Axial"), ("y", "z", "Sagittal")]):
        a = fig.add_subplot(grid[0, j])
        title(a, label, None)
        a.axhline(0, c=RULE, lw=0.7)
        a.axvline(0, c=RULE, lw=0.7)
        im = a.scatter(
            sub["mni_" + x],
            sub["mni_" + y],
            c=sub["mean"] * SCALE,
            cmap=DIVERGE,
            vmin=-vmax,
            vmax=vmax,
            s=28,
            lw=0.35,
            edgecolors="#8599a8",
        )
        a.set_aspect("equal", adjustable="datalim")
        a.set(xlabel=x + " (mm)", ylabel=y + " (mm)")
    axis = fig.add_axes([0.059, 1 - 2.53 / h, 0.112, 0.104 / h])
    fig.colorbar(im, cax=axis, orientation="horizontal", ticks=[-vmax, 0, vmax], format="%.3g")
    axis.set_title(UNIT, fontsize=9)
    region_rain(fig.add_subplot(grid[1, 0]), pts, table, order, k)
    im = heat(fig.add_subplot(grid[1, 1]), curves, order, feature)
    axis = fig.add_axes([0.059, 1 - 3.34 / h, 0.112, 0.104 / h])
    fig.colorbar(im, cax=axis, orientation="horizontal", ticks=[-im.norm.vmax, 0, im.norm.vmax], format="%.3g")
    axis.set_title("TRF weight", fontsize=9)
    save(
        fig,
        dest,
        name,
        [
            "Rows give listeners / bipolar pairs. Rainclouds show pairs. Right-edge marks test listener means within a region. A dash means descriptive only.",
            "Bipolar pairs are descriptive. Heatmap outlines enclose clusters passing the joint two-sided maximum-mass test across times, effects and regions.",
            "Cluster formation uses p < .10. Only clusters with corrected p < .05 are outlined. Bounds are descriptive. Blue is negative and orange is positive.",
            KEY,
        ],
    )


def matrix(dest, note, k, name, order):
    tab = pd.read_csv(dest / "between_regions.csv")
    n = len(order)
    value = np.full((n, n), np.nan)
    annotations = {}
    for row in tab[tab.effect == k].itertuples():
        if row.n == 0:
            continue
        i, j = order.index(row.first), order.index(row.second)
        value[i, j], value[j, i] = row.mean * SCALE, -row.mean * SCALE
        for key in [(i, j), (j, i)]:
            annotations[key] = str(row.n) + (mark(row.p_holm) if row.n >= 6 else "")
    bound = symmetric(value)
    width = max(9.2, n * 0.292 + 3.55)
    fig = plt.figure(figsize=(width, width + 0.32))
    label = {"gain_tracking": "envelope tracking", "gain_E": "envelope gain", "gain_L-G": "L − G preference"}[k]
    heading(
        fig,
        "Direct regional differences in " + label,
        note + "     /     Row minus column     /     Matched listener and story family",
    )
    a = fig.add_axes(
        [2.22 / width, 2.65 / (width + 0.32), (width - 3.57) / width, (width - 3.57) / (width + 0.32)]
    )
    a.set_facecolor("#e8eef2")
    im = a.imshow(value, interpolation="none", cmap=DIVERGE, vmin=-bound, vmax=bound)
    a.set_xticks(range(n), order, rotation=90, fontsize=7.7)
    a.set_yticks(range(n), order, fontsize=7.7)
    a.set_xticks(np.arange(-0.5, n), minor=True)
    a.set_yticks(np.arange(-0.5, n), minor=True)
    a.set_axisbelow(False)
    a.grid(which="minor", color="white", lw=0.65)
    a.tick_params(which="minor", length=0)
    for (i, j), s in annotations.items():
        a.text(
            j,
            i,
            s,
            ha="center",
            va="center",
            fontsize=7.2,
            weight="bold" if len(s) > 1 else "normal",
            color="white" if abs(value[i, j]) > 0.59 * bound else INK,
        )
    axis = fig.add_axes([1 - 1.09 / width, 3.45 / (width + 0.32), 0.11 / width, (width - 5.1) / (width + 0.32)])
    fig.colorbar(im, cax=axis, label="Difference in " + UNIT)
    save(
        fig,
        dest,
        name,
        [
            "Numbers count shared listeners. Fewer than six are descriptive. Gray cells have no shared observation or compare a region with itself.",
            "Orange indicates a larger effect in the row region. Blue indicates a larger effect in the column region. Both triangles show the same comparisons.",
            KEY,
        ],
    )


def region_figures(dest, note):
    table = pd.read_csv(dest / "region_tests.csv")
    pts = pd.read_csv(dest / "electrodes.csv")
    curves = pd.read_csv(dest / "region_filters.csv")
    pages = [("gain_tracking", "FigS1_regions_E"), ("gain_E", "FigS1_gain"), ("gain_L-G", "FigS2_regions_G_vs_L")]
    order = (
        table[(table.effect == "gain_E") & (table.n > 0)]
        .sort_values(["n", "pairs", "roi"], ascending=[False, False, True])
        .roi.tolist()
    )
    for k, name in pages:
        region_page(dest, note, k, name, order, table, pts, curves)
        matrix(dest, note, k, name + "_details", order)
    h = 2.38 + max(3, len(order) * 0.30)
    fig = plt.figure(figsize=(11.7, h))
    heading(
        fig, "How much does each rise feature add?", note + "     /     Same held-out observations for both gains"
    )
    grid = fig.add_gridspec(1, 2, left=0.21, right=0.96, top=1 - 1.12 / h, bottom=1.16 / h, wspace=0.66)
    axes = [fig.add_subplot(grid[0, j]) for j in range(2)]
    for j, k in enumerate(("gain_G", "gain_L")):
        region_rain(axes[j], pts, table, order, k)
    left, right = np.array([a.get_xlim() for a in axes]).T
    for a in axes:
        a.set_xlim(left.min(), right.max())
    save(
        fig,
        dest,
        "FigS2_gains",
        [
            "Global gain is M3 − M2. Within-band gain is M4 − M2. Counts give listeners / pairs. Right-edge marks test listener means. A dash means untested.",
            "Pairs are descriptive. Blue and orange indicate negative and positive listener means. A dash indicates insufficient coverage for a test.",
            KEY,
        ],
    )


def boost(dest, v, curve, tests, note):
    fig = plt.figure(figsize=(10.3, 4.8))
    heading(fig, "Envelope estimator comparison", note + f"   /   {len(v)} evaluable listeners")
    grid = fig.add_gridspec(1, 2, left=0.11, right=0.94, top=0.73, bottom=0.22, wspace=0.38)
    a, b = [fig.add_subplot(grid[0, j]) for j in range(2)]
    title(a, "A    Eelbrain boosting")
    wave(a, curve, ["boost"], ["Boosting"], [ORANGE])
    title(b, "B    Held-out accuracy")
    for j, k in enumerate(["r2_ridge", "r2_boost"]):
        rain(b, j, SCALE * v[k], [BLUE, ORANGE][j])
    b.axhline(0, lw=0.7, color=GRAY)
    lo, hi = b.get_ylim()
    b.set(
        xticks=[0, 1],
        xticklabels=["Ridge", "Eelbrain"],
        xlim=(-0.5, 1.5),
        ylim=(lo, hi + 0.20 * (hi - lo)),
        ylabel="Held-out r² (%)",
    )
    p = tests.set_index("metric").loc["gain_boost", "p_holm"]
    b.text(0.5, 0.92, ptext(p), transform=b.transAxes, ha="center")
    save(
        fig, dest, "FigS1_boost", [BARS, "Optional comparison. B compares paired held-out r² over matched folds."]
    )


# The lag feature and the corresponding held-out score are distinct columns.
PANELS = [
    ("FigS1_regions_E", "Envelope tracking", "E_only", "gain_tracking"),
    ("FigS2_regions_G_vs_L", "Within-band versus global rises", "L-G", "gain_L-G"),
]
NAMES = {
    "Temporal_Sup": "Superior temporal gyrus",
    "Temporal_Mid": "Middle temporal gyrus",
    "Temporal_Inf": "Inferior temporal gyrus",
    "Frontal_Inf_Tri": "Inferior frontal gyrus, triangular part",
    "Frontal_Inf_Oper": "Inferior frontal gyrus, opercular part",
    "Frontal_Inf_Orb_2": "Inferior frontal gyrus, orbital part",
    "Frontal_Mid_2": "Middle frontal gyrus",
    "Frontal_Sup_2": "Superior frontal gyrus",
    "Precentral": "Precentral gyrus",
    "Postcentral": "Postcentral gyrus",
    "Rolandic_Oper": "Rolandic operculum",
    "Supp_Motor_Area": "Supplementary motor area",
}


@lru_cache(None)
def outlines(view):
    """Nilearn 0.12.1 glass-brain curves in MNI mm. See brain/LICENSE."""
    raw = json.loads((BRAIN / f"brain_schematics_{view}.json").read_text())
    scale, shift, rim = (
        ([0.36, 0.37], [-71, -107], "path3105") if view == "top" else ([0.38, 0.38], [-108, -70], "path410")
    )
    paths = []
    for group in raw["paths"]:
        xy, codes = [], []
        for segment in group["items"]:
            pts = segment["pts"]
            if not xy or not np.allclose(xy[-1], pts[0]):
                xy.append(pts[0])
                codes.append(Curve.MOVETO)
            xy.extend(pts[1:])
            codes.extend([{2: Curve.LINETO, 3: Curve.CURVE3, 4: Curve.CURVE4}[len(pts)]] * (len(pts) - 1))
        paths.append((Curve(np.asarray(xy) * scale + shift, codes), group["id"] == rim))
    return paths


def location(ax, view, xyz, color):
    for path, rim in outlines(view):
        ax.add_patch(
            PathPatch(
                path,
                fc="#f0f5f8" if rim else "none",
                zorder=int(not rim),
                ec="#718a9c" if rim else "#a0b4c0",
                lw=0.72 if rim else 0.42,
            )
        )
    if view == "top":
        x, y = xyz[:, 0], xyz[:, 1]
        ax.set(xlim=(-84, 84), ylim=(-115, 83))
    else:
        x, y = xyz[:, 1], xyz[:, 2]
        ax.set(xlim=(85, -116), ylim=(-78, 89))
    ax.scatter(x, y, s=13, c=color, alpha=0.82, edgecolor="white", lw=0.38, zorder=3)
    ax.set_aspect("equal")
    ax.axis("off")


def gain_rain(ax, x, color):
    """Half violin, quartiles, 1.5 IQR whiskers and one observation per listener."""
    if np.ptp(x) > 1e-14:
        bw = 0.75 * x.std(ddof=1) * len(x) ** (-0.2)
        z = np.linspace(x.min() - 2.3 * bw, x.max() + 2.3 * bw, 200)
        d = np.exp(-0.5 * ((z[:, None] - x) / bw) ** 2).mean(1)
        ax.fill_between(z, 0.42, 0.42 - 0.34 * d / d.max(), fc=color, ec=color, alpha=0.78, lw=0.7)
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    fence = 1.5 * (q3 - q1)
    lo, hi = x[x >= q1 - fence].min(), x[x <= q3 + fence].max()
    ax.plot([lo, hi], [0.52, 0.52], lw=0.9, c=INK)
    ax.fill([q1, q1, q3, q3], [0.45, 0.59, 0.59, 0.45], ec=INK, fc="white", lw=0.9, zorder=3)
    ax.plot([med, med], [0.45, 0.59], lw=1.6, c=INK, zorder=4)
    ax.scatter(
        np.sort(x),
        0.67 + 0.24 * ((np.arange(len(x)) * 0.618) % 1),
        s=21,
        c=color,
        edgecolor="white",
        lw=0.55,
        zorder=4,
    )
    ax.axvline(0, c="#8495a1", lw=0.8, zorder=0)
    ax.set(ylim=(0, 1), yticks=[])
    ax.grid(axis="x", lw=0.55, color="#e7eef2")
    ax.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.3g}"))


def timing(ax, curve, color, ms):
    w, lo, hi = (curve[c].to_numpy() for c in ["mean", "lo", "hi"])
    ax.fill_between(ms, lo, hi, color=color, alpha=0.16, lw=0)
    ax.plot(ms, w, lw=1.7, c=color)
    ax.axhline(0, c="#8495a1", lw=0.75, zorder=0)
    ax.axvline(0, c="#8495a1", ls=":", lw=0.8)
    half = 0.41 * (ms[1] - ms[0])
    for _, h in curve[curve.in_significant_cluster].groupby("cluster_id"):
        ax.plot(
            [h.ms.min() - half, h.ms.max() + half],
            [0.065, 0.065],
            color=INK,
            lw=2.5,
            solid_capstyle="butt",
            transform=ax.get_xaxis_transform(),
        )
    low, high = min(0.0, lo.min()), max(0.0, hi.max())
    span = max(high - low, 1.0e-9)
    ax.set(
        ylim=(low - 0.25 * span, high + 0.07 * span),
        xlim=(ms.min() - 6, ms.max() + 6),
        xticks=np.arange(ms.min(), ms.max() + 1, 100),
    )
    ax.yaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.3g}"))
    ax.tick_params(axis="y", labelsize=7.8)
    ax.grid(axis="x", lw=0.55, color="#e7eef2")


def selected(curves, tests, electrodes, folds, feature, effect, ms):
    wave = curves[curves.feature == feature]
    if wave.empty or wave.duplicated(["roi", "ms"]).any():
        raise ValueError(f"Check lag table for {feature}")
    # Retain corrected TRF clusters only. Full heatmaps still show every sampled area.
    rois = set(wave.loc[wave.in_significant_cluster, "roi"])
    gains = tests[(tests.effect == effect) & tests.roi.isin(rois)].copy()
    gains = gains.sort_values(["n", "pairs", "roi"], ascending=[False, False, True])
    rows = []
    for g in gains.itertuples():
        c = wave[wave.roi == g.roi].sort_values("ms").copy()
        e = electrodes[(electrodes.roi == g.roi) & (electrodes.effect == effect)]
        d = folds[folds.roi == g.roi]
        x = d.groupby(["subject", "family"])[effect].mean().groupby(level=0).mean()
        if (
            not np.array_equal(c.ms, ms)
            or not (c.n == g.n).all()
            or not np.isfinite(c[["mean", "lo", "hi"]]).all().all()
            or len(x) != g.n
            or not np.isclose(x.mean(), g.mean, atol=1e-12, rtol=1e-7)
            or len(e) != g.pairs
            or set(zip(e.subject, e.pair)) != set(zip(d.subject, d.pair))
        ):
            raise ValueError(f"Inconsistent saved results for {g.roi} and {effect}")
        xyz = e[["mni_x", "mni_y", "mni_z"]].to_numpy(float)
        if not np.isfinite(xyz).all():
            raise ValueError(f"Incomplete MNI coordinates for {g.roi}")
        rows.append((g, c, x.to_numpy(), xyz))
    return rows


def plot_summary(dest, name, title, feature, rows, note, ms, by_lag=False):
    unit = "Δr² (percentage points)"
    contrast = "M4 − M3" if feature == "L-G" else "Aligned − shifted"
    label = "L − G" if feature == "L-G" else "E alone"
    width, step = 12.45, 1.39
    height = 1.29 + 0.32 * bool(rows) + step * max(1, len(rows)) + 1.18
    fig = plt.figure(figsize=(width, height))

    def text(x, y, s, size=9, bold=False, col=INK, align="left"):
        fig.text(
            x / width,
            1 - y / height,
            s,
            ha=align,
            va="center",
            fontsize=size,
            color=col,
            weight="bold" if bold else "normal",
            linespacing=1.18,
        )

    def axis(x, y, w, h):
        return fig.add_axes([x / width, 1 - (y + h) / height, w / width, h / height])

    def rule(y):
        fig.add_artist(
            plt.Line2D(
                [0.30 / width, 1 - 0.30 / width], [1 - y / height] * 2, transform=fig.transFigure, c=RULE, lw=0.75
            )
        )

    text(0.30, 0.29, title + ("    /    Gain by lag" if by_lag else ""), 16, True)
    text(
        0.30,
        0.61,
        note + "     /     " + contrast + "     /     Regions with corrected TRF clusters",
        9.6,
        col=GRAY,
    )
    right = "Contribution to gain" if by_lag else "TRF by lag"
    subtitle = "Additive Δr² (pp)   ·   " + contrast if by_lag else "Standardized weight   ·   " + label
    for x, heading in [
        (0.30, "MNI location"),
        (2.31, "Region"),
        (4.28, "Held-out gain"),
        (6.85, "Mean gain"),
        (8.40, right),
    ]:
        text(x, 0.99, heading, 10.7, True)
    for x, caption in [
        (0.30, "Top    /    Side"),
        (2.31, "Listeners   /   Pairs"),
        (4.28, unit),
        (6.85, "Group test"),
        (8.40, subtitle),
    ]:
        text(x, 1.19, caption, 8.3, col=GRAY)
    cursor = 1.34
    if not rows:
        rule(cursor)
        text(
            width / 2,
            cursor + 0.65,
            "No region had a TRF cluster passing the joint correction for this contrast (FWER < .05).",
            10.6,
            align="center",
        )
        cursor += step
    clouds = []
    if rows:
        rule(cursor)
        text(
            0.30,
            cursor + 0.17,
            "Regions passing the TRF cluster test     /     Two-sided, familywise p < .05",
            9,
            True,
            BLUE,
        )
        cursor += 0.32
        for g, c, x, xyz in rows:
            color = ORANGE if g.mean >= 0 else BLUE
            location(axis(0.27, cursor + 0.08, 0.89, 1.07), "top", xyz, color)
            location(axis(1.15, cursor + 0.08, 1.07, 1.07), "side", xyz, color)
            region = fill(NAMES.get(g.roi, g.roi.replace("_", " ")), width=19, break_long_words=False)
            text(2.31, cursor + 0.45, region, 9.7, True)
            text(2.31, cursor + 0.86, f"{g.n} listeners   /   {g.pairs} pairs", 8.1, col=GRAY)
            a = axis(4.28, cursor + 0.10, 2.26, 1.0)
            gain_rain(a, x * SCALE, color)
            clouds.append(a)
            text(6.85, cursor + 0.47, f"{g.mean * SCALE:+.3g}".replace("-", "−"), 11.6, True, color)
            value = "Holm p < .001" if g.p_holm < 0.001 else f"Holm p = {g.p_holm:.3g}"
            text(6.85, cursor + 0.76, value, 8.1, col=GRAY)
            a = axis(8.40, cursor + 0.09, 3.70, 1.01)
            if by_lag:
                c = c.copy()
                c[["mean", "lo", "hi"]] *= SCALE
            timing(a, c, PURPLE if feature == "L-G" else BLUE, ms)
            cursor += step
            rule(cursor)
    if clouds:
        bounds = np.array([a.get_xlim() for a in clouds])
        for a in clouds:
            a.set_xlim(bounds[:, 0].min(), bounds[:, 1].max())
        text(10.25, cursor + 0.15, "Lag (ms)", 9, col=GRAY, align="center")
    direction = (
        "Positive gain favors L and negative gain favors G."
        if feature == "L-G"
        else "Positive gain favors aligned predictions."
    )
    text(
        0.30,
        cursor + 0.38,
        "Orange marks positive gains and blue marks negative gains. " + direction,
        8.4,
        col=GRAY,
    )
    text(
        0.30,
        cursor + 0.58,
        "Brain views project contributing bipolar midpoints. Gain plots show listeners, medians and quartiles. The mean and its p value use the full lag window.",
        8.4,
        col=GRAY,
    )
    if by_lag:
        text(
            0.30,
            cursor + 0.78,
            "Contributions sum to the gain. Bars mark corrected gain clusters across all eligible regions and both contrasts, independent of which rows are displayed.",
            8.4,
            col=GRAY,
        )
    else:
        text(
            0.30,
            cursor + 0.78,
            "Bars mark corrected TRF clusters. A cluster does not establish a significant whole-window gain or the precise timing of an effect.",
            8.4,
            col=GRAY,
        )
    text(
        0.30,
        cursor + 0.98,
        "Pointwise 95% bootstrap bands    /    Vertical scales vary by row    /    Cluster formation p < .10    /    Maximum-mass correction p < .05",
        8.4,
        col=GRAY,
    )
    for ext in ["pdf", "png"]:
        fig.savefig(dest / f"{name}.{ext}", dpi=360, facecolor="white")
    plt.close(fig)


def summaries(dest, current, note):
    curves = pd.read_csv(dest / "region_filters.csv")
    tests = pd.read_csv(dest / "region_tests.csv")
    pts = pd.read_csv(dest / "electrodes.csv")
    contributions = pd.read_csv(dest / "gain_by_lag.csv")
    for name, title, feature, effect in PANELS:
        rows = selected(curves, tests, pts, current, feature, effect, MS)
        plot_summary(dest, name + "_lags", title, feature, rows, note, MS)
        gain_rows = []
        for g, _, x, xyz in rows:
            c = contributions[(contributions.roi == g.roi) & (contributions.feature == effect)].sort_values("ms")
            if len(c) != len(MS) or abs(c["mean"].sum() - g.mean) > 1e-7:
                raise ValueError("Gain contributions do not match the original estimate")
            gain_rows.append((g, c, x, xyz))
        plot_summary(dest, name + "_gain_by_lag", title, feature, gain_rows, note, MS, by_lag=True)
        matching = curves[(curves.feature == feature) & curves.roi.isin([g.roi for g, *_ in rows])]
        gains = tests[tests.effect == effect][["roi", "effect", "mean", "p_holm"]].rename(
            columns={"mean": "gain"}
        )
        matching.merge(gains, on="roi").to_csv(dest / (name + "_lags.csv"), index=False)
        lag_scores = contributions[(contributions.feature == effect) & contributions.roi.isin(matching.roi)]
        lag_scores.merge(gains, on="roi").to_csv(dest / (name + "_gain_by_lag.csv"), index=False)


def main():
    cv = pd.read_csv(OUT / "pair_folds.csv")
    for dest, subjects, excluded in cohorts(cv):
        people = pd.read_csv(dest / "listener_scores.csv").set_index("subject")
        note = f"{len(people)} listeners"
        if excluded:
            note += "   /   Sensitivity excluding " + excluded
        print("Drawing", note, flush=True)
        fig1(dest, people, note)
        checks(dest, note)
        if complete("speech"):
            fig2(dest, people, note)
        region_figures(dest, note)
        summaries(dest, cv[cv.subject.isin(subjects)], note)
        if complete("boost"):
            boost(
                dest,
                pd.read_csv(dest / "eelbrain_listeners.csv"),
                pd.read_csv(dest / "eelbrain_filter.csv"),
                pd.read_csv(dest / "eelbrain_comparison.csv"),
                note,
            )


if __name__ == "__main__":
    main()
