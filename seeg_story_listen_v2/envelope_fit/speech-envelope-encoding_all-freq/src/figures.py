"""Plot corrected scores, temporal filters, anatomy and the additive gain decompositions."""

import json
from functools import lru_cache
from textwrap import fill

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import itertools

import matplotlib.pyplot as plt
from config import BRAIN, LABEL, LAYERS, OUT, V4
from config import ROOT as RAW
from matplotlib.colors import AsinhNorm, LinearSegmentedColormap
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as Curve
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
from scipy.io.wavfile import read
from scipy.signal import stft

from .statistics import MS, TARGET, cohorts

SCALE = 100  # Absolute r² in percent and gains in percentage points.
UNIT = "Δr² (pp)"


BLUE, ORANGE, INK, GRAY, RULE = "#176987", "#c24d20", "#152c42", "#455f71", "#dce5ea"
PURPLE = "#6b5198"
DIVERGE = LinearSegmentedColormap.from_list("preference", [BLUE, "#f8f9f9", ORANGE])
KEY = "Two-sided Holm-adjusted tests    * p < .05    ** p < .01    *** p < .001    – fewer than six units"
EXPLORATORY = "Exploratory BH correction across all eligible region × effect tests. Stars indicate q < .05. A dash means fewer than six listeners."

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
    fig.text(0.955, 1 - 0.30 / h, LABEL, fontsize=10, color=BLUE, weight="bold", ha="right")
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
        *xy([i - 0.051, i + 0.051, i + 0.051, i - 0.051], [q1, q1, q3, q3]),
        fc="white",
        ec=INK,
        lw=0.85,
        zorder=4,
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


def trf_note(t, paired=False):
    if t.empty:
        return "Fewer than two listeners qualified for the basis curves."
    return (
        "V2 slopes on the original frame clock. Bars indicate familywise p < .05. "
        + ("Purple tests L − G slopes. " if paired else "")
        + "Shading gives pointwise 95% intervals."
    )


def wave(ax, t, keys, labels, colors):
    if t.empty:
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            "Insufficient coverage for a group curve",
            ha="center",
            va="center",
            transform=ax.transAxes,
            color=GRAY,
        )
        return
    ax.axhline(0, c=GRAY, lw=0.65)
    for j, (key, label, c) in enumerate(zip(keys, labels, colors)):
        v = t[t.feature == key].sort_values("ms")
        ax.fill_between(v.ms, v.lo, v.hi, color=c, alpha=0.17, lw=0)
        ax.plot(v.ms, v["mean"], c=c, lw=2, label=label, ls="--" if j else "-")
        y = 0.047 + 0.063 * j
        for _, h in v[v.in_significant_cluster].groupby("cluster_id"):
            ax.plot(
                [max(0, h.ms.min() - 8), min(400, h.ms.max() + 8)],
                [y] * 2,
                color=c,
                lw=2.7,
                solid_capstyle="butt",
                transform=ax.get_xaxis_transform(),
            )
    if len(keys) > 1:
        delta = t[(t.feature == "L-G") & t.in_significant_cluster.astype(bool)]
        for _, part in delta.groupby("cluster_id"):
            ax.plot(
                [max(0, part.ms.min() - 8), min(400, part.ms.max() + 8)],
                [0.17, 0.17],
                color=PURPLE,
                lw=2.7,
                solid_capstyle="butt",
                transform=ax.get_xaxis_transform(),
            )
    ax.set(
        xticks=np.arange(0, 401, 80),
        xlim=(0, 400),
        xlabel="Lag from V2 frame label (ms)",
        ylabel="Log amplitude (SD per unit)",
    )
    ax.margins(y=0.23)
    if len(keys) > 1:
        ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=8)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.3g}"))


def distribution(ax, vals, tests, keys, labels, colors, ylabel):
    ax.axhline(0, color=GRAY, lw=0.7)
    for j, (k, c) in enumerate(zip(keys, colors)):
        rain(ax, j, SCALE * vals[k], c)
        key = k.replace("r2_", "above_null_") if isinstance(k, str) else k
        p = tests.loc[key, "p_max" if "p_max" in tests else "p_holm"]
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


BARS = "Bars mark clusters with corrected p < .05. Their extent does not establish significant individual lags. Bands give pointwise 95% intervals."


def prediction_wave(ax, t, keys, labels, colors):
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


def checks(dest, note):
    fig = plt.figure(figsize=(10.8, 4.6))
    heading(
        fig, "Envelope sensitivity checks", note + "     /     Same outer folds and electrode selection"
    )
    g = fig.add_gridspec(1, 2, left=0.10, right=0.97, top=0.72, bottom=0.23, wspace=0.36)
    curves = pd.read_csv(V4 / dest.name / "filters.csv")
    ax = fig.add_subplot(g[0])
    title(ax, "A    Adding the spectrogram")
    prediction_wave(ax, curves, ["E_only", "E_M2"], ["E alone", "E in M2"], [BLUE, ORANGE])
    ax = fig.add_subplot(g[1])
    title(ax, "B    Filterbank and amplitude filtering")
    prediction_wave(ax, curves, ["auditory", "E_15Hz"], ["ERB bands", "E, 15 Hz low-pass"], [BLUE, ORANGE])
    save(
        fig,
        dest,
        "FigS1_checks",
        [
            "A shows standardized slopes. B compares ERB with 0.01–8 Hz amplitude modulation and log RMS with the 15 Hz low-pass.",
            BARS,
        ],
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
    trfs = pd.read_csv(dest / "filters.csv").query("roi=='ALL'")
    title(d, "D    Envelope-only TRF    /    V2" + (f"    n={int(trfs.n.iloc[0])}" if len(trfs) else ""))
    wave(d, trfs, ["E"], ["E"], [BLUE])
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
        0.5,
        0.90,
        ptext(tests.loc["gain_tracking", "p_holm"]),
        transform=e.transAxes,
        ha="center",
        weight="bold",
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
            trf_note(trfs),
            "E–G use V4 predictions. E–F compare r² with 1,999 within-clip shifts per model. G tests paired gains. Each point is a listener.",
            KEY + "    ns p ≥ .05",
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
    for layer, p in zip(y, d.p_max):
        ax.text(1.018, layer, mark(p), transform=ax.get_yaxis_transform(), va="center", fontsize=9)
    ax.set(
        yticks=y, ylim=(12.7, 0.3), ylabel="Transformer layer", xlabel="← G       " + UNIT + "       L →"
    )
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
    curves = pd.read_csv(dest / "filters.csv").query("roi=='ALL'")
    a, b = [fig.add_subplot(gs[0, j]) for j in range(2)]
    title(
        a,
        "A    Separate temporal filters    /    V2"
        + (f"    n={int(curves.n.iloc[0])}" if len(curves) else ""),
    )
    wave(a, curves, ["G", "L"], ["B + G", "B + L"], [BLUE, ORANGE])
    title(b, "B    Neural preference    /    V4")
    values = people[TARGET].to_numpy() * SCALE
    gain_rain(b, values, PURPLE)
    b.set_xlabel("← G        M4 − M3  (percentage points)        L →")
    b.text(0.5, 0.985, ptext(test.p_holm), transform=b.transAxes, ha="center", va="top", weight="bold")
    layers = pd.read_csv(OUT / "layer_summary.csv")
    depths = pd.read_csv(OUT / "depth_tests.csv")
    scores = pd.read_csv(OUT / "layer_scores.csv")
    change = pd.read_csv(OUT / "depth_change.csv").set_index("network")
    for j, name in enumerate(LAYERS):
        ax = fig.add_subplot(gs[1, j])
        title(ax, ("C" if j == 0 else "D") + "    " + name + " by layer", "x")
        layer_plot(ax, layers[layers.network == name])
        ax = fig.add_subplot(gs[2, j])
        title(ax, ("E" if j == 0 else "F") + "    " + name + " by depth")
        ax.text(
            0.99,
            1.035,
            f"Early − late   {change.loc[name, 'mean'] * 100:+.3f} pp   {mark(change.loc[name, 'p_max'])}",
            ha="right",
            fontsize=8,
            color=GRAY,
            transform=ax.transAxes,
        )
        sub = scores[scores.network == name]
        values = sub.groupby(["family", (sub.layer - 1) // 4 + 1])[TARGET].mean().unstack()
        tests = depths[depths.network == name].set_index("block")
        colors = [ORANGE if values[k].mean() > 0 else BLUE for k in values]
        distribution(
            ax,
            values,
            tests,
            [1, 2, 3],
            ["Layers 1–4", "Layers 5–8", "Layers 9–12"],
            colors,
            "M4 − M3  " + UNIT,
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
            trf_note(curves, True),
            "A uses the V2 shared controls B. B–G use V4 held-out r². Orange favors L. The network tests are exploratory because training folds overlap.",
            "C–D use separate scales and 95% intervals over eight families. E–G show four-layer averages. Early and late mean layers 1–4 and 9–12.",
            "C–G use a joint two-sided maximum |t| across 48 network tests.    * p < .05    ** p < .01    *** p < .001    ns p ≥ .05",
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
        p = rows.loc[r, "q_bh"]
        a.text(
            1.012,
            j,
            (f"{p:.3g} " + ("*" if p < 0.05 else "")) if np.isfinite(p) else "–",
            transform=a.get_yaxis_transform(),
            va="center",
            ha="left",
            fontsize=8,
            weight="bold" if p < 0.05 else "normal",
        )
        if k in (TARGET, "gain_tracking", "gain_E"):
            h = rows.loc[r, "p_holm"]
            a.text(
                1.177,
                j,
                f"{h:.3g}" if np.isfinite(h) else "–",
                va="center",
                ha="left",
                transform=a.get_yaxis_transform(),
                fontsize=8,
                color=GRAY,
            )
    if k in (TARGET, "gain_tracking", "gain_E"):
        a.text(1.177, 1.02, "Holm p", fontsize=8, color=GRAY, transform=a.transAxes)
    a.text(1.015, 1.02, "BH q", fontsize=8, color=GRAY, transform=a.transAxes)
    labels = [f"{r}   {int(rows.loc[r, 'n'])}/{int(rows.loc[r, 'pairs'])}" for r in order]
    a.set_yticks(range(len(order)), labels, fontsize=7.8)
    a.set(ylim=(len(order) - 0.5, -0.5), xlabel="Bipolar pairs   /   " + UNIT)
    a.grid(axis="y", color="#edf1f3", lw=0.55)


def heat(a, curves, order, k):
    v = curves[curves.feature == k]
    m = v.pivot(index="roi", columns="ms", values="mean").reindex(order).to_numpy() * (
        1 if k == "gain_E" else SCALE
    )
    bound = symmetric(m)
    im = a.imshow(
        m,
        aspect="auto",
        cmap=DIVERGE,
        norm=AsinhNorm(linear_width=bound / 15, vmin=-bound, vmax=bound),
        interpolation="nearest",
    )
    a.axvline(5, color=GRAY, lw=0.5, ls=":")
    for _, h in v[v.in_significant_cluster].groupby("cluster_id"):
        x = int(np.flatnonzero(MS == h.ms.min())[0])
        y = order.index(h.roi.iloc[0])
        a.add_patch(Rectangle((x - 0.45, y - 0.44), len(h) - 0.10, 0.88, fill=False, edgecolor=INK, lw=1.3))
    ticks = np.flatnonzero(MS % 100 == 0)
    a.set(yticks=[], xticks=ticks, xticklabels=MS[ticks], xlabel="Lag from feature center (ms)")
    title(a, "Conditional E weight in M2" if k == "gain_E" else "Contribution to Δr² by lag", None)
    return im


def region_page(dest, note, k, name, order, table, pts, curves):
    track = k == "gain_tracking"
    caption = (
        "Envelope tracking across regions" if track else "Within-band versus global rises across regions"
    )
    contrast = "Aligned minus shifted" if track else "M4 − M3     /     Blue favors G, orange favors L"
    if k == "gain_E":
        caption, contrast = "Envelope gain beyond Mel", "M2 − M1"
        curves = (
            pd.read_csv(V4 / dest.name / "region_filters.csv").query("feature=='E_M2'").assign(feature=k)
        )
    h = 6.9 + 0.32 * len(order)
    fig = plt.figure(figsize=(12.2, h))
    heading(fig, caption, note + "     /     " + contrast + "     /     V4 held-out prediction")
    sub = pts[pts.effect == k]
    vmax = symmetric(sub["mean"] * SCALE)
    xyz = sub[["mni_x", "mni_y", "mni_z"]].to_numpy()
    bg = pd.read_csv(V4 / "pairs_used.csv")
    if dest.name == "sensitivity":
        bg = bg[bg.subject != "sub008"]
    bg = bg[["mni_x", "mni_y", "mni_z"]].to_numpy()
    for left, view, label in [(0.235, "top", "Axial"), (0.627, "side", "Sagittal")]:
        a = fig.add_axes([left, 1 - 4.23 / h, 0.32, 3.1 / h])
        title(a, label, None)
        frame(a, view, large=True)
        ix = [0, 1] if view == "top" else [1, 2]
        a.scatter(*bg[:, ix].T, c="#74899a", s=5, alpha=0.24, lw=0, zorder=2)
        im = a.scatter(
            *xyz[:, ix].T,
            c=sub["mean"] * SCALE,
            cmap=DIVERGE,
            norm=AsinhNorm(linear_width=vmax / 12, vmin=-vmax, vmax=vmax),
            s=27,
            lw=0.52,
            edgecolors=INK,
            zorder=3,
        )
        a.text(0.03, 0.03, "L" if view == "top" else "A", transform=a.transAxes, color=GRAY, fontsize=9)
        a.text(
            0.97,
            0.03,
            "R" if view == "top" else "P",
            ha="right",
            transform=a.transAxes,
            color=GRAY,
            fontsize=9,
        )
    grid = fig.add_gridspec(
        1,
        2,
        left=0.207,
        right=0.958,
        top=1 - 5.02 / h,
        bottom=1.42 / h,
        wspace=0.43,
        width_ratios=[0.94, 1.06],
    )
    region_rain(fig.add_subplot(grid[0, 0]), pts, table, order, k)
    heatmap = heat(fig.add_subplot(grid[0, 1]), curves, order, k)
    for pos, label, pic in [
        (2.55, "Electrodes  ·  Δr² (pp)", im),
        (3.56, "TRF weight" if k == "gain_E" else "Lag  ·  Δr² (pp)", heatmap),
    ]:
        ax = fig.add_axes([0.057, 1 - pos / h, 0.14, 0.113 / h])
        top = pic.norm.vmax
        fig.colorbar(pic, cax=ax, orientation="horizontal", ticks=[-top, 0, top], format="%.2g")
        ax.set_title(label, fontsize=9.2)
    fig.text(0.057, 1 - 1.3 / h, "Bipolar midpoints", weight="bold", fontsize=10)
    fig.text(
        0.057,
        1 - 1.84 / h,
        "Gray      All sampled pairs\nColor     Scored pairs\nMNI       Both hemispheres",
        fontsize=8.4,
        linespacing=1.55,
        color=GRAY,
    )
    direct = pd.read_csv(dest / "between_regions.csv")
    direct = direct[(direct.effect == k) & direct.p_holm.notna()]
    footer = "Direct comparisons are reported separately in the regional matrix."
    if len(direct) == 1:
        d = direct.iloc[0]
        footer = f"Matched {d['first']} vs {d['second']}    /    {d.n} listeners    /    {ptext(d.p_holm)}"
    save(
        fig,
        dest,
        name,
        [
            "Rows give listeners / scored pairs. Distributions show pairs. Tests average pairs within each listener and story family, then weight listeners equally.",
            EXPLORATORY,
            (
                "V4 standardized conditional weights."
                if k == "gain_E"
                else "Heatmap cells sum to the mean gain."
            )
            + " Outlines mark clusters at familywise p < .05. Both color scales use an inverse hyperbolic sine transform.",
            footer,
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
    label = {
        "gain_tracking": "envelope tracking",
        "gain_E": "envelope gain",
        "gain_L-G": "L − G preference",
    }[k]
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
    axis = fig.add_axes(
        [1 - 1.09 / width, 3.45 / (width + 0.32), 0.11 / width, (width - 5.1) / (width + 0.32)]
    )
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
    curves = pd.read_csv(dest / "gain_by_lag.csv")
    pages = [("gain_tracking", "FigS1_regions_E"), ("gain_L-G", "FigS2_regions_G_vs_L")]
    order = (
        table[(table.effect == "gain_E") & (table.n > 0)]
        .sort_values(["n", "pairs", "roi"], ascending=[False, False, True])
        .roi.tolist()
    )
    if (V4 / dest.name / "region_filters.csv").exists():
        pages.append(("gain_E", "FigS1_gain"))
    for k, name in pages:
        region_page(dest, note, k, name, order, table, pts, curves)
        matrix(dest, note, k, name + "_details", order)
    h = 2.38 + max(3, len(order) * 0.30)
    fig = plt.figure(figsize=(11.7, h))
    heading(
        fig,
        "How much does each rise feature add?",
        note + "     /     Same held-out observations for both gains",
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
            EXPLORATORY,
        ],
    )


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


def frame(ax, view, large=False):
    for path, rim in outlines(view):
        ax.add_patch(
            PathPatch(
                path,
                fc="#e6eff4" if rim else "none",
                zorder=int(not rim),
                ec="#445e76" if rim else "#8ea7b9",
                lw=(1.4 if large else 0.8) if rim else (0.65 if large else 0.4),
            )
        )
    if view == "top":
        ax.set(xlim=(-87, 87), ylim=(-116, 85))
    else:
        ax.set(xlim=(88, -119), ylim=(-79, 92))
    ax.set_aspect("equal")
    ax.axis("off")


def location(ax, view, xyz, color):
    frame(ax, view)
    xy = xyz[:, [0, 1] if view == "top" else [1, 2]]
    ax.scatter(*xy.T, s=13, c=color, alpha=0.82, edgecolor="white", lw=0.38, zorder=3)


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


def regional_curves(dest, note):
    """Actual V2 regional slopes on the original 21-bin frame grid."""
    filters = pd.read_csv(dest / "filters.csv")
    regions = filters[filters.roi != "ALL"]
    if regions.empty:
        fig = plt.figure(figsize=(10, 2.2))
        heading(fig, "Temporal filters by region", note)
        fig.text(
            0.057,
            0.35,
            "No region had six listeners with at least four scored families in the basis fits.",
            color=GRAY,
        )
        save(fig, dest, "Regional_TRFs", [])
        return
    rois = regions.groupby("roi").n.first().sort_values(ascending=False)
    height = 2.15 + 2.85 * len(rois)
    fig = plt.figure(figsize=(11.3, height))
    heading(
        fig,
        "Temporal filters by region",
        ("Full sample" if dest.name == "full" else "Sensitivity excluding sub008")
        + "    /    V2 response estimates    /    50 Hz    /    Original frame labels",
    )
    grid = fig.add_gridspec(
        len(rois),
        2,
        left=0.112,
        right=0.961,
        top=1 - 1.19 / height,
        bottom=1.15 / height,
        wspace=0.4,
        hspace=0.78,
    )
    for i, (roi, n) in enumerate(rois.items()):
        sub = regions[regions.roi == roi]
        for j, (keys, labels) in enumerate([(["E"], ["E"]), (["G", "L"], ["B + G", "B + L"])]):
            ax = fig.add_subplot(grid[i, j])
            title(
                ax,
                f"{NAMES.get(roi, roi)}    /    {int(n)} listeners"
                if not j
                else "Global and within-band rises",
            )
            wave(ax, sub, keys, labels, [BLUE, ORANGE])
    save(
        fig,
        dest,
        "Regional_TRFs",
        [
            trf_note(regions, True),
            "Left shows the envelope alone. Right shows slopes from separate V2 models with common controls. Prediction comparisons use the V4 fits.",
        ],
    )


def gain_summary(dest, note, cv, feature, stem, weight=None):
    tests = pd.read_csv(dest / "region_tests.csv")
    if weight:
        curves = pd.read_csv(V4 / dest.name / "region_filters.csv")
        curves = curves[curves.feature == weight]
        selected = tests.roi.isin(curves.loc[curves.in_significant_cluster, "roi"])
    else:
        curves = pd.read_csv(dest / "gain_by_lag.csv")
        selected = tests.exploratory_fdr05
    tests = tests[(tests.effect == feature) & selected].sort_values("n", ascending=False)
    pts = pd.read_csv(dest / "electrodes.csv")
    curves = curves[(curves.feature == (weight or feature)) & curves.roi.isin(tests.roi)]
    curves.merge(
        tests[["roi", "mean", "p_holm", "q_bh"]].rename(columns={"mean": "region_gain"}), on="roi"
    ).to_csv(dest / (stem + ".csv"), index=False)
    h = 2.51 + 1.62 * max(len(tests), 1)
    fig = plt.figure(figsize=(12.6, h))
    heading(
        fig,
        "Envelope tracking by lag"
        if feature == "gain_tracking"
        else "Within-band versus global rises by lag",
        note
        + (
            "    /    Regions with corrected V4 weight clusters"
            if weight
            else "     /     Regions passing the exploratory whole-window test at BH q < .05     /     V4 held-out predictions"
        ),
    )
    for x, label in [
        (0.055, "MNI location"),
        (0.21, "Region"),
        (0.382, "Listeners    /    Δr² (pp)"),
        (0.578, "Mean gain"),
        (
            0.722,
            {"L-G": "Standardized L − G weight", "E_only": "Standardized E weight"}.get(
                weight, "Contribution to Δr² (pp)"
            ),
        ),
    ]:
        fig.text(x, 1 - 0.99 / h, label, weight="bold", fontsize=10)
    if tests.empty:
        fig.text(
            0.5,
            0.49,
            "No eligible region had a corrected weight cluster."
            if weight
            else "No eligible region passed the exploratory whole-window test.",
            ha="center",
        )
    for j, g in enumerate(tests.itertuples()):
        y = 1 - (1.87 + j * 1.62) / h
        c = curves[curves.roi == g.roi].sort_values("ms").copy()
        p = pts[(pts.roi == g.roi) & (pts.effect == feature)]
        d = cv[cv.roi == g.roi]
        v = d.groupby(["subject", "family"])[feature].mean().groupby(level=0).mean()
        if (
            len(v) != g.n
            or len(p) != g.pairs
            or abs(v.mean() - g.mean) > 1e-10
            or len(c) != len(MS)
            or (not weight and abs(c["mean"].sum() - g.mean) > 1e-7)
        ):
            raise ValueError("Mismatch between intervals, pairs or listeners.")
        color = BLUE if g.mean < 0 else ORANGE
        xyz = p[["mni_x", "mni_y", "mni_z"]].to_numpy()
        for left, view in [(0.047, "top"), (0.114, "side")]:
            location(fig.add_axes([left, y - 0.53 / h, 0.073, 1.06 / h]), view, xyz, color)
        fig.text(
            0.21, y + 0.1 / h, fill(NAMES.get(g.roi, g.roi), 20), weight="bold", va="center", fontsize=10
        )
        fig.text(0.21, y - 0.38 / h, f"{g.n} listeners  /  {g.pairs} pairs", color=GRAY, fontsize=8.3)
        gain_rain(fig.add_axes([0.382, y - 0.51 / h, 0.157, 1.06 / h]), v.to_numpy() * 100, color)
        fig.text(0.578, y + 0.22 / h, f"{g.mean * 100:+.4g} pp", color=color, weight="bold", fontsize=11)
        fig.text(0.578, y - 0.06 / h, f"BH q = {g.q_bh:.4g}", weight="bold", fontsize=8.4)
        fig.text(0.578, y - 0.31 / h, ptext(g.p_holm), color=GRAY, fontsize=8.4)
        a = fig.add_axes([0.72, y - 0.51 / h, 0.247, 1.06 / h])
        if not weight:
            c[["mean", "lo", "hi"]] *= SCALE
        timing(a, c, color, MS)
        a.tick_params(axis="x", labelsize=8)
        if j == len(tests) - 1:
            a.set_xlabel("Lag from feature center (ms)", fontsize=8)
    save(
        fig,
        dest,
        stem,
        [
            "Left shows held-out gains. Right shows standardized regression weights from the prediction fits."
            if weight
            else "Mean gain uses all lags. Contributions sum to the gain. Whole-window q values control the false discovery rate across all eligible region × effect tests.",
            "Bars mark clusters at familywise p < .05 across the prediction filters. Shading gives pointwise 95% intervals."
            if weight
            else "Dark bars mark clusters with familywise p < .05 across both gain contrasts and all eligible regions. Shading gives pointwise 95% intervals.",
        ],
    )


def comparison():
    t = pd.read_csv(OUT / "version_comparison.csv")
    versions = sorted(t.version.unique())
    fig = plt.figure(figsize=(11.8, 8.25))
    heading(
        fig,
        "Where did G and L differ across versions?",
        "Full samples    /    Descriptive comparison    /    Blue favors G, orange favors L",
    )
    grid = fig.add_gridspec(
        3,
        len(versions),
        left=0.12,
        right=0.96,
        top=0.84,
        bottom=0.155,
        wspace=0.39,
        hspace=0.78,
        height_ratios=[0.7, 1, 1],
    )
    temporal = t[(t.domain == "region") & t.name.isin(["Temporal_Sup", "Temporal_Mid"])]
    limit = max(0.04, 1.12 * symmetric(temporal.difference_pp))
    for j, version in enumerate(versions):
        x = t[t.version == version]
        ax = fig.add_subplot(grid[0, j])
        rois = ["Temporal_Sup", "Temporal_Mid"]
        r = x[x.domain == "region"].set_index("name").reindex(rois)
        title(ax, version + "    /    " + x.source_metric.iloc[0], "x")
        values = r.difference_pp.to_numpy()
        ax.axvline(0, c=INK, lw=0.7)
        ax.barh([1, 0], values, height=0.47, color=np.where(values > 0, ORANGE, BLUE))
        ax.set(
            xlim=(-limit, limit),
            xticks=[-limit, 0, limit],
            yticks=[1, 0],
            yticklabels=[
                ("STG" if k == 0 else "MTG") + f"   n={int(n)}" for k, n in enumerate(r.n.fillna(0))
            ],
            xlabel="L − G  (pp)",
        )
        for i, net in enumerate(LAYERS):
            a = fig.add_subplot(grid[i + 1, j])
            title(a, net)
            z = x[x.domain == net].assign(layer=lambda d: d.name.astype(int)).sort_values("layer")
            a.axhline(0, c=INK, lw=0.7)
            a.bar(z.layer, z.difference_pp, color=np.where(z.difference_pp > 0, ORANGE, BLUE), width=0.78)
            a.set(xlim=(0.4, 12.6), xticks=[1, 4, 8, 12], xlabel="Layer", ylabel="L − G  (pp)")
            a.yaxis.set_major_locator(MaxNLocator(4))
    save(
        fig,
        OUT,
        "Version_comparison",
        [
            "STG and MTG denote the superior and middle temporal gyri. V2 used shared acoustic and boundary controls. Its historical scores use 1 − SSE/SST.",
            "V4 compares M4 against M3 by held-out Pearson r². Regions without eligible listeners are labeled n=0. The network scores use eight story families.",
            "Network axes scale independently. Changes in estimates across versions include changes in the fitted models and scoring. No cross-version tests are shown.",
        ],
    )


def main():
    cv = pd.read_csv(V4 / "pair_folds.csv")
    if (cv.groupby("subject").family.nunique() >= 4).sum() < 2:
        regional_curves(OUT / "full", "Insufficient prediction coverage")
        return
    comparison()
    for dest, subjects, excluded in cohorts(cv):
        people = pd.read_csv(dest / "listener_scores.csv").set_index("subject")
        note = f"{len(people)} prediction listeners" + (
            "    /    Sensitivity excluding " + excluded if excluded else "    /    Full cohort"
        )
        print("Drawing", note, flush=True)
        fig1(dest, people, note)
        checks(dest, note)
        fig2(dest, people, note)
        region_figures(dest, note)
        regional_curves(dest, note)
        for key, stem in [("gain_tracking", "FigS1_regions_E"), (TARGET, "FigS2_regions_G_vs_L")]:
            gain_summary(dest, note, cv[cv.subject.isin(subjects)], key, stem + "_gain_by_lag")
            gain_summary(
                dest,
                note,
                cv[cv.subject.isin(subjects)],
                key,
                stem + "_lags",
                "E_only" if key == "gain_tracking" else "L-G",
            )
