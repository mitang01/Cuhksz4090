"""Anatomical inventory. Does not use any neural response or statistical result."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .statistics import MIN_N as MIN_REGION_N

INK, BLUE, TEAL, MUTED = "#213849", "#365F83", "#307D7A", "#637785"


def inventory(contacts, pairs):
    valid = contacts[contacts.aal3.str.endswith(("_L", "_R"))].copy()
    valid["roi"] = valid.aal3.str[:-2]
    a = valid.groupby("roi").size().rename("contacts").to_frame()
    a["gray_contacts"] = valid[valid.tissue == "gray"].groupby("roi").size()
    a["pairs"] = pairs.groupby("roi").size()
    for h in ["L", "R"]:
        a["pairs_" + h] = pairs[pairs.hemisphere == h].groupby("roi").size()
    a["listeners"] = pairs.groupby("roi").subject.nunique()
    return (
        a.fillna(0)
        .astype(int)
        .reset_index()
        .sort_values(["listeners", "pairs", "roi"], ascending=[False, False, True])
    )


def plot(contacts, pairs, dest, preview=False):
    table = inventory(contacts, pairs)
    table.to_csv(dest.with_suffix(".csv"), index=False)
    top = table[table.listeners >= MIN_REGION_N]
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.linewidth": 0.55,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "axes.edgecolor": MUTED,
            "pdf.fonttype": 42,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
        }
    ):
        fig = plt.figure(figsize=(8.25, max(6.6, 0.23 * len(top) + 2.3)))
        heading = (
            "Anatomical coverage before channel matching"
            if preview
            else "Anatomical coverage after channel matching"
        )
        fig.text(0.055, 0.942, heading, fontsize=14, weight="bold")
        fig.text(
            0.055,
            0.895,
            f"{contacts.subject.nunique()} listeners     /     {len(contacts):,} contacts     /     {len(pairs):,} candidate pairs     /     {(table.pairs > 0).sum()} AAL3 regions",
            color=MUTED,
            fontsize=9,
        )
        for j, (x, y, title) in enumerate(
            [("x", "y", "a    Axial projection"), ("y", "z", "b    Sagittal projection")]
        ):
            ax = fig.add_axes([0.11, 0.565 - 0.365 * j, 0.31, 0.24])
            ax.axvline(0, color="#dde6ec", lw=0.6)
            ax.axhline(0, color="#dde6ec", lw=0.6)
            for h, col in [("L", BLUE), ("R", TEAL)]:
                v = pairs[pairs.hemisphere == h]
                ax.scatter(v["mni_" + x], v["mni_" + y], s=6, c=col, lw=0, alpha=0.44, label=h)
            ax.set_aspect("equal", adjustable="datalim")
            ax.set_title(title, loc="left", weight="bold", fontsize=9, pad=8)
            ax.set(xlabel=f"MNI {x} (mm)", ylabel=f"MNI {y} (mm)")
            if not j:
                ax.legend(
                    loc="upper right",
                    frameon=False,
                    handletextpad=0.1,
                    borderaxespad=0.1,
                    markerscale=1.5,
                    fontsize=7,
                )
        ax = fig.add_axes([0.65, 0.20, 0.29, 0.605])
        ax.set_title(
            f"c    Regions with ≥{MIN_REGION_N} listeners", loc="left", weight="bold", fontsize=9, pad=8
        )
        if len(top):
            y = np.arange(len(top))
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#e4ebee", lw=0.6)
            ax.barh(y, top.listeners, height=0.57, color=BLUE, alpha=0.83)
            for i, n in enumerate(top.listeners):
                ax.text(n + 0.22, i, str(n), va="center", fontsize=7)
            ax.set(
                yticks=y,
                yticklabels=[k.replace("_", " ") for k in top.roi],
                xlabel="Listeners with an eligible pair",
                xlim=(0, max(top.listeners) + 1.7),
            )
            ax.tick_params(axis="y", length=0, pad=5, labelsize=7.7)
            ax.invert_yaxis()
        else:
            ax.axis("off")
            ax.text(0.2, 0.55, "No region reaches the threshold.", ha="center")
        fig.text(
            0.055,
            0.090,
            "Each point marks one bipolar midpoint in MNI152NLin2009cAsym. Both contacts must be gray matter in the same AAL3 parcel.",
            fontsize=7,
        )
        fig.text(
            0.055,
            0.062,
            "Counts precede neural quality checks and envelope screening. Each listener counts once per region across both hemispheres.",
            fontsize=7,
        )
        fig.savefig(
            dest.with_suffix(".png"), dpi=180 if preview else 600, bbox_inches="tight", pad_inches=0.12
        )
        if not preview:
            fig.savefig(dest.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.12)
        plt.close(fig)
