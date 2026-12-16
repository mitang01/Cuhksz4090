#!/usr/bin/env python3
"""Plot saved DC05 detections. Optionally run nk_story.py for missing exports."""

import argparse
import math
import os
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np


BASE = Path("/share/workspace3/ieeg/seeg/story_listen_v2")
SUBJECTS = "sub004 sub005 sub009 sub011 sub012 sub017 sub021 sub023".split()
ON, OFF, SIGNAL = "#007951", "#ba3f1f", "#153d66"


def find_export(args, subject):
    local = args.output_root / subject / "nk_story.h5"
    original = args.base / subject / "nk_story.h5"
    for path in (local, original):
        if path.is_file():
            return path
    if args.converter is None:
        raise FileNotFoundError(f"No export at {original} or {local}. Supply --converter.")

    # The original converter returns 1 for a count mismatch even after saving.
    result = subprocess.run([
        sys.executable, str(args.converter), "--base", str(args.base),
        "--subjects", subject, "--output-root", str(args.output_root),
    ])
    if result.returncode not in (0, 1) or not local.is_file():
        raise RuntimeError(f"Conversion exited with {result.returncode}. No usable export at {local}")
    return local


def block_report(blocks, hz):
    lines = ["Block   Onset (s)   Offset (s)   Duration (s)   Prior gap (s)"]
    previous = None
    for row in blocks:
        start, stop = int(row["onset_sample"]), int(row["offset_sample"])
        onset = start / hz if start >= 0 else np.nan
        offset = stop / hz if stop >= 0 else np.nan
        gap = onset - previous if previous is not None else np.nan
        lines.append(f"{row['block']:5d} {onset:11.4f} {offset:12.4f} "
                     f"{offset - onset:14.4f} {gap:15.4f}")
        previous = offset
    return lines


def plot_row(ax, x, hz, start, stop, blocks, attrs, limits):
    # Keep both extrema of every time bin so short pulses remain visible.
    y = x[start:stop]
    step = max(1, math.ceil(len(y) / 4000))
    bins = np.arange(0, len(y), step)
    t = (start + bins) / hz
    bottom = np.minimum.reduceat(y, bins)
    top = np.maximum.reduceat(y, bins)
    ax.fill_between(t, bottom, top, color=SIGNAL, linewidth=0)
    ax.plot(t, top, color=SIGNAL, lw=0.65)
    ax.plot(t, bottom, color=SIGNAL, lw=0.65)
    for key in ("low_threshold", "high_threshold"):
        if key in attrs:
            ax.axhline(attrs[key], color="#8752ae", lw=0.8, ls="--")

    for row in blocks:
        a, b = int(row["onset_sample"]), int(row["offset_sample"])
        left = max(start, a)
        right = min(stop, b if b >= 0 else len(x))
        if left >= right:
            continue
        ax.axvspan(left / hz, right / hz, color="#d9eee6", zorder=0)
        label = str(row["block"]) + ("*" if a < 0 or b < 0 else "")
        ax.text((left + right) / (2 * hz), 0.94, label, ha="center", va="top",
                transform=ax.get_xaxis_transform(), weight="bold", color="#153d40")
        if start <= a < stop:
            ax.axvline(a / hz, color=ON, lw=1.5)
        if start < b <= stop:
            ax.axvline(b / hz, color=OFF, lw=1.5)
    ax.set_xlim(start / hz, stop / hz)
    ax.set_ylim(*limits)
    ax.ticklabel_format(style="plain", useOffset=False)
    ax.tick_params(labelsize=9, length=3, colors="#354957")
    ax.grid(axis="x", color="#cbd6df", lw=0.5)
    for spine in ax.spines.values():
        spine.set_color("#ced8de")


def plot_segment(seg, folder, title, seconds):
    import matplotlib.pyplot as plt

    attrs = seg.attrs
    hz = float(attrs["sampling_rate_hz"])
    if "dc05_column" not in attrs:
        raise ValueError(f"{seg.name} has no DC05 column. {attrs.get('trigger_status', '')}")
    column = int(attrs["dc05_column"])
    x = seg["words"][:, column]
    blocks = seg["story_blocks"][:]
    minimum, maximum = int(x.min()), int(x.max())
    span = max(1, maximum - minimum)
    limits = minimum - 0.1 * span, maximum + 0.27 * span
    folder.mkdir(parents=True, exist_ok=True)
    status = attrs.get("trigger_status", "unknown")
    lines = [
        title, f"Segment status: {status}", f"Sample rate: {hz:g} Hz",
        f"DC05 column: {column} (zero-based), range: {minimum} to {maximum} ADC words",
        f"Thresholds: low {attrs.get('low_threshold', '?')}, high {attrs.get('high_threshold', '?')}",
        "Times are relative to segment start. NaN marks an unavailable value.",
        "", *block_report(blocks, hz),
    ]
    (folder / "blocks.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def draw(filename, windows):
        count = len(windows)
        fig, axes = plt.subplots(count, 1, figsize=(16, 1.65 * count + 1.45), squeeze=False)
        try:
            fig.suptitle(title, x=0.062, ha="left", fontsize=15, weight="bold")
            fig.text(0.062, 1 - 0.73 / fig.get_figheight(),
                     "DC05 in native ADC words     |     Green onset     |     Orange offset"
                     "     |     Dashed thresholds     |     * Missing boundary", fontsize=10)
            for ax, (start, stop) in zip(axes[:, 0], windows):
                plot_row(ax, x, hz, start, stop, blocks, attrs, limits)
            axes[-1, 0].set_xlabel("Seconds from segment start")
            fig.subplots_adjust(left=0.062, right=0.982, hspace=0.35,
                                top=1 - 0.92 / fig.get_figheight(),
                                bottom=0.58 / fig.get_figheight())
            fig.savefig(folder / filename, dpi=150)
        finally:
            plt.close(fig)

    def windows(width):
        return [(i, min(i + width, len(x))) for i in range(0, len(x), width)]

    draw("overview.png", windows(math.ceil(len(x) / 5)))
    detail = windows(max(1, round(seconds * hz)))
    for i in range(0, len(detail), 5):
        draw(f"detail_{i // 5 + 1:03d}.png", detail[i:i + 5])
    print(f"  {len(blocks)} blocks, {status}. Plots and timings in {folder}", flush=True)


def review(args, subject):
    path = find_export(args, subject)
    errors = []
    with h5py.File(path, "r") as h:
        if h.attrs["subject"] != subject:
            raise ValueError(f"Subject mismatch in {path}")
        count = int(h.attrs["story_blocks"])
        expected = int(h.attrs["expected_story_blocks"])
        qc = "PASS" if h.attrs["trigger_qc_pass"] else "REVIEW"
        print(f"{subject}  {qc}  {count}/{expected} blocks  {path}", flush=True)
        for name in sorted(h):
            if not name.startswith("recording_"):
                continue
            for key in sorted(h[name]):
                if not key.startswith("segment_"):
                    continue
                folder = args.output_root / subject / "qc" / name / key
                title = f"{subject}   /   {name}   /   {key}     {qc}    {count}/{expected} blocks in subject"
                try:
                    plot_segment(h[name][key], folder, title, args.seconds_per_row)
                except (KeyError, OSError, ValueError, IndexError) as exc:
                    errors.append(f"{name}/{key}: {exc}")
    if errors:
        raise RuntimeError("\n".join(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--converter", type=Path, help="Path to the original nk_story.py")
    parser.add_argument("--subjects", nargs="+", default=SUBJECTS)
    parser.add_argument("--seconds-per-row", type=float, default=120)
    args = parser.parse_args()
    if not math.isfinite(args.seconds_per_row) or args.seconds_per_row <= 0:
        parser.error("--seconds-per-row must be finite and positive")
    args.output_root.mkdir(parents=True, exist_ok=True)
    os.environ["MPLBACKEND"] = "Agg"
    os.environ.setdefault("MPLCONFIGDIR", str(args.output_root / ".matplotlib"))
    failed = []
    for subject in args.subjects:
        try:
            review(args, subject)
        except (OSError, KeyError, ValueError, RuntimeError) as exc:
            print(f"{subject}: {exc}", file=sys.stderr)
            failed.append(subject)
    if failed:
        print("Could not complete QC plots for " + ", ".join(failed), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
