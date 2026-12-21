"""Audit all 18 recordings or extract bipolar band amplitude at 50 Hz."""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from config import CACHE, CENTER_DELAY, HOME, HZ, REVIEW, ROOT, SUBBANDS, SUBJECTS, V4
from config import V2 as OUT
from scipy import ndimage, signal

from . import anatomy
from .acoustic_features import analysis_mask

LINE = 50
PAD = 2
BAD_MARGIN = 0.30
LIMIT = 10


def recording(sub):
    """Prefer the subject folder. The converter also supported a writable review root."""
    override = HOME / "recordings.csv"
    if override.exists():
        df = pd.read_csv(override, dtype=str, keep_default_na=False)
        if df.subject.duplicated().any() or not set(df.subject) <= set(SUBJECTS):
            raise ValueError("Check subject IDs in recordings.csv")
        if sub in set(df.subject):
            return Path(df.set_index("subject").loc[sub, "h5_path"])
    standard = ROOT / sub / "nk_story.h5"
    review = REVIEW / sub / "nk_story.h5"
    return review if not standard.exists() and review.is_file() else standard


def segments(h):
    segs = [s for rec in h.values() for name, s in rec.items() if name.startswith("segment_")]
    expected = 12 if h.attrs["subject"] == "sub011" else 14
    count = sum(len(s["story_blocks"]) for s in segs)
    if not h.attrs["trigger_qc_pass"] or count != expected:
        raise ValueError(f"Failed DC05 QC in {h.filename}: expected {expected} blocks, found {count}")
    if expected == 12 and "missing_story_blocks" in h.attrs:
        if not np.array_equal(h.attrs["missing_story_blocks"], [13, 14]):
            raise ValueError("sub011: only story positions 13 and 14 should be missing")
    stamps = [s.attrs["nk_start_stamp"] for s in segs]
    if len(set(stamps)) != len(stamps) or len({len(s) for s in stamps}) > 1:
        raise ValueError(f"Ambiguous segment chronology in {h.filename}")
    return sorted(segs, key=lambda s: s.attrs["nk_start_stamp"])


def blocks(h, table):
    segs = segments(h)
    blocks = [(s, b) for s in segs for b in s["story_blocks"][:]]
    # sub011 heard the first 12 positions in trigger order, including any controls.
    for (s, b), r in zip(blocks, table.iloc[: len(blocks)].itertuples(), strict=True):
        fs = int(s.attrs["sampling_rate_hz"])
        start, end = int(b["onset_sample"]), int(b["offset_sample"])
        if fs < 400 or not 0 <= start < end <= len(s["words"]):
            raise ValueError(f"{s.name}: invalid samples or rate")
        yield s, fs, start, end, r


def wav_bounds(on, fs, r):
    """DC05 anchors content onset. Keep native features on the full WAV clock."""
    start = on / fs - r.leading_silence_s
    return start, start + r.wav_duration_s


def audit(table):
    log, listing, matched, pairs = [], [], [], []
    maps, excluded = anatomy.overrides()
    for sub in SUBJECTS:
        with h5py.File(recording(sub), "r") as h:
            if h.attrs["subject"] != sub:
                raise ValueError(f"Subject mismatch in {sub}")
            inputs = []
            for seg in segments(h):
                ch = anatomy.channels(seg)
                inputs.append(ch)
                listing.append(ch.assign(subject=sub, segment=seg.name))
            folder = Path(h.filename).parent
            if not (folder / ("sub-" + sub[3:] + "_electrodes.tsv")).is_file():
                folder = ROOT / sub
            c = anatomy.match(anatomy.contacts(sub, folder), inputs, maps, excluded)
            matched.append(c)
            pairs.append(anatomy.pairs(c))
            last = {}
            for seg, fs, on, off, r in blocks(h, table):
                wav, stop = wav_bounds(on, fs, r)
                content_end = stop - r.trailing_silence_s
                # The last pulse can end early. It is only a gross timing check.
                ok = (
                    wav >= max(0, last.get(seg.name, 0) - 0.001)
                    and stop <= len(seg["words"]) / fs + 0.001
                    and -0.5 <= stop - off / fs <= 5
                )
                last[seg.name] = stop
                log.append(
                    dict(
                        subject=sub,
                        h5=h.filename,
                        anatomy=str(folder),
                        segment=seg.name,
                        order=r.order,
                        audio=r.audio,
                        condition=r.condition,
                        include_in_fit=r.material_role == "natural_story",
                        fs=fs,
                        on=on,
                        off=off,
                        voice_s=on / fs if r.audio != "story18" else np.nan,
                        silence_s=r.leading_silence_s,
                        leading_silence_s=r.leading_silence_s,
                        trailing_silence_s=r.trailing_silence_s,
                        wav_s=wav,
                        wav_end_s=stop,
                        wav_duration_s=r.wav_duration_s,
                        content_start_s=on / fs,
                        expected_content_end_s=content_end,
                        content_duration_s=r.content_duration_s,
                        last_fall_s=off / fs,
                        last_fall_minus_expected_end_s=off / fs - content_end,
                        wav_end_minus_last_fall_s=stop - off / fs,
                        ok=ok,
                    )
                )
    contacts = pd.concat(matched, ignore_index=True)
    pairs = pd.concat(pairs, ignore_index=True)
    log = pd.DataFrame(log)
    pd.concat(listing, ignore_index=True).to_csv(OUT / "channels.csv", index=False)
    contacts.to_csv(OUT / "contacts.csv", index=False)
    contacts[contacts.code < 0].to_csv(OUT / "channel_issues.csv", index=False)
    log.to_csv(OUT / "alignment_audit.csv", index=False)
    pairs.to_csv(OUT / "pairs.csv", index=False)
    keep = pairs[pairs.include == 1].copy()
    keep["pair"] = keep.groupby("subject").cumcount()
    keep.to_csv(OUT / "pairs_used.csv", index=False)
    report = pd.DataFrame(index=pd.Index(SUBJECTS, name="subject"))
    report["blocks"] = log.groupby("subject").size()
    report["natural_clips"] = log.groupby("subject").include_in_fit.sum()
    report["controls"] = report.blocks - report.natural_clips
    report["contacts"] = contacts.groupby("subject").size()
    report["unresolved"] = contacts[contacts.code < 0].groupby("subject").size()
    report["eligible_pairs"] = keep.groupby("subject").size()
    report["alignment_flags"] = (~log.ok).groupby(log.subject).sum()
    report = report.fillna(0).astype(int)
    report.to_csv(OUT / "audit_summary.csv")
    print(report.to_string(), flush=True)
    if not log.ok.all():
        raise ValueError("Review flagged alignment_audit.csv rows before fitting")
    if keep.empty or (report.unresolved == report.contacts).any():
        raise ValueError("Check channel_issues.csv and contact names")
    if (report.eligible_pairs == 0).any():
        print("Warning: participants with zero eligible pairs cannot contribute to this analysis.")
    return keep


def robust(x):
    d = x - np.median(x, axis=0)
    return abs(d) / np.maximum(1.4826 * np.median(abs(d), axis=0), 1e-8)


def band_amplitude(w, fs, idx):
    """w is native offset-binary data [time, pair, 2]. Filter with continuous padding."""
    raw = w.astype(float) - 32768
    x = raw[:, :, 0] - raw[:, :, 1]
    rails = (abs(raw) >= 32766).any(2)
    flat = ndimage.maximum_filter1d(raw, fs // 4, axis=0) == ndimage.minimum_filter1d(raw, fs // 4, axis=0)
    bad = rails | flat.any(2) | (robust(x) > LIMIT) | (robust(np.diff(x, axis=0, prepend=x[:1])) > LIMIT)
    for j in range(x.shape[1]):
        good = np.flatnonzero(~bad[:, j])
        if len(good) < fs:
            bad[:, j] = True
            x[:, j] = 0
        else:
            a = np.flatnonzero(bad[:, j])
            x[a, j] = np.interp(a, good, x[good, j])
    x = signal.sosfiltfilt(signal.butter(3, 1, "high", fs=fs, output="sos"), x, axis=0)
    for f in range(LINE, 161, LINE):
        b, a = signal.iirnotch(f, 30, fs=fs)
        x = signal.filtfilt(b, a, x, axis=0)
    total = np.zeros_like(x)
    for lo, hi in SUBBANDS:
        sos = signal.butter(3, [lo, hi], fs=fs, btype="bandpass", output="sos")
        subband = signal.sosfiltfilt(sos, x, axis=0)
        total += np.log(np.maximum(abs(signal.hilbert(subband, axis=0)), 1e-8)) / len(SUBBANDS)
    y = signal.sosfiltfilt(signal.butter(6, 15, fs=fs, output="sos"), total, axis=0)
    bad |= robust(y) > LIMIT
    bad = ndimage.maximum_filter1d(bad, 2 * round(fs * BAD_MARGIN) + 1, axis=0)
    out = y[idx].copy()
    out[bad[idx]] = np.nan
    return out


def modulation(y):
    # Work within a single WAV. Fill holes for filtering only and restore the mask.
    sos = signal.butter(3, [0.01, 8], btype="bandpass", fs=HZ, output="sos")
    good = np.isfinite(y)
    x = y.copy()
    for j in range(y.shape[1]):
        where = np.flatnonzero(good[:, j])
        x[:, j] = np.interp(np.arange(len(y)), where, y[where, j]) if len(where) > 1 else 0
    smooth = signal.sosfiltfilt(sos, x, axis=0, padtype="even", padlen=min(len(y) - 1, 30 * HZ))
    smooth[~good] = np.nan
    return smooth


def extract(r, tab, ticks, row):
    n = row.native_frames
    with h5py.File(r.h5, "r") as h:
        seg = h[r.segment]
        fs = int(seg.attrs["sampling_rate_hz"])
        blocks = seg["story_blocks"][:]
        if (
            h.attrs["subject"] != r.subject
            or not h.attrs["trigger_qc_pass"]
            or fs != r.fs
            or not np.any((blocks["onset_sample"] == r.on) & (blocks["offset_sample"] == r.off))
            or abs(r.on / fs - r.leading_silence_s - r.wav_s) > 1.0e-6
        ):
            raise ValueError(f"Raw recording changed since V2 audit for {r.subject} {r.audio}")
        codes = seg["channel_codes"][:]

        def column(code):
            hits = np.flatnonzero(codes == code)
            if len(hits) != 1:
                raise ValueError(f"{r.subject} ambiguous channel {code}")
            return hits[0]

        cols = np.array([[column(x), column(y)] for x, y in zip(tab.code1, tab.code2)])
        i0 = max(0, round((r.wav_s - PAD) * fs))
        i1 = min(len(seg["words"]), round((r.wav_end_s + PAD) * fs))
        idx = np.rint((r.wav_s + np.arange(4, n) / HZ - CENTER_DELAY) * fs).astype(int) - i0
        nominal = np.rint((r.wav_s + np.arange(n) / HZ) * fs).astype(int) - i0
        idx = np.r_[nominal, idx]
        if idx.min() < 0 or idx.max() >= i1 - i0:
            raise ValueError("Incomplete band amplitude support")
        words = seg["words"][i0:i1]
        raw = np.column_stack(
            [band_amplitude(words[:, c], fs, idx) for c in np.array_split(cols, (len(cols) + 7) // 8)]
        )
    basis, raw = raw[:n], raw[n:]
    frac = np.isfinite(basis[analysis_mask(row)]).mean(0)
    basis[:, frac < 0.8] = np.nan
    np.savez(
        OUT / "cache" / f"{r.subject}_{r.audio}.npz",
        y=basis.astype("f4"),
        pairs=tab[["first", "second"]].to_numpy(str),
    )
    ticks = ticks - 4  # band amplitude starts at the first non-placeholder acoustic frame
    fraction = np.isfinite(raw[ticks]).mean(0)
    raw[:, fraction < 0.8] = np.nan
    filtered = modulation(raw)
    np.savez(
        CACHE / f"{r.subject}_{r.audio}.npz",
        y=filtered[ticks].astype("f4"),
        original=raw[ticks].astype("f4"),
        pairs=tab[["first", "second"]].to_numpy(str),
    )
    return frac, fraction


def preprocess():
    audit = pd.read_csv(OUT / "alignment_audit.csv", float_precision="round_trip")
    pairs = pd.read_csv(OUT / "pairs_used.csv", keep_default_na=False, float_precision="round_trip")
    order = pd.read_csv(OUT / "order.csv", float_precision="round_trip").sort_values("order")
    clips = {r.audio: r for r in order.itertuples()}
    if (
        set(audit.subject) != set(SUBJECTS)
        or len(audit) != 250
        or audit.include_in_fit.sum() != 215
        or not audit.ok.all()
        or audit.duplicated(["subject", "audio"]).any()
    ):
        raise ValueError("Expected 250 audited presentations including 215 natural clips in 18 listeners")
    old_log = []
    log = []
    for sub, rows in audit.groupby("subject"):
        if (
            rows.sort_values("order").audio.tolist()
            != order.audio.iloc[: 12 if sub == "sub011" else 14].tolist()
        ):
            raise ValueError(f"{sub} unexpected schedule")
        tab = pairs[pairs.subject == sub].sort_values("pair")
        if tab.empty:
            continue
        if not np.array_equal(tab.pair, np.arange(len(tab))):
            raise ValueError(f"{sub} incorrect pair order")
        for r in rows[rows.include_in_fit].itertuples():
            with np.load(CACHE / f"{r.audio}.npz") as z:
                ticks = z["ticks"]
            frac, fraction = extract(r, tab, ticks, clips[r.audio])
            old_log.extend(
                [sub, r.audio, r.wav_s, r.voice_s, x, y, v]
                for x, y, v in zip(tab["first"], tab.second, frac)
            )
            log.extend([sub, r.audio, j, value] for j, value in enumerate(fraction))
            print(sub, r.audio, "usable pairs", sum(fraction >= 0.8), flush=True)
    pd.DataFrame(log, columns=["subject", "audio", "pair", "valid_fraction"]).to_csv(
        V4 / "preprocess_qc.csv", index=False
    )
    audit.to_csv(V4 / "alignment_audit.csv", index=False)
    pairs.to_csv(V4 / "pairs_used.csv", index=False)

    pd.DataFrame(
        old_log, columns=["subject", "audio", "wav_s", "voice_s", "first", "second", "fraction_valid"]
    ).to_csv(OUT / "preprocess_qc.csv", index=False)
