"""Pair the archived native 50 Hz predictors with the raw bipolar recordings."""

import h5py
import numpy as np
import pandas as pd
from scipy import ndimage, signal
from scipy.io.wavfile import read
from trf import ARCHIVE, CACHE, CENTER_DELAY, HZ, LAGS, OLD, OUT, RAW, require, stories

RATE = 16000
LIMIT = 10
PAD = 2
BAD_MARGIN = 0.30
LINE = 50


def triangles(edges):
    hz = np.fft.rfftfreq(1024, 1 / RATE)[:, None]
    left = (hz - edges[:-2]) / np.diff(edges)[:-1]
    right = (edges[2:] - hz) / np.diff(edges)[1:]
    return np.minimum(left, right).clip(0) * 2 / (edges[2:] - edges[:-2])


def mel_bank():
    # Match the original 32 Slaney-normalized, non-HTK Mel bands.
    step = np.log(6.4) / 27
    m = np.linspace(60 * 3 / 200, 15 + np.log(7800 / 1000) / step, 34)
    return triangles(np.where(m < 15, m * 200 / 3, 1000 * np.exp(step * (m - 15))))


def acoustic(row):
    """Load the exact colleague-supplied E/Mel arrays and mask. Never resample either."""
    n = row.native_frames
    with np.load(ARCHIVE / row.file, allow_pickle=False) as z:
        t = z["time_s"]
        valid = z["acoustic_valid"]
        e = z["envelope_log_rms"]
        mel = z["mel_log10_power"]
        if (
            z["sampling_hz"] != HZ
            or str(z["audio"]) != row.audio
            or str(z["family"]) != row.family
            or e.shape != (n, 1)
            or mel.shape != (n, 32)
            or valid.dtype != bool
            or not np.array_equal(valid, np.arange(n) >= 4)
            or not np.allclose(t, np.arange(n) / HZ, rtol=0, atol=1e-8)
        ):
            raise ValueError(f"Unexpected 50 Hz archive for {row.audio}")
    features = np.full((n, 36), np.nan)
    features[valid, :32] = mel[valid]
    features[valid, 32] = e[valid, 0]
    amplitude = 10 ** (features[:, :32] / 2)
    step = round(0.040 * HZ)
    delta = amplitude[step:] - amplitude[:-step]
    features[step:, 33] = delta.sum(1).clip(0)
    features[step:, 34] = delta.clip(0).sum(1)

    # Use WAVs only for clock validation, the separate filterbank check and the illustration.
    rate, w = read(RAW / "stimuli_wav" / (row.audio + ".wav"))
    if rate != 44100 or w.ndim != 1 or w.dtype != np.int16 or abs(len(w) / rate - row.wav_duration_s) > 1.0e-6:
        raise ValueError(f"{row.audio} unexpected waveform")
    audio = signal.resample_poly(w.astype("f4") / 32768, 160, 441)
    win = signal.windows.hann(1024, sym=False)
    windows = np.lib.stride_tricks.sliding_window_view(audio, 1024)
    erb = np.expm1(np.linspace(np.log1p(0.00437 * 180), np.log1p(0.00437 * 7000), 130)) / 0.00437
    bank = triangles(erb)
    mel_check = mel_bank()
    for j in np.array_split(np.flatnonzero(valid), 8):
        start = j * 320 - 1120  # 64 ms Hann window centered 38 ms before label
        power = abs(np.fft.rfft(windows[start] * win)) ** 2
        features[j, 35] = np.sqrt(power @ bank).mean(1)
        wave_e = np.log(np.maximum(np.sqrt(power.sum(1)) / 1024, 1.0e-8))
        wave_m = np.log10(np.maximum(power @ mel_check, 1.0e-10))
        if np.max(abs(wave_e - e[j, 0])) > 0.002 or np.max(abs(wave_m - mel[j])) > 0.005:
            raise ValueError(f"{row.audio} WAV and archived feature timing disagree")

    center = t - CENTER_DELAY
    # Reserve a second at both edges including space for the bracketing network frames.
    keep = valid & (center >= 1) & (center < (n - HZ - 1) / HZ)
    keep &= (center >= row.leading_silence_s) & (center < row.content_end_wav_s)
    ticks = np.flatnonzero(keep)
    if len(ticks) <= 500 or not np.isfinite(features[ticks[0] - LAGS.max() : ticks[-1] - LAGS.min() + 1]).all():
        raise ValueError(f"Incomplete feature history in {row.audio}")
    np.savez(CACHE / f"{row.audio}.npz", features=features, ticks=ticks, hz=HZ, delay=CENTER_DELAY)
    return {
        "audio": row.audio,
        "frames": n,
        "used": len(ticks),
        "source": row.file,
        "hz": HZ,
        "start_s": center[ticks[0]],
        "last_s": center[ticks[-1]],
        "center_minus_label_ms": -38,
        "max_E_copy_error": np.max(abs(features[valid, 32] - e[valid, 0])),
        "max_Mel_copy_error": np.max(abs(features[valid, :32] - mel[valid])),
    }


def robust(x):
    d = x - np.median(x, axis=0)
    return abs(d) / np.maximum(1.4826 * np.median(abs(d), axis=0), 1e-8)


def hfa(w, fs, idx):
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
    for lo in range(70, 150, 10):
        sos = signal.butter(3, [lo, lo + 10], fs=fs, btype="bandpass", output="sos")
        subband = signal.sosfiltfilt(sos, x, axis=0)
        total += np.log(np.maximum(abs(signal.hilbert(subband, axis=0)), 1e-8)) / 8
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


def extract(r, tab, ticks, n):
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
        if idx[0] < 0 or idx[-1] >= i1 - i0:
            raise ValueError("Incomplete HFA support")
        words = seg["words"][i0:i1]
        raw = np.column_stack([hfa(words[:, c], fs, idx) for c in np.array_split(cols, (len(cols) + 7) // 8)])
    ticks = ticks - 4  # HFA starts at the first non-placeholder acoustic frame
    fraction = np.isfinite(raw[ticks]).mean(0)
    raw[:, fraction < 0.8] = np.nan
    filtered = modulation(raw)
    np.savez(
        CACHE / f"{r.subject}_{r.audio}.npz",
        y=filtered[ticks].astype("f4"),
        original=raw[ticks].astype("f4"),
        pairs=tab[["first", "second"]].to_numpy(str),
    )
    return fraction


def main():
    require("audit")
    audit = pd.read_csv(OLD / "alignment_audit.csv")
    # Require one intact V2 schedule. No participant is silently dropped.
    subjects = {f"sub{i:03d}" for i in (1, 2, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 17, 18, 19, 20, 21, 23)}
    if set(audit.subject) != subjects or len(audit) != 250 or audit.include_in_fit.sum() != 215:
        raise ValueError("Expected 250 V2 presentations and 215 natural-story clips in 18 listeners")
    if set(audit.loc[audit.include_in_fit, "audio"]) != set(stories().audio):
        raise ValueError("V2 audit and clips disagree")
    pairs = pd.read_csv(OLD / "pairs_used.csv", keep_default_na=False)
    order = pd.read_csv(OLD / "order.csv").sort_values("order")
    if (
        not audit.ok.all()
        or audit.duplicated(["subject", "audio"]).any()
        or not set(pairs.subject) <= set(audit.subject)
    ):
        raise ValueError("Invalid V2 audit")
    timing = pd.DataFrame([acoustic(r) for r in stories().itertuples()])
    timing.to_csv(OUT / "acoustic_qc.csv", index=False)
    print(timing.to_string(index=False), flush=True)
    log = []
    for sub, rows in audit.groupby("subject"):
        if rows.sort_values("order").audio.tolist() != order.audio.iloc[: 12 if sub == "sub011" else 14].tolist():
            raise ValueError(f"{sub} unexpected schedule")
        tab = pairs[pairs.subject == sub].sort_values("pair")
        if tab.empty:
            continue
        if not np.array_equal(tab.pair, np.arange(len(tab))):
            raise ValueError(f"{sub} incorrect pair order")
        for r in rows[rows.include_in_fit].itertuples():
            with np.load(CACHE / f"{r.audio}.npz") as z:
                ticks, n = z["ticks"], len(z["features"])
            fraction = extract(r, tab, ticks, n)
            log.extend([sub, r.audio, j, value] for j, value in enumerate(fraction))
            print(sub, r.audio, "usable pairs", sum(fraction >= 0.8), flush=True)
    pd.DataFrame(log, columns=["subject", "audio", "pair", "valid_fraction"]).to_csv(
        OUT / "preprocess_qc.csv", index=False
    )
    audit.to_csv(OUT / "alignment_audit.csv", index=False)
    pairs.to_csv(OUT / "pairs_used.csv", index=False)


if __name__ == "__main__":
    main()
