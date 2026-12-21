"""Original 50 Hz features and the two acoustic designs used in the study."""

import re
import wave
from pathlib import Path

import numpy as np
import pandas as pd
from config import CACHE, CENTER_DELAY, FEAT, HOME, HZ, LAGS, ROOT, TEXTGRIDS, V2, V4
from scipy import signal
from scipy.io import wavfile

CONTROLS = {"story17": "word_combination_control", "story18": "acoustic_playback_control"}


def wav_path(name):
    return ROOT / "stimuli_wav" / (name if name.lower().endswith(".wav") else name + ".wav")


def wav_duration(name):
    # The archived feature duration is rounded up to the 16 kHz resampling grid.
    with wave.open(str(wav_path(name)), "rb") as w:
        return w.getnframes() / w.getframerate()


def events():
    """One presentation per row, including controls in their original positions."""
    path = ROOT / "event_stimuli.csv"
    raw = pd.read_csv(path, encoding="utf-8-sig", skipinitialspace=True, dtype=str, keep_default_na=False)
    raw.columns = raw.columns.str.strip().str.lower()
    required = ["trigger_label", "stimuli_filename", "silence"]
    if not raw.columns.is_unique or not set(required) <= set(raw.columns):
        raise ValueError(f"{path}: expected {required}. Headers: {raw.columns.tolist()!r}")
    labels = raw["trigger_label"].str.strip().str.lower()
    onsets = [f"onset_{i}" for i in range(1, 15)]
    offsets = [f"offset_{i}" for i in range(1, 15)]
    if sorted(labels) != sorted(onsets + offsets):
        raise ValueError(f"{path}: expected one onset and one offset for each ID 1–14")
    raw["stimuli_filename"] = [Path(s.strip().replace("\\", "/")).name for s in raw["stimuli_filename"]]
    raw = raw.set_index(labels)
    a = raw.loc[onsets, required].reset_index(drop=True)
    ends = raw.loc[offsets, required].reset_index(drop=True)
    mismatch = a["stimuli_filename"] != ends["stimuli_filename"]
    if mismatch.any():
        raise ValueError(
            f"{path}: mismatched onset and offset filenames for {a.loc[mismatch, 'trigger_label'].tolist()}"
        )
    a["order"] = np.arange(1, 15)
    a["audio"] = [Path(s).stem for s in a["stimuli_filename"]]
    a["silence"] = pd.to_numeric(a["silence"])  # Legacy column for leading silence.
    a["leading_silence_s"] = a["silence"]
    a["trailing_silence_s"] = pd.to_numeric(ends["silence"])

    m = pd.read_csv(FEAT / "clips.csv", encoding="utf-8-sig")
    if set(a.audio) != set(m.audio) or a.audio.duplicated().any():
        raise ValueError(f"{path}: expected every WAV name from clips.csv exactly once per onset")
    a = a.merge(m, on="audio", how="left", validate="one_to_one").sort_values("order")
    a["condition"] = a.audio.map(CONTROLS).fillna("natural_story")
    if not (a.material_role.eq("natural_story") == a.condition.eq("natural_story")).all():
        raise ValueError("Check clips.csv: only story17 and story18 should be controls")
    a["wav_duration_s"] = a.stimuli_filename.map(wav_duration)
    if not np.allclose(a.wav_duration_s, a.duration_s, rtol=0, atol=1 / 16000 + 1e-8):
        raise ValueError("WAV duration differs from the feature archive by more than one 16 kHz sample")
    a["content_end_wav_s"] = a.wav_duration_s - a.trailing_silence_s
    a["content_duration_s"] = a.content_end_wav_s - a.leading_silence_s
    valid = a.leading_silence_s.ge(0) & a.trailing_silence_s.ge(0) & a.content_duration_s.gt(0)
    if not valid.all():
        raise ValueError(f"Invalid leading/trailing silence in seconds: {a.loc[~valid, 'audio'].tolist()}")
    return a.reset_index(drop=True)


def analysis_mask(row):
    """Keep natural-story target times inside both the content and the WAV edge guard."""
    tick = np.arange(row.native_frames)
    t = tick / HZ
    return (
        (row.material_role == "natural_story")
        & (tick >= HZ)
        & (tick < row.native_frames - HZ)
        & (t >= row.leading_silence_s)
        & (t < row.content_end_wav_s)
    )


def audio16(row):
    sr, w = wavfile.read(wav_path(row.stimuli_filename))
    if w.ndim != 1 or sr != 44100 or w.dtype != np.int16:
        raise ValueError(f"{row.audio}: expected the original mono 44100 Hz PCM16 WAV")
    return signal.resample_poly(w.astype("f4") / 32768, 160, 441)


def phone_features(path, t):
    """Rebuild the two columns used by the basis models from a long-format Praat tier."""
    text = path.read_text(encoding="utf-8-sig")
    if text.count('name = "phones"') != 1:
        raise ValueError(f"Expected one phones tier in {path}")
    body = text.split('name = "phones"')[1].split("item [")[0]
    rows = re.findall(r'xmin = ([.0-9]+)\s+xmax = ([.0-9]+)\s+text = "([^"]*)"', body)
    if not rows or abs(float(rows[-1][1]) - t[-1]) > 0.1:
        raise ValueError(f"Incomplete phone annotation in {path}")
    p = np.zeros((len(t), 2))
    for a, b, s in rows:
        if s in ("", "sil", "sp", "spn", "<unk>"):
            continue
        a, b = float(a), float(b)
        k = np.searchsorted(t, a)
        if k < len(t):
            p[k, 0] += 1
            p[(t >= a) & (t < b), 1] = 1
    return p


def phones(table):
    source = HOME / "phones.npz"
    values = {}
    for row in table.itertuples():
        with np.load(FEAT / row.file) as archive:
            t = archive["time_s"]
        if source.is_file():
            with np.load(source) as z:
                p = z[row.audio][:, :2].astype(float)
        else:
            p = phone_features(TEXTGRIDS / (row.audio + ".TextGrid"), t)
        if p.shape != (len(t), 2) or not np.isfinite(p).all() or not p[:, 0].any():
            raise ValueError(f"Check phones for {row.audio}")
        values[row.audio] = p
    np.savez_compressed(V2 / "phones.npz", **values)
    return values


RATE = 16000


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


def spectra(audio, valid):
    """Yield power and the corresponding acoustic predictors in bounded batches."""
    win = signal.windows.hann(1024, sym=False)
    windows = np.lib.stride_tricks.sliding_window_view(audio, 1024)
    bank = mel_bank()
    for j in np.array_split(np.flatnonzero(valid), 8):
        start = j * 320 - 1120  # 64 ms Hann window centered 38 ms before label
        power = abs(np.fft.rfft(windows[start] * win)) ** 2
        log_rms = np.log(np.maximum(np.sqrt(power.sum(1)) / 1024, 1.0e-8))
        mel = np.log10(np.maximum(power @ bank, 1.0e-10))
        yield j, power, log_rms, mel


def rises(amplitude):
    """Global rise, sum of within-band rises and spectral flux over 40 ms."""
    step = round(0.040 * HZ)
    delta = np.full_like(amplitude, np.nan, dtype=float)
    delta[step:] = amplitude[step:] - amplitude[:-step]
    return delta.sum(1).clip(0), delta.clip(0).sum(1), np.linalg.norm(delta, axis=1)


def acoustic(row, phone):
    """Load the exact colleague-supplied E/Mel arrays and mask. Never resample either."""
    n = row.native_frames
    with np.load(FEAT / row.file, allow_pickle=False) as z:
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
    features[:, 33], features[:, 34], flux = rises(amplitude)

    fields = dict(
        E=e[:, 0].astype(float),
        M=mel.astype(float),
        P=phone.copy(),
        S=amplitude.sum(1),
        F=flux,
        G=features[:, 33].copy(),
        L=features[:, 34].copy(),
    )
    for v in fields.values():
        v[:6] = np.nan
    np.savez(V2 / "cache" / f"{row.audio}.npz", **fields)

    # Use WAVs only for clock validation, the separate filterbank check and the illustration.
    rate, w = wavfile.read(ROOT / "stimuli_wav" / (row.audio + ".wav"))
    if (
        rate != 44100
        or w.ndim != 1
        or w.dtype != np.int16
        or abs(len(w) / rate - row.wav_duration_s) > 1.0e-6
    ):
        raise ValueError(f"{row.audio} unexpected waveform")
    audio = signal.resample_poly(w.astype("f4") / 32768, 160, 441)
    erb = np.expm1(np.linspace(np.log1p(0.00437 * 180), np.log1p(0.00437 * 7000), 130)) / 0.00437
    bank = triangles(erb)
    for j, power, wave_e, wave_m in spectra(audio, valid):
        features[j, 35] = np.sqrt(power @ bank).mean(1)
        if np.max(abs(wave_e - e[j, 0])) > 0.002 or np.max(abs(wave_m - mel[j])) > 0.005:
            raise ValueError(f"{row.audio} WAV and archived feature timing disagree")

    center = t - CENTER_DELAY
    # Reserve a second at both edges including space for the bracketing network frames.
    keep = valid & (center >= 1) & (center < (n - HZ - 1) / HZ)
    keep &= (center >= row.leading_silence_s) & (center < row.content_end_wav_s)
    ticks = np.flatnonzero(keep)
    if (
        len(ticks) <= 500
        or not np.isfinite(features[ticks[0] - LAGS.max() : ticks[-1] - LAGS.min() + 1]).all()
    ):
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


def prepare():
    a = events()
    a["analysis_frames"] = [analysis_mask(r).sum() for r in a.itertuples()]
    a.to_csv(V2 / "order.csv", index=False)
    table = pd.read_csv(V2 / "order.csv").query("material_role=='natural_story'")
    if len(table) != 12 or table.family.nunique() != 8:
        raise ValueError("Expected 12 natural clips and 8 families")
    p = phones(table)
    timing = pd.DataFrame([acoustic(r, p[r.audio]) for r in table.itertuples()])
    timing.to_csv(V4 / "acoustic_qc.csv", index=False)
    decoding_bins(a, p)
    print(timing.to_string(index=False), flush=True)
    return a


def basis(bidir=False):
    lags = np.arange(-20 if bidir else 0, 21)
    centers = np.arange(-18 if bidir else 2, 21, 4)
    h = np.exp(-0.5 * ((lags[:, None] - centers) / 2) ** 2)
    return lags, h / h.sum(0)


def basis_design(bidir=False):
    """Never filter across clips."""
    lags, h = basis(bidir)
    output = {}
    names = "ESPMFGL"
    for r in events().query("material_role=='natural_story'").itertuples():
        z = dict(np.load((V2 / "cache") / f"{r.audio}.npz"))
        # Keep the original WAV clock for lag history, neural and network indexing.
        i = np.flatnonzero(analysis_mask(r))
        if len(i) <= 200 or not np.all(np.diff(i) == 1):
            raise ValueError(f"{r.audio}: insufficient contiguous analysis time")
        x = np.column_stack([z[k] for k in names])
        cols = {}
        off = 1
        for k in names:
            w = z[k].reshape(len(z["E"]), -1).shape[1] * len(h.T)
            cols[k] = np.arange(off, off + w)
            off += w
        y = np.empty((len(i), x.shape[1], h.shape[1]))
        for j, b in enumerate(h.T):
            y[:, :, j] = signal.lfilter(b, [1.0], np.nan_to_num(x), axis=0)[i - lags[0]]
        valid = np.isfinite(x).all(1)
        if not valid[i[:, None] - lags].all():
            raise ValueError(f"Invalid lag history {r.audio}")
        output[r.audio] = (r.family, i, np.c_[np.ones(len(i)), y.reshape(len(i), -1)])
    return output, cols, h


def decoding_bins(table, phones):
    """Export aligned control variables if the original 10 Hz decoding index is supplied."""
    path = FEAT / "analysis_10hz/natural_stories.npz"
    a = table[table.material_role == "natural_story"]
    hist = None
    if path.is_file():
        with np.load(path) as z:
            hist = dict(z)
        if set(hist["audio"]) != set(a.audio):
            raise ValueError("Inconsistent decoding clip set")
        linked = {k: np.full(len(hist["row"]), np.nan) for k in ["G", "L"]}
        mask = np.zeros(len(hist["row"]), dtype=bool)
    summary = []
    for r in a.itertuples():
        with np.load(V2 / "cache" / f"{r.audio}.npz") as z:
            keep = analysis_mask(r)
            e, g, l = z["E"], z["G"], z["L"]
            summary.append(
                dict(
                    audio=r.audio,
                    frames=len(e),
                    r_GL=np.corrcoef(g[6:], l[6:])[0, 1],
                    csv_silence_s=r.leading_silence_s,
                    first_phone_s=np.flatnonzero(phones[r.audio][:, 0])[0] / HZ,
                    trailing_silence_s=r.trailing_silence_s,
                    content_end_wav_s=r.content_end_wav_s,
                    analysis_frames=keep.sum(),
                )
            )
            if hist is not None:
                j = np.where(hist["audio"] == r.audio)[0]
                ix = hist["stimulus_tick_start"][j, None] + np.arange(5)
                if not np.array_equal(e[ix].mean(1).astype("f4"), hist["envelope_log_rms"][j, 0]):
                    raise ValueError(f"{r.audio} inconsistent decoding clock")
                mask[j] = keep[ix].all(1)
                for key in linked:
                    linked[key][j] = z[key][ix].mean(1)
                summary[-1]["analysis_bins_10hz"] = mask[j].sum()
    if hist is not None:
        np.savez_compressed(V2 / "decoding_10hz.npz", **hist, **linked, analysis_mask=mask)
    pd.DataFrame(summary).to_csv(V2 / "stimuli.csv", index=False)


def rebuild(destination):
    """Optional independent reconstruction of the native predictor inputs from WAVs."""
    from types import SimpleNamespace

    families = {f"chs_story4_pt8_{i}": "chs_story4" for i in range(1, 4)}
    families.update({f"szdt{i}": "szdt" for i in range(1, 4)})
    clips = sorted([*families, *(f"story{i:02d}" for i in [1, 3, 4, 6, 8, 13, 17, 18])])
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "native_50hz").mkdir()
    rows = []
    for clip in clips:
        audio = audio16(SimpleNamespace(audio=clip, stimuli_filename=clip + ".wav"))
        n = len(audio) // 320
        valid = np.arange(n) >= 4
        e = np.zeros((n, 1), dtype="f4")
        m = np.zeros((n, 32), dtype="f4")
        for j, _, rms, mel in spectra(audio, valid):
            e[j, 0], m[j] = rms, mel
        family = families.get(clip, clip)
        file = f"native_50hz/{clip}.npz"
        np.savez_compressed(
            destination / file,
            time_s=np.arange(n) / HZ,
            envelope_log_rms=e,
            mel_log10_power=m,
            acoustic_valid=valid,
            sampling_hz=HZ,
            audio=clip,
            family=family,
        )
        rows.append(
            dict(
                audio=clip,
                family=family,
                native_frames=n,
                duration_s=len(audio) / RATE,
                sampling_hz=HZ,
                material_role="control" if clip in CONTROLS else "natural_story",
                file=file,
            )
        )
    pd.DataFrame(rows).to_csv(destination / "clips.csv", index=False)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=rebuild.__doc__)
    parser.add_argument("--rebuild", required=True, type=Path, metavar="NEW_DIRECTORY")
    rebuild(parser.parse_args().rebuild)
