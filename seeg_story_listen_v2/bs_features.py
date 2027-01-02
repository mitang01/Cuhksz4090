"""Read both CSV rows per presentation. All feature times use the full WAV clock."""
import hashlib
import math
import wave
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import wavfile

from bs_config import ROOT, HOME, QC, CACHE, PROSODY, HZ, FAMILY, CONTROLS, check


def clips():
    d = pd.read_csv(ROOT / "event_stimuli.csv", skipinitialspace=True, encoding="utf-8-sig")
    d.columns = d.columns.str.strip()
    d.index = d.trigger_label.str.strip().str.lower()
    expected = {f"{side}_{i}" for i in range(1,15) for side in ("onset","offset")}
    check(d.index.is_unique and set(d.index) == expected, "Expected 14 onset / offset pairs")
    rows = []
    for i in range(1,15):
        a, b = d.loc[f"onset_{i}"], d.loc[f"offset_{i}"]
        clip = Path(a.stimuli_filename.strip()).stem
        check(clip == Path(b.stimuli_filename.strip()).stem, f"Filename mismatch at {i}")
        path = ROOT / "stimuli_wav" / (clip + ".wav")
        with wave.open(str(path)) as w:
            duration = w.getnframes() / w.getframerate()
        lead, tail = float(a.silence), float(b.silence)
        check(lead >= 0 and tail >= 0 and lead + tail < duration, f"Check seconds for {clip}")
        rows.append(dict(order=i, clip=clip, family=FAMILY.get(clip, "control"),
                         role=CONTROLS.get(clip, "natural"), wav=str(path), lead=lead,
                         tail=tail, duration=duration, frames=math.ceil(duration * HZ)))
    tab = pd.DataFrame(rows)
    check(set(tab["clip"]) == set(FAMILY) | set(CONTROLS), "Unexpected set of 14 recordings")
    tab["check_silence"] = (tab["clip"]=="story18") & (tab.lead==0) & (tab["tail"]==0)
    if tab.check_silence.any():
        print("Check story18. Both silences are zero. Skipping its diagnostic correlation.")
    return tab


def waveform(path):
    fs, x = wavfile.read(path)
    check(x.dtype == np.int16 and x.ndim == 1, f"Expected mono PCM16 WAV at {path}")
    g = math.gcd(16000, fs)
    return signal.resample_poly(x.astype(float) / 32768, 16000 // g, fs // g)


def acoustics(r):
    """40 ms Hann window, 20 ms hop. Normalized autocorrelation pitch at 65–400 Hz."""
    x = waveform(r.wav)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, 320), 640)[::320][:r.frames]
    check(len(frames) == r.frames, f"Frame mismatch in {r.clip}")
    rms = np.sqrt(np.mean(frames**2, axis=1))
    env = np.log(np.maximum(rms, 1e-6))
    spec = np.abs(np.fft.rfft(frames * np.hanning(640), 1024))**2
    f = np.fft.rfftfreq(1024, 1 / 16000)
    bounds = 700 * (np.geomspace(1+60/700, 1+7600/700, 18) - 1)
    mel = []
    for l, m, h in zip(bounds, bounds[1:], bounds[2:]):
        weights = np.maximum(0, np.minimum((f-l)/(m-l), (h-f)/(h-m)))
        mel.append(np.log(np.maximum(spec @ weights / weights.sum(), 1e-9)))
    mel = np.column_stack(mel)
    flux = np.linalg.norm(np.diff(mel, axis=0, prepend=mel[:1]), axis=1)
    z = frames - frames.mean(1, keepdims=True)
    ac = np.fft.irfft(abs(np.fft.rfft(z, 2048))**2, axis=1)[:, :248]
    power = np.c_[np.zeros(len(z)), np.cumsum(z*z, axis=1)]
    lag = np.arange(40, 247)
    denom = np.sqrt(np.maximum(power[:, 640-lag] * (power[:, -1:] - power[:, lag]), 1e-15))
    corr = ac[:, lag] / denom
    peak = np.argmax(corr - .0004 * lag, axis=1)
    voiced = (corr[np.arange(len(z)), peak] >= .55) & (rms > np.max(rms) * .008)
    f0 = np.zeros(len(z))
    if voiced.any():
        pitch = np.log2(16000 / lag[peak[voiced]])
        f0[voiced] = 12 * (pitch - np.median(pitch))
    df = np.diff(f0, prepend=0) * voiced * np.r_[False, voiced[:-1]]
    a = np.column_stack([mel, env, np.diff(env, prepend=env[0]), flux, voiced, f0, df])
    np.save(CACHE / f"{r.clip}_audio.npy", a.astype("f4"))
    return a


def annotations(r, tone, a):
    names = [r.clip + ext for ext in (".prosodic_word_depth.tsv", ".tsv")]
    paths = [p / s for p in PROSODY for s in names if (p / s).is_file()]
    check(bool(paths), f"Missing {r.clip} prosody TSV. Checked {PROSODY}")
    check(len({p.read_bytes() for p in paths}) == 1, f"Conflicting versions {paths}")
    d = pd.read_csv(paths[0], sep="\t", encoding="utf-8-sig", keep_default_na=False)
    d.columns = d.columns.str.strip()
    d = d.rename(columns={"boundary_strength_after":"B", "prominence":"P", "syllable":"char"})
    d["char"] = d.char.str.strip()
    d = d[~d.char.str.fullmatch(r"[\s\W]*")].reset_index(drop=True)
    check(d.char.str.fullmatch(r"[\u3400-\u9fff]").all(), f"Non-character token in {r.clip}")
    text = "".join(d.char)
    check(hashlib.sha256(text.encode()).hexdigest() == tone.text_sha256,
          f"{r.clip} transcript differs from the phonetic annotations. Check TSV version.")
    d = d[["char","start","end","B","P"]].copy()
    for k in ("start","end","B","P"):
        d[k] = pd.to_numeric(d[k]).astype(float)
    check(np.isfinite(d[["start","end","B","P"]]).all().all() and (d.end > d.start).all()
          and d.start.is_monotonic_increasing and d.end.iloc[-1] <= r.duration+.06
          and abs(d.start.iloc[0]-r.lead) < .08 and abs(d.end.iloc[-1]-r.duration+r.tail)<.10,
          f"{r.clip} malformed values or incorrect WAV time origin")
    gap = d.start.shift(-1) - d.end
    check((gap.iloc[:-1] >= -.002).all(), f"{r.clip} overlapping intervals")
    d["clip"], d["family"] = r.clip, r.family
    d["tone"] = [int(t) for t in tone.tone_codes]
    d["duration"] = d.end - d.start
    d["terminal"] = gap.isna().astype(int)
    d["pause"] = gap.fillna(0).clip(lower=0)
    d["continuous"] = (d.pause <= .001) & (d.terminal == 0)
    d["prevB"] = d.B.shift(1, fill_value=0)
    d["has_prev"] = (d.index > 0).astype(int)
    t = np.arange(len(a)) / HZ
    energy, pitch, voiced, after = [], [], [], []
    for x in d.itertuples():
        i, j, h = np.searchsorted(t, [x.start, x.end, x.end+.3])
        seg = a[i:max(j,i+1)]
        check(len(seg)>0, f"{r.clip} event outside recording")
        energy.append(seg[:,16].mean())
        voiced.append(seg[:,19].mean())
        pitch.append(seg[seg[:,19]>0,20].mean() if voiced[-1] else 0.)
        after.append(a[j:h,16].mean() if h > j else energy[-1])
    d["energy"], d["pitch"], d["voiced"], d["after"] = energy, pitch, voiced, after
    d["source"] = str(paths[0])
    return d


def groups(x):
    """Choose three distinct cuts near quartiles without ever splitting ties."""
    vals, counts = np.unique(x, return_counts=True)
    check(len(vals) >= 4, "Four distinct strength groups unavailable")
    counts = counts.cumsum() / len(x)
    cuts = []
    for j in range(3):
        options = np.arange(cuts[-1]+1 if cuts else 0, len(vals)-3+j)
        cuts.append(options[np.argmin(abs(counts[options] - (j+1)/4))])
    return np.searchsorted(vals[cuts], x, side="left") + 1


def prepare(table):
    tones = pd.read_csv(HOME / "bs_tones.csv", dtype=str).set_index("clip")
    rows = []
    for r in table.itertuples():
        a = acoustics(r)
        if r.role == "natural":
            rows.append(annotations(r, tones.loc[r.clip], a))
    d = pd.concat(rows, ignore_index=True)
    for k in ("B", "P"):
        d["q"+k] = groups(d[k])
    d["qPrev"] = d.groupby("clip").qB.shift(fill_value=0)
    d.to_csv(QC / "events.csv", index=False)
    d.groupby("clip").agg(events=("B","size"), uninterrupted=("continuous","sum"),
                          tone_unknown=("tone", lambda z: (z==0).sum()),
                          source=("source","first")).to_csv(QC / "annotations.csv")
    print("Natural syllables", len(d), flush=True)
