"""Extract log Hilbert HGA and select pairs using the independent word-sequence clip."""
import h5py
import numpy as np
import pandas as pd
from scipy import signal, ndimage, stats

import bs_anatomy as anatomy
from bs_config import (CACHE, QC, HZ, LINE, available, mask, check, status, task_subject)

LIMIT = 10
BAD_MARGIN = .30
PAD = 2


def robust(x):
    d = x-np.median(x,axis=0)
    return abs(d)/np.maximum(1.4826*np.median(abs(d),axis=0),1e-8)


def hfa(w,fs,idx):
    """w is native offset-binary data [time, pair, 2]. Filter with continuous padding."""
    raw = w.astype(float)-32768
    x = raw[:,:,0]-raw[:,:,1]
    rails = (abs(raw)>=32766).any(2)
    flat = ndimage.maximum_filter1d(raw,fs//4,axis=0)==ndimage.minimum_filter1d(raw,fs//4,axis=0)
    bad = rails | flat.any(2) | (robust(x)>LIMIT) | (robust(np.diff(x,axis=0,prepend=x[:1]))>LIMIT)
    for j in range(x.shape[1]):
        good = np.flatnonzero(~bad[:,j])
        if len(good)<fs:
            bad[:,j] = True
            x[:,j] = 0
        else:
            a = np.flatnonzero(bad[:,j])
            x[a,j] = np.interp(a,good,x[good,j])
    x = signal.sosfiltfilt(signal.butter(3,1,'high',fs=fs,output='sos'),x,axis=0)
    for f in range(LINE,161,LINE):
        b,a = signal.iirnotch(f,30,fs=fs)
        x = signal.filtfilt(b,a,x,axis=0)
    total = np.zeros_like(x)
    for lo in range(70,150,10):
        sos = signal.butter(3,[lo,lo+10],fs=fs,btype='bandpass',output='sos')
        subband = signal.sosfiltfilt(sos,x,axis=0)
        total += np.log(np.maximum(abs(signal.hilbert(subband,axis=0)),1e-8))/8
    y = signal.sosfiltfilt(signal.butter(6,15,fs=fs,output='sos'),total,axis=0)
    bad |= robust(y)>LIMIT
    bad = ndimage.maximum_filter1d(bad,2*round(fs*BAD_MARGIN)+1,axis=0)
    out = y[idx].copy()
    out[bad[idx]] = np.nan
    return out


def localizer(env, y):
    """Positive r with a prespecified 60–180 ms response. All circular shifts, fixed mask."""
    n = len(env)
    check(n == len(y) and n > 10*HZ, "Insufficient localizer")
    v = np.isfinite(y)
    if v.mean() < .8 or np.std(y[v]) < 1e-8:
        return np.nan, 1.
    def cross(z, x):
        return np.fft.irfft(np.fft.rfft(z) * np.conj(np.fft.rfft(x)), n=n)
    yc = np.where(v, y - y[v].mean(), 0.)
    e = env - env.mean()
    s2 = cross(v.astype(float), e*e) - cross(v.astype(float), e)**2 / v.sum()
    r = cross(yc, e) / np.sqrt(np.maximum(s2 * (yc @ yc), 1e-15))
    return r[0], np.mean(r >= r[0]-1e-12)


def extract(h, info, r, pairs):
    seg, fs = h[info.segment], int(info.fs)
    ch = anatomy.channels(seg)
    by_code = dict(zip(ch.code, ch.column))
    cols = np.array([[by_code[p.code1], by_code[p.code2]] for p in pairs.itertuples()])
    start = max(0, round((info.wav_start-PAD)*fs))
    end = min(len(seg["words"]), round((info.wav_end+PAD)*fs))
    idx = np.rint((info.wav_start + np.arange(r.frames)/HZ)*fs).astype(int)-start
    words = seg["words"][start:end]
    check(idx.min()>=0 and idx.max()<len(words), f"{info.subject} {r.clip} incomplete")
    out = [hfa(words[:, batch],fs,idx) for batch in np.array_split(cols,(len(cols)+5)//6)]
    return np.column_stack(out).astype("f4")


def run(sub):
    align = pd.read_csv(QC / "alignment.csv").query("subject == @sub").set_index("order")
    tab = available(sub)
    pairs = pd.read_csv(QC / "eligible.csv").query("subject == @sub").copy()
    check(pairs.pair.tolist() == list(range(len(pairs))), "Pair order changed after audit")
    if pairs.empty:
        pairs.assign(selected=False).to_csv(QC / f"{sub}_screen.csv", index=False)
        return
    valid = np.ones(len(pairs), bool)
    quality = []
    with h5py.File(align.h5.iloc[0], "r") as h:
        check(h.attrs["subject"] == sub, "Incorrect subject")
        for r in tab.itertuples():
            print(sub, r.clip, flush=True)
            info = align.loc[r.order]
            check(info["clip"] == r.clip, "Alignment table changed")
            if r.check_silence:
                pairs[r.clip+"_r"], pairs[r.clip+"_p"] = np.nan, np.nan
                continue
            y = extract(h, info, r, pairs)
            keep = mask(r)
            frac = np.isfinite(y[keep]).mean(0)
            quality.extend((sub, r.clip, j, f) for j,f in enumerate(frac))
            if r.role == "natural":
                valid &= (frac>=.80) & (np.nanstd(y[keep], axis=0)>1e-6)
                np.save(CACHE / f"{sub}_{r.clip}.npy", y)
            else:
                env = np.load(CACHE / f"{r.clip}_audio.npy")[:,16].astype(float)
                reg = np.mean([np.roll(env,k) for k in range(3,10)], axis=0)
                values = [localizer(reg[keep], v) for v in y[keep].T]
                pairs[r.clip+"_r"], pairs[r.clip+"_p"] = np.array(values).T
    pairs["q"] = stats.false_discovery_control(pairs.story17_p.to_numpy(), method="bh")
    pairs["signal_qc"] = valid
    pairs["selected"] = valid & (pairs.q < .05) & (pairs.story17_r > 0)
    pairs.to_csv(QC / f"{sub}_screen.csv", index=False)
    pd.DataFrame(quality, columns=["subject","clip","pair","valid_fraction"]).to_csv(
        QC / f"{sub}_quality.csv", index=False)
    print(sub, "selected", pairs.selected.sum(), "/", len(pairs), flush=True)


if __name__ == "__main__":
    status("audit")
    subject = task_subject()
    status(subject+"_neural", "RUNNING")
    status(subject+"_fit", "PENDING")
    run(subject)
    status(subject+"_neural", "COMPLETE")
