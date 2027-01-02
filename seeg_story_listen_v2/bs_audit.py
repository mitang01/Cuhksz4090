"""Verify the corrected NK block selections against native DC05 without editing HDF5."""
import re
import uuid
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import bs_anatomy as anatomy
from bs_config import ROOT, SUBJECTS, QC, check, status
from bs_features import clips, prepare


def recording(sub):
    for root in (ROOT, Path("/share/home/mitan/story_listen_v2_review")):
        f = root / sub / "nk_story.h5"
        if f.exists():
            return f
    raise FileNotFoundError(f"No nk_story.h5 for {sub}")


def detect(seg, h):
    fs = int(seg.attrs["sampling_rate_hz"])
    col = int(seg.attrs["dc05_column"])
    name = seg["channel_names"].asstr()[col].strip()
    check(re.fullmatch(r"DC[ _-]*0*5", name, re.I), f"DC05 column mismatch in {h.filename}")
    raw = seg["words"][:, col]
    low, high = seg.attrs["low_threshold"], seg.attrs["high_threshold"]
    def starts(mask, key):
        n = max(1, int(np.ceil(h.attrs.get(key, 5.) * fs / 1000)))
        edges = np.flatnonzero(np.diff(mask, prepend=False, append=False)).reshape(-1,2)
        return edges[edges[:,1]-edges[:,0] >= n, 0]
    lows = starts(raw <= low, "min_low_ms")
    highs = starts(raw >= high, "min_high_ms")
    prior = np.searchsorted(lows, highs)
    take = (np.diff(prior, prepend=0) != 0) | (highs == 0)
    rise = highs[take]
    if not len(rise):
        return set()
    fall = np.r_[lows,-1][prior[take]]
    split = np.flatnonzero(rise[1:] - fall[:-1] > fs * h.attrs.get("gap_s",5.))
    return set(zip(rise[np.r_[0, split+1]], fall[np.r_[split, len(fall)-1]]))


def audit(sub, table, maps, bad):
    path = recording(sub)
    with h5py.File(path, "r") as h:
        check(h.attrs["subject"] == sub and h.attrs["trigger_qc_pass"],
              f"{sub} failed conversion QC. Check corrected nk_story.h5.")
        segs = [s for tag,rec in h.items() if tag.startswith("recording_")
                for key,s in rec.items() if key.startswith("segment_")]
        segs.sort(key=lambda s: s.attrs["nk_start_stamp"])
        check(len({s.attrs["nk_start_stamp"] for s in segs}) == len(segs),
              f"Ambiguous chronology for {sub}")
        rows = []
        channels = []
        expected = 12 if sub == "sub011" else 14
        check(sum(len(s["story_blocks"]) for s in segs) == expected, f"{sub} block count")
        for seg in segs:
            channels.append(anatomy.channels(seg).assign(subject=sub, segment=seg.name))
            fs = int(seg.attrs["sampling_rate_hz"])
            check(fs >= 400 and seg["words"].dtype == np.dtype("<u2"), f"{sub} raw word format")
            candidates = detect(seg, h)
            last = 0
            for b in seg["story_blocks"][:]:
                r = table.iloc[len(rows)]
                on, off = int(b["onset_sample"]), int(b["offset_sample"])
                check((on,off) in candidates and 0 < on < off <= len(seg["words"]),
                      f"{sub} position {r.order} saved bounds disagree with DC05")
                start = on/fs - r.lead
                stop = start + r.duration
                delta = off/fs - (stop - r["tail"])
                ok = start >= max(0,last-.001) and stop <= len(seg["words"])/fs+.001
                rows.append(dict(subject=sub, h5=str(path), segment=seg.name, order=r.order,
                                 clip=r["clip"], fs=fs, onset_sample=on, offset_sample=off,
                                 first_rise_s=on/fs, last_fall_s=off/fs, wav_start=start,
                                 wav_end=stop, expected_voice_end=stop-r["tail"], residual_s=delta,
                                 detected_blocks=len(candidates), ok=ok and -3 <= delta <= .5))
                last = stop
        folder = ROOT / sub
        if not (folder / f"sub-{sub[3:]}_electrodes.tsv").exists():
            folder = path.parent
        contacts = anatomy.match(anatomy.contacts(sub, folder), channels, maps, bad)
        return pd.DataFrame(rows), pd.concat(channels), contacts, anatomy.pairs(contacts)


if __name__ == "__main__":
    (QC / "run_id").write_text(uuid.uuid4().hex)
    status("audit","RUNNING")
    table = clips()
    table.to_csv(QC / "clips.csv", index=False)
    prepare(table)
    maps, bad = anatomy.overrides()
    reports = []
    for sub in SUBJECTS:
        print("Auditing", sub, flush=True)
        reports.append(audit(sub, table, maps, bad))
    alignment, channels, contacts, pairs = [pd.concat(g, ignore_index=True) for g in zip(*reports)]
    for name,d in zip(("alignment","channels","contacts","pairs"),(alignment,channels,contacts,pairs)):
        d.to_csv(QC / f"{name}.csv", index=False)
    good = pairs[pairs.include == 1].copy()
    good["pair"] = good.groupby("subject").cumcount()
    good.to_csv(QC / "eligible.csv", index=False)
    print(good.groupby("subject").size().reindex(SUBJECTS, fill_value=0))
    print("Median and range of last fall minus expected end in seconds")
    print(alignment.groupby("clip").residual_s.agg(["median","min","max"]))
    check(len(alignment)==250 and alignment.ok.all(), "Inspect qc/alignment.csv")
    check((contacts.groupby("subject").code.max() >= 0).all(), "Check contact matching")
    status("audit","COMPLETE")
