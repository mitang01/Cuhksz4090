"""Exact, case-sensitive anatomy joins. The atlas decision is independent of the signal."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from config import HOME, ROOT

XYZ = ["x", "y", "z"]
SPACE = "MNI152NLin2009cAsym"
META = ["name", "group", "tissue", "hemisphere", "aal3"]


def contacts(sub, folder=None):
    folder = Path(folder) if folder else ROOT / sub
    tag = "sub-" + sub[3:]

    def read(suffix):
        file = folder / f"{tag}{suffix}_electrodes.tsv"
        d = pd.read_csv(file, sep="\t", dtype=str, keep_default_na=False, encoding="utf-8-sig")
        for k in META:
            d[k] = d[k].str.strip()
        for k in XYZ:
            d[k] = pd.to_numeric(d[k], errors="coerce")
        if d.name.duplicated().any() or (d.name == "").any():
            raise ValueError(f"{file}: duplicate or empty name")
        return d.set_index("name").sort_index()

    a, m = read(""), read("_space-" + SPACE)
    if not a.index.equals(m.index) or not a[META[1:]].equals(m[META[1:]]):
        raise ValueError(f"{sub}: native and MNI contact metadata disagree")
    a = a.rename(columns={k: "native_" + k for k in XYZ}).join(m[XYZ].add_prefix("mni_"))
    a = a.reset_index()
    a.insert(0, "subject", sub)
    a["number"] = [
        int(n[len(g) :]) if g and n.startswith(g) and n[len(g) :].isdigit() else -1
        for n, g in zip(a.name, a.group)
    ]
    if (a.number < 0).any() or a.duplicated(["group", "number"]).any():
        raise ValueError(f"{sub}: check shaft labels and numeric contact suffixes")
    return a.sort_values(["group", "number"]).reset_index(drop=True)


def channels(seg):
    # Keep duplicate labels for the audit. Never resolve them by position.
    d = pd.DataFrame(
        dict(name=[s.strip() for s in seg["channel_names"].asstr()[:]], code=seg["channel_codes"][:])
    )
    d["column"] = d.index
    aux = d.name.str.match(r"^(DC\d|EKG|ECG|EOG|EMG|TRIG|MARK|SPO2|REF|AUX|MIC)", case=False)
    d["eligible_input"] = (d.code >= 0) & ~d.code.isin([*range(42, 74), 76, 77]) & ~aux
    return d


def overrides():
    def read(file, cols):
        path = HOME / file
        if not path.exists():
            return pd.DataFrame(columns=cols)
        a = pd.read_csv(path, dtype=str, keep_default_na=False)[cols]
        if a.duplicated(["subject", "name"]).any():
            raise ValueError(f"Duplicate entry in {file}")
        return a

    return (
        read("channel_map.csv", ["subject", "name", "code"]),
        read("exclude_contacts.csv", ["subject", "name", "reason"]),
    )


def match(a, segments, maps, exclusions):
    """Map each anatomical contact to one NK code present in every segment."""
    sub = a.subject.iloc[0]

    def lookup(df, key):
        t = df[df.subject == sub].set_index("name")[key].to_dict()
        if set(t) - set(a.name):
            raise ValueError(f"{sub}: unknown contact in {key} overrides")
        return t

    manual, bad = lookup(maps, "code"), lookup(exclusions, "reason")
    inputs = [v[v.eligible_input] for v in segments]
    rows = []
    for r in a.itertuples():
        codes = [list(v.code[v.name == r.name]) for v in inputs]
        reason = ""
        value = -1
        if r.name in manual:
            value = int(manual[r.name])
        elif any(len(z) > 1 for z in codes):
            reason = "ambiguous_name"
        elif any(len(z) == 0 for z in codes):
            reason = "missing_channel"
        elif len({z[0] for z in codes}) > 1:
            reason = "inconsistent_code"
        else:
            value = int(codes[0][0])
        if value >= 0 and any((v.code == value).sum() != 1 for v in inputs):
            raise ValueError(f"{sub} {r.name}: NK code {value} is missing or duplicated")
        if r.name in manual and value < 0:
            raise ValueError(f"{sub} {r.name}: invalid override")
        reasons = [reason]
        if "fake" in r.group.lower():
            reasons.append("fake_label")
        if r.name in bad:
            reasons.append("excluded_" + bad[r.name])
        if r.tissue != "gray":
            reasons.append("tissue_" + r.tissue)
        if not r.aal3.endswith(("_L", "_R")):
            reasons.append("unassigned_aal3")
        elif r.aal3[-1] != r.hemisphere:
            reasons.append("hemisphere_conflict")
        if not np.isfinite([getattr(r, k + "_" + axis) for k in ["native", "mni"] for axis in XYZ]).all():
            reasons.append("invalid_xyz")
        candidates = "|".join(map(str, sorted({int(c) for part in codes for c in part})))
        rows.append((value, candidates, r.name in manual, ",".join(filter(None, reasons))))
    b = a.copy()
    b[["code", "candidates", "manual", "reason"]] = pd.DataFrame(rows, index=b.index)
    if b.loc[b.code >= 0, "code"].duplicated().any():
        raise ValueError(f"{sub}: same NK input assigned to multiple contacts")
    return b


def pairs(a):
    """Adjacent contacts, with a single bilateral ROI only when both endpoints agree."""
    out = []
    for _, g in a.groupby("group", sort=False):
        records = list(g.sort_values("number").itertuples())
        for left, right in zip(records, records[1:]):
            if right.number - left.number != 1:
                continue
            same = left.aal3 == right.aal3 and left.aal3.endswith(("_L", "_R"))
            roi = re.sub("_[LR]$", "", left.aal3) if same else "unassigned"
            reason = [r.reason for r in (left, right) if r.reason]
            if not same:
                reason.append("atlas_boundary_or_missing")
            d = dict(
                subject=left.subject,
                first=left.name,
                second=right.name,
                include=int(not reason),
                roi=roi,
                hemisphere=left.hemisphere,
                code1=left.code,
                code2=right.code,
                aal3_first=left.aal3,
                aal3_second=right.aal3,
                reason="|".join(reason),
            )
            for prefix in ("native", "mni"):
                for axis in XYZ:
                    k = prefix + "_" + axis
                    d[k] = (getattr(left, k) + getattr(right, k)) / 2
            out.append(d)
    return pd.DataFrame(out)
