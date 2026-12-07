#!/usr/bin/env python3
"""Plot parallel-port triggers for unidentified emo_rate recordings.

The figure is the same one written by audio_onsets_sub008.py: every
board_dig_in edge on the recording time axis, then the port codes 1..25.
Channel 1 is bit 0. Channels that rise within 1 ms are one port byte.
The experiment pulses the trial number (1..25) at each audio onset.

Single files are plotted as they are. Pairs are concatenated in the
listed order, and only board_dig_in_data is written into that merged
file. amplifier_data is left in the raw chunks.

Run on the cluster, from this directory:

  python plot_candidate_sessions.py
  python plot_candidate_sessions.py /path/to/output_dir

Default output:

  /share/home/mitan/combinato_result/emo_rate/candidate_sessions/

Each session gets a trigger PNG, the onset tables, and a text summary.
candidate_sessions_summary.txt lists every session together.

Exit 0 when every session was read and plotted. Exit 1 when a file is
missing, unreadable, or cannot be concatenated. A session with no code
in 1..25 is still plotted.
"""

import sys
from pathlib import Path

import h5py
import numpy as np

import audio_onsets_sub008 as onsets

RESULT_ROOT = Path("/share/home/mitan/combinato_result/emo_rate")
OUT_ROOT = RESULT_ROOT / "candidate_sessions"

# Isolated files are one path. Pairs are concatenated in this order.
SESSIONS = [
    {
        "name": "sub-004_121338",
        "files": [
            Path("/share/workspace3/ieeg/micro/20251230task1/1/Temp_251230_121338/Temp_251230_121338.mat"),
        ],
    },
    {
        "name": "sub-004_122600",
        "files": [
            Path("/share/workspace3/ieeg/micro/20251230task1/2/Temp_251230_122600/Temp_251230_122600.mat"),
        ],
    },
    {
        "name": "sub-005_093406",
        "files": [
            Path("/share/workspace2/tangmi/20260120-20260123/0121/1/Temp_260121_093406/Temp_260121_093406.mat"),
        ],
    },
    {
        "name": "sub-005_100822",
        "files": [
            Path("/share/workspace2/tangmi/20260120-20260123/0121/3/Temp_260121_100822/Temp_260121_100822.mat"),
            Path("/share/workspace2/tangmi/20260120-20260123/0121/3/Temp_260121_100822/Temp_260121_101822.mat"),
        ],
    },
    {
        "name": "sub-006_104322",
        "files": [
            Path("/share/workspace2/tangmi/20260120-20260123/0123/1/Temp_260123_104322/Temp_260123_104322.mat"),
            Path("/share/workspace2/tangmi/20260120-20260123/0123/1/Temp_260123_104322/Temp_260123_105322.mat"),
        ],
    },
    {
        "name": "sub-006_110159",
        "files": [
            Path("/share/workspace2/tangmi/20260120-20260123/0123/2/Temp_260123_110159/Temp_260123_110159.mat"),
            Path("/share/workspace2/tangmi/20260120-20260123/0123/2/Temp_260123_110159/Temp_260123_111159.mat"),
        ],
    },
    {
        "name": "sub-006_113330",
        "files": [
            Path("/share/workspace2/tangmi/20260120-20260123/0123/3/Temp_260123_113330/Temp_260123_113330.mat"),
            Path("/share/workspace2/tangmi/20260120-20260123/0123/3/Temp_260123_113330/Temp_260123_114331.mat"),
        ],
    },
]


def file_layout(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if not h5py.is_hdf5(str(path)):
        raise ValueError(f"{path} is not an HDF5/v7.3 mat file")
    with h5py.File(path, "r") as h5:
        if "board_dig_in_data" not in h5:
            raise KeyError(f"{path} has no board_dig_in_data")
        data = h5["board_dig_in_data"]
        names = onsets.channel_names(h5, "board_dig_in_channels")
        if not any(names):
            names = onsets.dataset_names(h5, "board_dig_in_channel_names")
        shape = tuple(int(x) for x in data.shape)
        n_ch, n_time, axis = onsets.time_axis(shape, len(names))
        return {
            "path": path,
            "n_ch": n_ch,
            "n_time": n_time,
            "axis": axis,
            "dtype": data.dtype,
            "sr": onsets.sample_rate(h5),
        }


def layout_problem(layouts):
    first = layouts[0]
    for item in layouts[1:]:
        if item["n_ch"] != first["n_ch"] or item["axis"] != first["axis"]:
            return (
                f"{item['path'].name} has digital shape "
                f"{item['n_ch']} channels on axis {item['axis']}, "
                f"while {first['path'].name} has {first['n_ch']} on axis {first['axis']}"
            )
        if item["dtype"] != first["dtype"]:
            return (
                f"{item['path'].name} stores board_dig_in_data as {item['dtype']}, "
                f"while {first['path'].name} uses {first['dtype']}"
            )
        if abs(float(item["sr"]) - float(first["sr"])) > 1e-3:
            return (
                f"{item['path'].name} sample rate is {item['sr']:.6f} Hz, "
                f"while {first['path'].name} is {first['sr']:.6f} Hz"
            )
    return None


def source_channel_names(path):
    """Names as text. MATLAB stores them as references, which do not survive a copy."""
    with h5py.File(path, "r") as src:
        names = onsets.channel_names(src, "board_dig_in_channels")
        if not any(names):
            names = onsets.dataset_names(src, "board_dig_in_channel_names")
    return ["" if name is None else str(name).strip() for name in names]


def write_plain_names(out_h5, names):
    if not any(names):
        return
    out_h5.create_dataset(
        "board_dig_in_channel_names",
        data=np.array(list(names), dtype=h5py.string_dtype(encoding="utf-8")),
    )


def copy_time(item, ds, written):
    axis = item["axis"]
    n_time = item["n_time"]
    with h5py.File(item["path"], "r") as h5:
        data = h5["board_dig_in_data"]
        pos = 0
        while pos < n_time:
            take = min(onsets.BLOCK, n_time - pos)
            block = onsets.load_block(data, axis, pos, take)
            if axis == 1:
                ds[:, written:written + take] = block
            else:
                ds[written:written + take, :] = np.asarray(block).T
            written += take
            pos += take
    return written


def write_digital_merge(layouts, dest):
    """Concatenate board_dig_in_data. The neural channels stay in the raw files."""
    first = layouts[0]
    total = sum(item["n_time"] for item in layouts)
    if first["axis"] == 1:
        shape = (first["n_ch"], total)
    else:
        shape = (total, first["n_ch"])
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(dest, "w") as out:
        ds = out.create_dataset("board_dig_in_data", shape=shape, dtype=first["dtype"])
        freq = out.create_group("frequency_parameters")
        freq.create_dataset("board_dig_in_sample_rate", data=np.float64(first["sr"]))
        try:
            write_plain_names(out, source_channel_names(first["path"]))
        except Exception as exc:
            print(f"[WARN] channel names were not copied from {first['path'].name}: {exc}")
        written = 0
        for item in layouts:
            written = copy_time(item, ds, written)
        if written != total:
            raise RuntimeError(f"wrote {written} samples into {dest}, expected {total}")
    return dest


def describe(info):
    events = onsets.vertical_events(info["lines"], info["sr"])
    audios = [event for event in events if onsets.is_audio(event)]
    others = [event for event in events if not onsets.is_audio(event)]
    codes = [int(event["code"]) for event in audios]
    gaps = []
    for left, right in zip(audios, audios[1:]):
        gaps.append((right["sample"] - left["sample"]) / info["sr"])
    increasing = all(codes[i] < codes[i + 1] for i in range(len(codes) - 1))
    unique = len(set(codes)) == len(codes)
    if len(codes) >= 20 and increasing and unique:
        verdict = "matches the emotion-rating onset codes"
    elif codes:
        verdict = "has some codes in 1..25; compare the figure"
    else:
        verdict = "no port code in 1..25"
    return {
        "events": events,
        "audios": audios,
        "others": others,
        "codes": codes,
        "gaps": gaps,
        "verdict": verdict,
    }


def source_note(name, files, merged_path):
    rows = [
        "",
        f"candidate session: {name}",
        "source files:",
    ]
    for path in files:
        rows.append(f"  {path}")
    if merged_path is None:
        rows.append("time axis: this file alone; the first sample is zero")
    else:
        rows.append("time axis: board_dig_in_data concatenated in the order above")
        rows.append(f"digital merge: {merged_path}")
        rows.append("amplifier_data was not copied")
    return rows


def append_note(out_dir, name, rows):
    path = Path(out_dir) / f"{name}_audio_onsets.txt"
    block = "\n".join(rows) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(block)
    print(block, end="")


def plot_recording(name, mat, out_dir):
    onsets.SUBJECT = name
    info = onsets.read_digital(mat)
    onsets.emit(mat, info, out_dir)
    return info


def run_one(session, out_root):
    name = session["name"]
    files = [Path(path) for path in session["files"]]
    out_dir = Path(out_root) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{name}")
    try:
        layouts = [file_layout(path) for path in files]
    except (OSError, ValueError, KeyError) as exc:
        print(f"[STOP] {name}: {exc}")
        return {"name": name, "ok": False, "reason": str(exc)}
    problem = layout_problem(layouts)
    if problem:
        print(f"[STOP] {name}: {problem}")
        return {"name": name, "ok": False, "reason": problem}
    merged_path = None
    if len(layouts) == 1:
        mat = layouts[0]["path"]
    else:
        merged_path = out_dir / f"{name}_board_dig_in.mat"
        try:
            mat = write_digital_merge(layouts, merged_path)
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            print(f"[STOP] {name}: could not concatenate board_dig_in_data: {exc}")
            return {"name": name, "ok": False, "reason": str(exc)}
        print(f"[WROTE] {mat}")
    try:
        info = plot_recording(name, mat, out_dir)
    except (OSError, ValueError, KeyError) as exc:
        print(f"[STOP] {name}: {exc}")
        return {"name": name, "ok": False, "reason": str(exc)}
    note = source_note(name, files, merged_path)
    append_note(out_dir, name, note)
    found = describe(info)
    duration = info["n_time"] / info["sr"]
    return {
        "name": name,
        "ok": True,
        "files": files,
        "duration": duration,
        "n_events": len(found["events"]),
        "codes": found["codes"],
        "other_codes": [int(event["code"]) for event in found["others"]],
        "gaps": found["gaps"],
        "verdict": found["verdict"],
        "png": out_dir / f"{name}_triggers.png",
    }


def summary_lines(results):
    rows = [
        "Emotion-rating candidate sessions.",
        "A match is a rising run of at least 20 unique port codes in 1..25.",
        "That is the trial number the experiment pulses at each audio onset.",
        "sub-008 used this same port byte, read down the digital channels.",
        "",
    ]
    for item in results:
        rows.append(item["name"])
        if not item["ok"]:
            rows.append(f"  not plotted: {item['reason']}")
            rows.append("")
            continue
        codes = item["codes"]
        shown = " ".join(str(code) for code in codes) if codes else "(none)"
        rows.append(
            f"  {item['duration'] / 60.0:.2f} min, "
            f"{item['n_events']} port bytes, "
            f"{len(codes)} codes in 1..25"
        )
        rows.append(f"  codes in 1..25, in arrival order: {shown}")
        if item["other_codes"]:
            others = " ".join(str(code) for code in item["other_codes"])
            rows.append(f"  other codes: {others}")
        if item["gaps"]:
            gaps = np.asarray(item["gaps"], dtype=np.float64)
            rows.append(
                f"  gap between those onsets: median {float(np.median(gaps)):.1f} s, "
                f"min {float(np.min(gaps)):.1f} s, max {float(np.max(gaps)):.1f} s"
            )
        rows.append(f"  {item['verdict']}")
        rows.append(f"  figure: {item['png']}")
        rows.append("")
    return rows


def run_sessions(sessions, out_root):
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    results = [run_one(session, out_root) for session in sessions]
    text = "\n".join(summary_lines(results)) + "\n"
    summary = out_root / "candidate_sessions_summary.txt"
    summary.write_text(text, encoding="utf-8")
    print(text, end="")
    print(f"[WROTE] {summary}")
    return 0 if all(item["ok"] for item in results) else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in {"-h", "--help"}:
        print(__doc__.strip())
        return 0
    out_root = Path(argv[0]) if argv else OUT_ROOT
    return run_sessions(SESSIONS, out_root)


if __name__ == "__main__":
    sys.exit(main())
