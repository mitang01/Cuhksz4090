#!/usr/bin/env python3
"""Extract board_dig_in triggers from the merged word_boun recordings.

Each merged file stores the digital inputs as board_dig_in_data. A trigger
is a rising edge. Edges on different channels within 1 ms are one trigger.
The trigger code is the parallel-port byte read down those channels:
channel 1 is bit 0 (value 1), channel 2 is bit 1 (value 2), and so on.
Every code is kept. This experiment does not use the audio-onset codes
from the emotion-rating recordings.

Time zero is the first sample of that merged file. The merged files do
not store the sample rate, so 30000 Hz is used unless the file has
frequency_parameters/board_dig_in_sample_rate.

One CSV and one PNG are written for each merged file.

sub-004, sub-005, and sub-006, one pair per session:

  /share/home/mitan/combinato_result/word_boun/sub-004/ses-01/sub-004_ses-01_triggers.csv
  /share/home/mitan/combinato_result/word_boun/sub-004/ses-01/sub-004_ses-01_triggers.png

sub-007 through sub-013, one pair per subject:

  /share/home/mitan/combinato_result/word_boun/sub-007/sub-007_triggers.csv
  /share/home/mitan/combinato_result/word_boun/sub-007/sub-007_triggers.png

The CSV columns are:

  event,code,onset_s,onset_sample,offset_s,offset_sample,width_s,channels

offset and width are blank when a channel of that trigger is still high
at the end of the recording.

Run from the word_boun directory on the cluster:

  python trigger_map.py
  python trigger_map.py early
  python trigger_map.py v2
  python trigger_map.py sub-005
  python trigger_map.py sub-005 ses-02
  python trigger_map.py /path/to/sub-007.mat /path/to/output_dir

With no arguments, every merged recording listed above is read. A missing
file is reported and the other recordings still run.
"""

import sys
from pathlib import Path

import h5py
import numpy as np

from merge_subject_mats import EARLY_SESSIONS, output_path, session_output_path

DATA_ROOT = Path("/share/workspace3/ieeg/micro/word_boun_perce_v2")
RESULT_ROOT = Path("/share/home/mitan/combinato_result/word_boun")
V2_SUBJECTS = [
    "sub-007",
    "sub-008",
    "sub-009",
    "sub-010",
    "sub-011",
    "sub-012",
    "sub-013",
]
SR_FALLBACK = 30000.0
BLOCK = 200000
# Rising edges this close belong to one trigger.
CLUSTER_S = 0.001
# Above this count the lower panel plots the numeric code, not one row per event.
LABEL_LIMIT = 40


def channel_names(h5, group_key):
    if group_key not in h5:
        return []
    group = h5[group_key]
    key = None
    if "native_channel_name" in group:
        key = "native_channel_name"
    elif "custom_channel_name" in group:
        key = "custom_channel_name"
    if key is None:
        return []
    names = []
    try:
        refs = np.asarray(group[key], dtype=object).ravel()
    except (OSError, ValueError, TypeError, KeyError):
        return []
    for ref in refs:
        try:
            arr = np.asarray(h5[ref]).ravel()
        except (OSError, ValueError, TypeError, KeyError):
            names.append("")
            continue
        if arr.dtype.kind in {"U", "S"}:
            names.append("".join(str(x) for x in arr).strip())
        elif np.issubdtype(arr.dtype, np.integer):
            names.append("".join(chr(int(c)) for c in arr if 0 < int(c) < 256).strip())
        else:
            names.append("")
    return names


def dataset_names(h5, key):
    if key not in h5:
        return []
    names = []
    for item in np.asarray(h5[key]).ravel():
        if isinstance(item, bytes):
            names.append(item.decode("utf-8", "replace").strip())
        else:
            names.append(str(item).strip())
    return names


def time_axis(shape, n_names):
    """Return (n_channels, n_samples, time_axis). time_axis is 0 or 1."""
    if len(shape) != 2:
        raise ValueError(f"expected a 2D array, got shape {shape}")
    if n_names and shape[0] == n_names:
        return n_names, shape[1], 1
    if n_names and shape[1] == n_names:
        return n_names, shape[0], 0
    if shape[0] < shape[1]:
        return shape[0], shape[1], 1
    if shape[1] < shape[0]:
        return shape[1], shape[0], 0
    raise ValueError(f"cannot tell channels from samples in shape {shape}")


def sample_rate(h5):
    if "board_dig_in_sample_rate" in h5:
        value = float(np.asarray(h5["board_dig_in_sample_rate"]).ravel()[0])
        if np.isfinite(value) and value > 0:
            return value
    if "frequency_parameters" in h5:
        group = h5["frequency_parameters"]
        if "board_dig_in_sample_rate" in group:
            value = float(np.asarray(group["board_dig_in_sample_rate"]).ravel()[0])
            if np.isfinite(value) and value > 0:
                return value
    return SR_FALLBACK


def load_block(data, axis, pos, take):
    if axis == 1:
        return np.asarray(data[:, pos:pos + take])
    return np.asarray(data[pos:pos + take, :]).T


def edges_in_block(high, prev, at_start):
    """Rising and falling indices inside one block.

    The first sample of the recording is not a rising edge. Later blocks
    are compared with the sample before them.
    """
    n_ch, take = high.shape
    rise = [[] for _ in range(n_ch)]
    fall = [[] for _ in range(n_ch)]
    if take == 0:
        return rise, fall, prev
    if not at_start:
        for ch in np.flatnonzero(high[:, 0] & ~prev):
            rise[int(ch)].append(0)
        for ch in np.flatnonzero(prev & ~high[:, 0]):
            fall[int(ch)].append(0)
    if take > 1:
        up = high[:, 1:] & ~high[:, :-1]
        down = high[:, :-1] & ~high[:, 1:]
        for ch in range(n_ch):
            rise[ch].extend((1 + np.flatnonzero(up[ch])).tolist())
            fall[ch].extend((1 + np.flatnonzero(down[ch])).tolist())
    return rise, fall, high[:, -1].copy()


def default_label(index, names):
    if names and index < len(names) and names[index]:
        return f"{index + 1}  {names[index]}"
    return f"{index + 1}  DIGITAL-IN-{index + 1:02d}"


def channel_kind(max_value, uniques, many):
    if many or (max_value > 1 and len(uniques) > 2):
        if max_value > 65535:
            return "unrecognized"
        if max_value > 1:
            return "bitfield"
    return "binary"


def scan_bits(data, axis, n_time, bit_plan, block):
    """Second pass: edges of each bit of a packed digital word."""
    prev = {}
    rises = {}
    falls = {}
    for ch, n_bits in bit_plan:
        prev[ch] = np.zeros(n_bits, dtype=bool)
        rises[ch] = [[] for _ in range(n_bits)]
        falls[ch] = [[] for _ in range(n_bits)]
    at_start = True
    pos = 0
    while pos < n_time:
        take = min(block, n_time - pos)
        samples = load_block(data, axis, pos, take)
        for ch, n_bits in bit_plan:
            vals = np.rint(samples[ch]).astype(np.int64)
            shifts = (1 << np.arange(n_bits)).astype(np.int64)
            high = (vals[None, :] & shifts[:, None]) != 0
            rel_rise, rel_fall, prev[ch] = edges_in_block(high, prev[ch], at_start)
            for bit in range(n_bits):
                rises[ch][bit].extend(pos + int(i) for i in rel_rise[bit])
                falls[ch][bit].extend(pos + int(i) for i in rel_fall[bit])
        at_start = False
        pos += take
    return {ch: (rises[ch], falls[ch]) for ch, _n_bits in bit_plan}


def read_digital(path, block=BLOCK):
    """Rising and falling edges of board_dig_in_data, in merged-file samples."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if not h5py.is_hdf5(str(path)):
        raise ValueError(f"{path} is not an HDF5/v7.3 mat file")
    with h5py.File(path, "r") as h5:
        if "board_dig_in_data" not in h5:
            raise KeyError(f"{path} has no board_dig_in_data")
        data = h5["board_dig_in_data"]
        names = channel_names(h5, "board_dig_in_channels")
        if not any(names):
            names = dataset_names(h5, "board_dig_in_channel_names")
        if not any(names):
            names = dataset_names(h5, "digital_channel_names")
        shape = tuple(int(x) for x in data.shape)
        n_ch, n_time, axis = time_axis(shape, len(names))
        sr = sample_rate(h5)
        rises = [[] for _ in range(n_ch)]
        falls = [[] for _ in range(n_ch)]
        max_value = np.zeros(n_ch, dtype=np.float64)
        uniques = [set() for _ in range(n_ch)]
        many = [False] * n_ch
        prev = np.zeros(n_ch, dtype=bool)
        at_start = True
        pos = 0
        while pos < n_time:
            take = min(block, n_time - pos)
            samples = load_block(data, axis, pos, take)
            if samples.shape[0] != n_ch:
                raise ValueError(
                    f"digital block has {samples.shape[0]} channels, expected {n_ch}"
                )
            np.maximum(max_value, np.max(samples, axis=1), out=max_value)
            for ch in range(n_ch):
                if many[ch]:
                    continue
                found = np.unique(samples[ch])
                uniques[ch].update(float(x) for x in found.tolist())
                if len(uniques[ch]) > 8:
                    many[ch] = True
                    uniques[ch].clear()
            high = samples > 0.5
            rel_rise, rel_fall, prev = edges_in_block(high, prev, at_start)
            for ch in range(n_ch):
                rises[ch].extend(pos + int(i) for i in rel_rise[ch])
                falls[ch].extend(pos + int(i) for i in rel_fall[ch])
            at_start = False
            pos += take
        kinds = [
            channel_kind(float(max_value[ch]), uniques[ch], many[ch])
            for ch in range(n_ch)
        ]
        bit_plan = []
        for ch, kind in enumerate(kinds):
            if kind != "bitfield":
                continue
            n_bits = int(max_value[ch]).bit_length()
            n_bits = min(max(n_bits, 1), 16)
            bit_plan.append((ch, n_bits))
        bit_edges = scan_bits(data, axis, n_time, bit_plan, block) if bit_plan else {}
    lines = []
    for ch in range(n_ch):
        lines.append(
            {
                "label": default_label(ch, names),
                "channel": ch + 1,
                "bit": None,
                "rise": np.asarray(rises[ch], dtype=np.int64),
                "fall": np.asarray(falls[ch], dtype=np.int64),
            }
        )
    for ch, n_bits in bit_plan:
        bit_rise, bit_fall = bit_edges[ch]
        for bit in range(n_bits):
            if len(bit_rise[bit]) == 0 and len(bit_fall[bit]) == 0:
                continue
            lines.append(
                {
                    "label": f"{ch + 1}  bit{bit}",
                    "channel": ch + 1,
                    "bit": bit,
                    "rise": np.asarray(bit_rise[bit], dtype=np.int64),
                    "fall": np.asarray(bit_fall[bit], dtype=np.int64),
                }
            )
    return {
        "sr": sr,
        "n_time": n_time,
        "n_channels": n_ch,
        "kinds": kinds,
        "lines": lines,
    }


def physical_lines(lines):
    """One row per digital input. Unpacked bits are not separate port lines."""
    return [line for line in lines if line["bit"] is None]


def code_lines(lines):
    """Lines whose rising edges form the trigger code.

    A packed channel is replaced by its bits, so the code still follows
    bit 0, bit 1, and so on.
    """
    packed = {line["channel"] for line in lines if line["bit"] is not None}
    chosen = []
    for line in lines:
        if line["bit"] is None and line["channel"] not in packed:
            chosen.append(line)
        elif line["bit"] is not None:
            chosen.append(line)
    return chosen


def bit_index(line):
    if line["bit"] is None:
        return int(line["channel"]) - 1
    return int(line["bit"])


def vertical_events(lines, sr):
    """One trigger for each moment when one or more code lines rise together."""
    stamps = []
    for line in code_lines(lines):
        bit = bit_index(line)
        channel = int(line["channel"])
        for sample in np.asarray(line["rise"], dtype=np.int64):
            stamps.append((int(sample), channel, bit, line))
    stamps.sort(key=lambda item: (item[0], item[2]))
    if not stamps:
        return []
    tol = max(1, int(round(CLUSTER_S * sr)))
    groups = [[stamps[0]]]
    for item in stamps[1:]:
        if item[0] - groups[-1][0][0] <= tol:
            groups[-1].append(item)
        else:
            groups.append([item])
    events = []
    for group in groups:
        channels = sorted({channel for _sample, channel, _bit, _line in group})
        bits = sorted({bit for _sample, _channel, bit, _line in group})
        code = 0
        for bit in bits:
            if 0 <= bit <= 15:
                code |= 1 << bit
        sample = min(sample for sample, _channel, _bit, _line in group)
        falls = []
        open_pulse = False
        for _sample, _channel, _bit, line in group:
            later = np.asarray(line["fall"], dtype=np.int64)
            later = later[later > sample]
            if later.size == 0:
                open_pulse = True
                break
            falls.append(int(later[0]))
        offset = None if open_pulse or not falls else max(falls)
        events.append(
            {
                "sample": sample,
                "offset": offset,
                "channels": channels,
                "code": int(code),
            }
        )
    return events


def channel_text(channels):
    return "+".join(str(channel) for channel in channels)


def recordings(which="all"):
    """Return (label, subject, session or None, merged path) in run order."""
    rows = []
    if which in {"all", "early"}:
        for subject, session, _paths in EARLY_SESSIONS:
            rows.append(
                (
                    f"{subject} {session}",
                    subject,
                    session,
                    session_output_path(subject, session, DATA_ROOT),
                )
            )
    if which in {"all", "v2"}:
        for subject in V2_SUBJECTS:
            rows.append((subject, subject, None, output_path(subject, DATA_ROOT)))
    return rows


def stem_for(subject, session):
    if session is None:
        return subject
    return f"{subject}_{session}"


def result_dir(subject, session, root=RESULT_ROOT):
    if session is None:
        return Path(root) / subject
    return Path(root) / subject / session


def output_files(out_dir, stem):
    out_dir = Path(out_dir)
    return {
        "csv": out_dir / f"{stem}_triggers.csv",
        "png": out_dir / f"{stem}_triggers.png",
    }


def write_csv(path, events, sr):
    lines = [
        "event,code,onset_s,onset_sample,offset_s,offset_sample,width_s,channels"
    ]
    for index, event in enumerate(events, start=1):
        onset_s = event["sample"] / sr
        if event["offset"] is None:
            offset_s = ""
            offset_sample = ""
            width_s = ""
        else:
            offset_s = f"{event['offset'] / sr:.6f}"
            offset_sample = str(event["offset"])
            width_s = f"{(event['offset'] - event['sample']) / sr:.6f}"
        lines.append(
            f"{index},{event['code']},{onset_s:.6f},{event['sample']},"
            f"{offset_s},{offset_sample},{width_s},{channel_text(event['channels'])}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def nearest(samples, target, tol):
    if len(samples) == 0:
        return None
    samples = np.sort(np.asarray(samples, dtype=np.int64))
    index = int(np.searchsorted(samples, target))
    found = None
    best = tol + 1
    for pos in (index - 1, index):
        if 0 <= pos < samples.size:
            gap = abs(int(samples[pos]) - int(target))
            if gap <= tol and gap < best:
                best = gap
                found = int(samples[pos])
    return found


def trigger_marks(plotted, events, sr):
    tol = max(1, int(round(CLUSTER_S * sr)))
    marks = [[] for _ in plotted]
    for event in events:
        for row, line in enumerate(plotted):
            if int(line["channel"]) not in event["channels"]:
                continue
            hit = nearest(line["rise"], event["sample"], tol)
            if hit is not None:
                marks[row].append(hit)
    return marks


def draw_edges(ax, row, samples, sr, marked, plain_color, mark_color, half):
    if samples.size == 0:
        return
    minutes = samples.astype(np.float64) / sr / 60.0
    chosen = np.zeros(samples.size, dtype=bool)
    marked = list(marked)
    for index, sample in enumerate(samples):
        if nearest(marked, int(sample), 0) is not None:
            chosen[index] = True
    if np.any(~chosen):
        ax.vlines(
            minutes[~chosen],
            row - half,
            row + half,
            color=plain_color,
            linewidth=0.8,
            zorder=2,
        )
    if np.any(chosen):
        ax.vlines(
            minutes[chosen],
            row - half,
            row + half,
            color=mark_color,
            linewidth=1.4,
            zorder=4,
        )


def draw_codes(ax, events, sr):
    minutes = np.array(
        [event["sample"] / sr / 60.0 for event in events], dtype=np.float64
    )
    codes = [int(event["code"]) for event in events]
    if len(events) <= LABEL_LIMIT:
        ys = np.arange(1, len(events) + 1)
        ax.plot(
            minutes,
            ys,
            linestyle="None",
            marker="|",
            markersize=14,
            color="#c0392b",
            zorder=2,
        )
        ax.set_yticks(list(ys))
        ax.set_yticklabels([str(code) for code in codes], fontsize=7)
        ax.set_ylim(len(events) + 0.7, 0.3)
        ax.set_ylabel("trigger code")
    else:
        # One row per code that actually occurred. A large code such as 192
        # then does not squash the smaller codes against the axis.
        unique = sorted(set(codes))
        row = {code: index for index, code in enumerate(unique)}
        ys = [row[code] for code in codes]
        ax.plot(
            minutes,
            ys,
            linestyle="None",
            marker="|",
            markersize=8,
            color="#c0392b",
            zorder=2,
        )
        ax.set_yticks(list(range(len(unique))))
        ax.set_yticklabels([str(code) for code in unique], fontsize=8)
        ax.set_ylim(len(unique) - 0.4, -0.6)
        ax.set_ylabel("trigger code")
    ax.set_xlabel("Time from the start of the merged recording (minutes)")
    ax.grid(True, axis="x", color="0.9", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_title(
        "Triggers, one code read down the channels",
        fontsize=10,
        loc="left",
    )


def render_plot(path, info, events, label):
    """Every edge. Red ticks are the bits of a trigger code."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    sr = info["sr"]
    duration_min = info["n_time"] / sr / 60.0
    if duration_min <= 0:
        duration_min = 1.0
    plotted = physical_lines(info["lines"])
    n_ch = len(plotted)
    marks = trigger_marks(plotted, events, sr) if events else [[] for _ in plotted]
    fig_h = max(4.6, 0.48 * n_ch + 1.7) + (5.6 if events else 0.3)
    fig = plt.figure(figsize=(12.8, fig_h), constrained_layout=True)
    if events:
        grid = fig.add_gridspec(2, 1, height_ratios=[max(2.4, 0.48 * n_ch), 5.4])
        ax = fig.add_subplot(grid[0, 0])
        ax_code = fig.add_subplot(grid[1, 0], sharex=ax)
        ax.tick_params(labelbottom=False)
    else:
        ax = fig.add_subplot(1, 1, 1)
        ax_code = None
    for row, line in enumerate(plotted):
        ax.hlines(row, 0, duration_min, color="0.90", linewidth=0.8, zorder=0)
        draw_edges(ax, row, line["fall"], sr, [], "0.62", "#c0392b", 0.28)
        draw_edges(ax, row, line["rise"], sr, marks[row], "#1f4e79", "#c0392b", 0.36)
    ax.set_yticks(list(range(n_ch)))
    ax.set_yticklabels([line["label"] for line in plotted])
    ax.set_ylim(n_ch - 0.35, -0.75)
    pad = max(0.04, duration_min * 0.012)
    ax.set_xlim(-pad, duration_min + pad)
    ax.set_ylabel("board_dig_in channel")
    ax.grid(True, axis="x", color="0.9", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=8)
    handles = [
        Line2D([0], [0], color="#1f4e79", lw=1.6, label="rising edge"),
        Line2D([0], [0], color="0.62", lw=1.6, label="falling edge"),
    ]
    title = (
        f"{label}  board_dig_in triggers\n"
        f"{info['n_time'] / sr / 60.0:.2f} min from the start of the merged file"
    )
    if events:
        handles.append(Line2D([0], [0], color="#c0392b", lw=1.8, label="trigger"))
        codes = [event["code"] for event in events]
        title += f"\n{len(events)} triggers, codes {min(codes)}-{max(codes)}"
        draw_codes(ax_code, events, sr)
    else:
        title += "\nno rising edge on board_dig_in"
        ax.set_xlabel("Time from the start of the merged recording (minutes)")
    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(1.005, 1.0),
        borderaxespad=0.0,
        fontsize=8,
        frameon=False,
    )
    fig.suptitle(title, fontsize=12)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def emit(path, info, out_dir, label, stem):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = output_files(out_dir, stem)
    events = vertical_events(info["lines"], info["sr"])
    render_plot(paths["png"], info, events, label)
    write_csv(paths["csv"], events, info["sr"])
    duration = info["n_time"] / info["sr"]
    print(f"merged file: {path}")
    print(f"sample rate: {info['sr']:.6f} Hz")
    print(f"samples: {info['n_time']}")
    print(f"duration: {duration:.3f} s ({duration / 60.0:.3f} min)")
    print("time zero: first sample of the merged file")
    print("code: channel 1 is bit 0 (value 1), channel 2 is bit 1 (value 2), and so on")
    print(f"one code: rising edges within {CLUSTER_S * 1000:.0f} ms")
    for line in physical_lines(info["lines"]):
        print(
            f"  {line['label']}: {line['rise'].size} rising, {line['fall'].size} falling"
        )
    print(f"triggers: {len(events)}")
    if events:
        codes = sorted({event["code"] for event in events})
        print("codes: " + ", ".join(str(code) for code in codes))
    print(f"[WROTE] {paths['csv']}")
    print(f"[WROTE] {paths['png']}")
    return 0


def process_one(label, stem, mat, out_dir):
    mat = Path(mat)
    print(f"\n{label}")
    try:
        info = read_digital(mat)
    except (OSError, ValueError, KeyError) as exc:
        print(f"[STOP] {label}: {exc}")
        return 1
    return emit(mat, info, out_dir, label, stem)


def process_recordings(rows, data_root=None, result_root=None):
    status = 0
    for label, subject, session, mat in rows:
        if data_root is not None:
            if session is None:
                mat = output_path(subject, data_root)
            else:
                mat = session_output_path(subject, session, data_root)
        out_dir = result_dir(subject, session, RESULT_ROOT if result_root is None else result_root)
        code = process_one(label, stem_for(subject, session), mat, out_dir)
        if code != 0:
            status = 1
    return status


def known_subjects():
    early = []
    for subject, _session, _paths in EARLY_SESSIONS:
        if subject not in early:
            early.append(subject)
    return early + list(V2_SUBJECTS)


def main(argv=None, data_root=None, result_root=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in {"-h", "--help"}:
        print(__doc__.strip())
        return 0
    data_root = DATA_ROOT if data_root is None else Path(data_root)
    result_root = RESULT_ROOT if result_root is None else Path(result_root)
    if not argv:
        return process_recordings(recordings("all"), data_root, result_root)
    if len(argv) == 1 and argv[0] in {"all", "early", "v2"}:
        return process_recordings(recordings(argv[0]), data_root, result_root)
    if len(argv) == 1 and argv[0] in known_subjects():
        rows = [row for row in recordings("all") if row[1] == argv[0]]
        return process_recordings(rows, data_root, result_root)
    if len(argv) == 2 and argv[0] in known_subjects() and argv[1].startswith("ses-"):
        rows = [
            row
            for row in recordings("early")
            if row[1] == argv[0] and row[2] == argv[1]
        ]
        if not rows:
            print(f"[STOP] unknown session {argv[0]} {argv[1]}")
            return 1
        return process_recordings(rows, data_root, result_root)
    mat = Path(argv[0])
    subject = "sub-007"
    session = None
    stem = mat.stem
    if stem.startswith("sub-"):
        parts = stem.split("_")
        subject = parts[0]
        if len(parts) > 1 and parts[1].startswith("ses-"):
            session = parts[1]
    label = subject if session is None else f"{subject} {session}"
    out_dir = Path(argv[1]) if len(argv) > 1 else result_dir(subject, session, result_root)
    return process_one(label, stem, mat, out_dir)


if __name__ == "__main__":
    sys.exit(main())
