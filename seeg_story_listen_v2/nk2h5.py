#!/usr/bin/env python3
"""Preserve Nihon Kohden EEG in HDF5 and save DC05 story boundaries.

Dependencies: python3 -m pip install numpy h5py
Run on the cluster: python3 nk_story.py
Check one subject: python3 nk_story.py --subjects sub023 --scan-only

Each subject gets an nk_story.h5 file. Within each recording segment,
``words`` holds the exact native sample words in [sample, channel] order.
``story_blocks`` holds one onset and one offset per detected story block.
Sample indices are zero-based within the segment. The offset is exclusive.
A clipped boundary is recorded as -1 samples and NaN seconds.
"""

import argparse
import os
import re
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

import h5py
import numpy as np


BASE = Path("/share/workspace3/ieeg/seeg/story_listen_v2")
NUMBERS = (1, 2, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 17, 18, 19, 20, 21, 23)
SUBJECTS = [f"sub{n:03d}" for n in NUMBERS]
SESSION_DIR = set(SUBJECTS[:8])
EXPECTED_BLOCKS = 14

WORD = np.dtype("<u2")
TEXT = h5py.string_dtype("utf-8")
STORY_DTYPE = np.dtype([
    ("block", "<i4"),
    ("onset_sample", "<i8"),
    ("offset_sample", "<i8"),
    ("onset_s", "<f8"),
    ("offset_s", "<f8"),
])


def read_at(f, offset, length):
    f.seek(offset)
    data = f.read(length)
    if len(data) != length:
        raise ValueError(f"Truncated NK file at byte {offset}")
    return data


def uint(f, offset, width):
    return int.from_bytes(read_at(f, offset, width), "little")


def waveform_blocks(f):
    """Read the waveform offsets, sample rates, and electrode codes."""
    size = os.fstat(f.fileno()).st_size
    device = read_at(f, 0, 16).decode("ascii")
    if not device.startswith(("EEG-", "DAE-", "QI-")):
        raise ValueError(f"Unrecognized NK device signature {device!r}")

    extension = uint(f, 0x3EE, 4)
    extended = extension != 0
    controls = extension + 17 if extended else 0x91
    address_width, stride, pointer_offset = (8, 24, 20) if extended else (4, 20, 18)
    addresses = []
    for i in range(uint(f, controls, 1)):
        control = uint(f, controls + 1 + 20 * i, 4)
        if control == 0:
            continue
        count = uint(f, control + 17, 2 if extended else 1)
        for j in range(count):
            address = uint(f, control + pointer_offset + stride * j, address_width)
            if address:
                addresses.append(address)

    addresses.sort()
    if not addresses or len(set(addresses)) != len(addresses):
        raise ValueError("Missing or repeated NK waveform block addresses")

    blocks = []
    for offset, stop in zip(addresses, addresses[1:] + [size]):
        if offset < 0x400 or offset >= stop or read_at(f, offset, 5) != b"\x01TIME":
            raise ValueError(f"Invalid NK waveform header at byte {offset}")

        if extended:
            hz = uint(f, offset + 40, 4)
            ticks = uint(f, offset + 44, 4)
            bits = uint(f, offset + 56, 2)
            count = uint(f, offset + 68, 4)
            start_stamp = read_at(f, offset + 20, 20).decode("ascii")
            table, code_width = offset + 72, 2
        else:
            hz = uint(f, offset + 26, 2) & 0x3FFF
            ticks = uint(f, offset + 28, 4)
            bits = uint(f, offset + 36, 1)
            count = uint(f, offset + 38, 1)
            start_stamp = read_at(f, offset + 20, 6).hex()
            table, code_width = offset + 39, 1

        data_start = table + 10 * count
        if bits != 16 or count < 1 or hz < 1 or data_start >= stop:
            raise ValueError(f"Unsupported NK waveform encoding at byte {offset}")

        n_samples, remainder = divmod(stop - data_start, (count + 1) * WORD.itemsize)
        if remainder or abs(10 * n_samples - ticks * hz) >= (hz if extended else 1):
            raise ValueError(f"NK waveform size and header disagree at byte {offset}")

        table_bytes = read_at(f, table, 10 * count)
        codes = [
            int.from_bytes(table_bytes[i:i + code_width], "little")
            for i in range(0, len(table_bytes), 10)
        ]
        blocks.append((data_start, stop, n_samples, hz, start_stamp, codes))

    return device, blocks


def electrode_names(data):
    for encoding in ("utf-8-sig", "gb18030", "latin1"):
        try:
            lines = data.decode(encoding).splitlines()
            break
        except UnicodeDecodeError:
            continue

    labels = {}
    section = ""
    for line in lines:
        line = line.strip()
        if line.startswith("["):
            section = line.upper()
        elif section == "[ELECTRODE]":
            key, _, value = line.partition("=")
            if key.strip().isdigit():
                labels[int(key)] = value.strip()
    return labels


def long_runs(mask, minimum):
    bounds = np.flatnonzero(np.diff(mask, prepend=False, append=False)).reshape(-1, 2)
    return bounds[bounds[:, 1] - bounds[:, 0] >= minimum, 0]


def detect_story_blocks(signal, hz, args):
    if args.thresholds:
        low, high = args.thresholds
    else:
        idle, active = np.percentile(signal, [1, 99])
        span = active - idle
        if span < 64:
            raise ValueError("DC05 level separation is too small for automatic thresholds")
        low, high = idle + 0.20 * span, idle + 0.50 * span

    min_low = max(1, int(np.ceil(args.min_low_ms * hz / 1000)))
    min_high = max(1, int(np.ceil(args.min_high_ms * hz / 1000)))
    lows = long_runs(signal <= low, min_low)
    highs = long_runs(signal >= high, min_high)

    # Accept the first sustained high after each sustained low.
    prior_lows = np.searchsorted(lows, highs)
    first_after_low = prior_lows != np.r_[0, prior_lows][:-1]
    accepted = first_after_low | (highs == 0)
    rises = highs[accepted]
    if not rises.size:
        return np.empty(0, dtype=STORY_DTYPE), low, high

    next_low = prior_lows[accepted]
    fall_observed = next_low < len(lows)
    falls = np.full(rises.size, -1, dtype=np.int64)
    falls[fall_observed] = lows[next_low[fall_observed]]

    # Split the pulse train at gaps longer than the configured idle interval.
    breaks = np.flatnonzero(rises[1:] - falls[:-1] > args.gap_s * hz)
    onsets = rises[np.r_[0, breaks + 1]]
    offsets = falls[np.r_[breaks, len(rises) - 1]]

    stories = np.empty(len(onsets), dtype=STORY_DTYPE)
    stories["block"] = np.arange(1, len(stories) + 1)
    stories["onset_sample"] = np.where(onsets > 0, onsets, -1)
    stories["offset_sample"] = offsets
    stories["onset_s"] = np.where(onsets > 0, onsets / hz, np.nan)
    stories["offset_s"] = np.where(offsets >= 0, offsets / hz, np.nan)
    return stories, low, high


def write_waveform(group, f, previous_stop, data_start, words, codes, names, hz, start_stamp):
    group.attrs["sampling_rate_hz"] = hz
    group.attrs["nk_start_stamp"] = start_stamp
    group.attrs["source_sample_byte_offset"] = data_start
    group.create_dataset("channel_names", data=names, dtype=TEXT)
    group.create_dataset("channel_codes", data=np.asarray(codes + [-1], dtype="<i4"))

    header = read_at(f, previous_stop, data_start - previous_stop)
    group.create_dataset("nk_bytes_before_samples", data=np.frombuffer(header, dtype="u1"))

    # Stream the original words into HDF5 in chunks of approximately 1 MiB.
    rows = min(len(words), max(1, 2**20 // (words.shape[1] * WORD.itemsize)))
    out = group.create_dataset(
        "words", shape=words.shape, dtype=WORD,
        chunks=(rows, words.shape[1]), fletcher32=True,
    )
    for i in range(0, len(words), rows):
        out[i:i + rows] = words[i:i + rows]


def process_recording(path, subject_dir, record, args):
    sidecars = {
        p.suffix.lower(): p
        for p in sorted(path.parent.iterdir())
        if p != path and p.stem.casefold() == path.stem.casefold()
    }
    label_file = sidecars.get(".21e")
    label_data = label_file.read_bytes() if label_file else b""
    labels = electrode_names(label_data)
    total = 0
    qc_ok = True
    previous_stop = 0

    with path.open("rb") as f:
        device, blocks = waveform_blocks(f)
        if record is not None:
            record.attrs["source"] = str(path.relative_to(subject_dir))
            record.attrs["nk_device"] = device
            metadata = record.create_group("nk_metadata")
            for suffix in (".21e", ".11d"):
                sidecar = sidecars.get(suffix)
                if sidecar is not None and sidecar.is_file():
                    data = label_data if suffix == ".21e" else sidecar.read_bytes()
                    metadata.create_dataset(sidecar.name, data=np.frombuffer(data, dtype="u1"))

        for i, (offset, stop, n_samples, hz, start_stamp, codes) in enumerate(blocks, 1):
            names = [labels.get(code, f"NK_{code}") for code in codes] + ["Events/Markers"]
            columns = [
                j for j, name in enumerate(names)
                if re.fullmatch(r"DC[ _-]*0*5", name, re.IGNORECASE)
            ]
            words = np.memmap(
                f, dtype=WORD, mode="r", offset=offset, shape=(n_samples, len(names))
            )

            group = None if record is None else record.create_group(f"segment_{i:03d}")
            if group is not None:
                write_waveform(
                    group, f, previous_stop, offset, words, codes, names, hz, start_stamp
                )
            previous_stop = stop

            stories = np.empty(0, dtype=STORY_DTYPE)
            qc = "ok"
            if len(columns) == 1:
                dc05 = columns[0]
                if group is not None:
                    group.attrs["dc05_column"] = dc05
                try:
                    stories, low, high = detect_story_blocks(words[:, dc05].copy(), hz, args)
                    if group is not None:
                        group.attrs.update(low_threshold=low, high_threshold=high)
                    if not len(stories):
                        qc = "no DC05 story blocks detected"
                    elif np.any(stories["onset_sample"] < 0) or np.any(stories["offset_sample"] < 0):
                        qc = "story boundary missing at recording start or end"
                except ValueError as exc:
                    qc = str(exc)
            else:
                qc = f"found {len(columns)} DC05 columns in the recorded channel map"
            del words

            total += len(stories)
            qc_ok &= qc == "ok"
            if group is not None:
                group.create_dataset("story_blocks", data=stories)
                group.attrs["trigger_status"] = qc
            print(
                f"  {path.name}, segment {i}: {n_samples:,} samples x {len(names)} words "
                f"at {hz} Hz, {len(stories)} story blocks ({qc})",
                flush=True,
            )

    return total, qc_ok


def process_subject(subject, args):
    subject_dir = args.base / subject
    source = subject_dir / "ses01" if subject in SESSION_DIR else subject_dir
    paths = sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() == ".eeg")
    if not paths:
        raise FileNotFoundError(f"No NK .EEG files under {source}")
    print(subject, flush=True)

    dest_dir = args.output_root / subject if args.output_root else subject_dir
    target = dest_dir / "nk_story.h5"
    temporary = None

    try:
        if not args.scan_only:
            dest_dir.mkdir(parents=True, exist_ok=True)
            if target.exists() and not args.overwrite:
                raise FileExistsError(f"{target} already exists (use --overwrite to replace it)")
            with tempfile.NamedTemporaryFile(dir=dest_dir, prefix=".nk_story_", delete=False) as tmp:
                temporary = Path(tmp.name)

        context = nullcontext() if temporary is None else h5py.File(temporary, "w")
        with context as h:
            total = 0
            all_segments_ok = True
            for i, path in enumerate(paths, 1):
                record = None if h is None else h.create_group(f"recording_{i:03d}")
                count, segment_ok = process_recording(path, subject_dir, record, args)
                total += count
                all_segments_ok &= segment_ok

            ok = all_segments_ok and total == EXPECTED_BLOCKS
            if h is not None:
                h.attrs.update(
                    subject=subject, expected_story_blocks=EXPECTED_BLOCKS,
                    story_blocks=total, trigger_qc_pass=ok, gap_s=args.gap_s,
                    min_low_ms=args.min_low_ms, min_high_ms=args.min_high_ms,
                )

        if temporary is not None:
            if args.overwrite:
                os.replace(temporary, target)
            else:
                os.link(temporary, target)
            print(f"  Saved {target}", flush=True)

        status = "" if ok else " Review trigger QC."
        print(f"  Detected {total} story blocks (expected {EXPECTED_BLOCKS}).{status}", flush=True)
        return ok

    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(
        description="Preserve NK samples and extract DC05 story boundaries"
    )
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--subjects", nargs="+", choices=SUBJECTS, default=SUBJECTS)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--scan-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--gap-s", type=float, default=5.0)
    parser.add_argument("--min-low-ms", type=float, default=5.0)
    parser.add_argument("--min-high-ms", type=float, default=5.0)
    parser.add_argument("--thresholds", type=float, nargs=2, metavar=("LOW", "HIGH"))
    args = parser.parse_args()

    settings = [args.gap_s, args.min_low_ms, args.min_high_ms]
    if not all(np.isfinite(x) and x > 0 for x in settings):
        parser.error("Gap and minimum dwell times must be finite and positive")
    if args.thresholds and not 0 <= args.thresholds[0] < args.thresholds[1] <= 65535:
        parser.error("Thresholds must satisfy 0 <= LOW < HIGH <= 65535")

    failures = []
    for subject in args.subjects:
        try:
            if not process_subject(subject, args):
                failures.append(subject)
        except (OSError, ValueError) as exc:
            print(f"{subject}: {exc}", file=sys.stderr)
            failures.append(subject)

    if failures:
        print("Check these subjects: " + ", ".join(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
