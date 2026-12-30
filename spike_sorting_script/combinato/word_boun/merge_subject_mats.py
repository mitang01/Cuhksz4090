#!/usr/bin/env python3
"""Merge word_boun Intan .mat chunks into one file per recording.

amplifier_data keeps every amplifier channel that is present in every
chunk of that recording. channel_number is the Intan label, such as
A-017. sub-007 through sub-012 and sub-005 and sub-006 are 1-based.
sub-004 starts at A-000. brain_region marks the microwires in REGIONS.
Rows with a blank brain_region stay in the file and are not sorted.

Before concatenating, channel names are compared. When a name is present
in one chunk and absent from another, the script prints the subject,
session, recording, and channel, then deletes that channel from every
chunk in the session. sub-005 session 1 is the usual case: one file has
128 channels and the next has 127 because A-008 vanished, so the merged
file has 127 channels. A count mismatch without names, or shared
channels in different orders, is left unmerged.

Output, when the recording can be aligned:

  /share/workspace3/ieeg/micro/word_boun_perce_v2/sub-007/sub-007.mat

Chunks are concatenated in filename order along the time axis.
amplifier_data holds the kept channels. board_dig_in_data is copied in
full when every chunk has it. channel_number and brain_region say which
row is which. The merged file is HDF5. Read it with h5py.

Each HDF5 chunk is read once. MATLAB v7.3 stores a channel as a long
compressed chunk, so a short slice across every channel decompresses
the whole recording, and the next slice does it again. That repeated
read is what filled the node. The merged array is only the channels and
samples stored in the files. Before writing, the script prints [SIZE]
with that array's real size. It is about the same size as the raw
files, and smaller when a channel is dropped.

Raw folders:

  /share/workspace3/ieeg/micro/word_boun_perce_v2/sub-007/ses-01
  /share/workspace3/ieeg/micro/word_boun_perce_v2/sub-008/ses-01
  /share/workspace3/ieeg/micro/word_boun_perce_v2/sub-009/ses-01
  /share/workspace3/ieeg/micro/word_boun_perce_v2/sub-010/ses-01
  /share/workspace3/ieeg/micro/word_boun_perce_v2/sub-011/ses-02
  /share/workspace3/ieeg/micro/word_boun_perce_v2/sub-012

sub-008 has one raw file, so nothing is concatenated. A raw export is
rewritten into the merged layout. A file that already has that layout is
moved to sub-008/sub-008.mat. Raw chunks for the other subjects stay where
they are.

sub-012 keeps its raw files directly in the subject folder. There is no
session directory.

Sorting results are not written here. combinato_step1.py writes those
under /share/home/mitan/combinato_result/word_boun.

sub-004, sub-005, and sub-006 each have several recordings. A session
is merged on its own, in the order listed in EARLY_SESSIONS. A session with one
file is converted into that same layout, not concatenated. Merged files
are written next to the later subjects, for example:

  /share/workspace3/ieeg/micro/word_boun_perce_v2/sub-004/ses-01/sub-004_ses-01.mat
  /share/workspace3/ieeg/micro/word_boun_perce_v2/sub-005/ses-06/sub-005_ses-06.mat

sub-013 is one recording. Every .mat under this folder is merged,
including a .mat one folder down:

  /share/workspace3/ieeg/micro/gzw/1123/Temp_261123_160534

Chunks are ordered by the Temp timestamp in the file name. The merged
file is:

  /share/workspace3/ieeg/micro/word_boun_perce_v2/sub-013/sub-013.mat

Channel labels, from the mountainsort notes for these amplifiers:

  sub-004 is A-000..A-079. Kept wires are A-000..A-015 Amygdala,
  A-016..A-031 HG, A-032..A-047 ATL, A-048..A-063 VmPFC.
  A-064..A-079 are not assigned.
  sub-005 is A-001..A-128. Kept wires are A-065..A-080 ATL,
  A-081..A-096 HG, A-097..A-112 VmPFC, A-113..A-128 Amygdala.
  sub-006 is A-001..A-128. Kept wires are A-065..A-080 ATL,
  A-081..A-096 HG, A-097..A-112 Amygdala, A-113..A-128 VmPFC.
  sub-013 is A-001..A-064. Kept wires are A-001..A-016 ATL,
  A-017..A-032 HG, A-033..A-048 VmPFC, A-049..A-064 Amygdala.

Run all 12 sessions in one process:

  python merge_subject_mats.py early

That is one long job. To keep a crash inside a single session, submit
merge_early_sub004_006.sbatch. It runs 12 tasks, one session each, and
only one task at a time (1 CPU, 8 GB). A finished session is skipped,
so submitting the array again continues at the session that failed.

  python merge_subject_mats.py early JOB 12

JOB is 1-based. Task 1 is sub-004 ses-01 and task 12 is sub-006 ses-03.

Merge only sub-013:

  python merge_subject_mats.py sub013

A finished sub-013 file is skipped. merge_sub013.sbatch runs that
command as one low-load job.

No argument merges sub-007 through sub-012 and then the early sessions.
v2 merges only sub-007 through sub-012. early and the default run leave
sub-013 alone.

If amplifier channel counts, digital channel counts, or channel names
disagree inside one recording, or a requested channel is missing, that
recording is skipped and the reason is printed. Other recordings continue.
"""

import os
import re
import shutil
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import h5py
import numpy as np

ROOT = Path("/share/workspace3/ieeg/micro/word_boun_perce_v2")
# Session folder under the subject. None means the raw files are in the
# subject folder itself.
SUBJECTS = [
    ("sub-007", "ses-01"),
    ("sub-008", "ses-01"),
    ("sub-009", "ses-01"),
    ("sub-010", "ses-01"),
    ("sub-011", "ses-02"),
    ("sub-012", None),
]
# One raw .mat. Do not concatenate. Still write <subject>/<subject>.mat.
SINGLE_FILE_SUBJECTS = {"sub-008"}
# sub-004..006 raw files. Each session is one recording. Paths are listed
# in concatenation order. A one-file session is converted, not concatenated.
V1 = Path("/share/workspace3/ieeg/micro/word_boun_perce_v1")
SUB5 = Path("/share/workspace2/tangmi/20260120-20260123/0121/bistable_sub5")
DAY0123 = Path("/share/workspace2/tangmi/20260120-20260123/0123")
EARLY_SESSIONS = [
    ("sub-004", "ses-01", [
        V1 / "sub-004" / "1" / "Temp_251230_130425.mat",
        V1 / "sub-004" / "1" / "Temp_251230_131425.mat",
    ]),
    ("sub-004", "ses-02", [
        V1 / "sub-004" / "2" / "Temp_251230_131937.mat",
        V1 / "sub-004" / "2" / "Temp_251230_132937.mat",
    ]),
    ("sub-004", "ses-03", [
        V1 / "sub-004" / "3" / "Temp_251230_144706.mat",
        V1 / "sub-004" / "3" / "Temp_251230_145706.mat",
    ]),
    ("sub-005", "ses-01", [
        SUB5 / "Temp_260121_095012" / "Temp_260121_095012.mat",
        SUB5 / "Temp_260121_095012" / "Temp_260121_100012.mat",
    ]),
    ("sub-005", "ses-02", [
        SUB5 / "Temp_260121_103639" / "Temp_260121_103639.mat",
        SUB5 / "Temp_260121_103639" / "Temp_260121_104639.mat",
    ]),
    ("sub-005", "ses-03", [
        SUB5 / "Temp_260121_104824" / "Temp_260121_104824.mat",
        SUB5 / "Temp_260121_104824" / "Temp_260121_105825.mat",
    ]),
    ("sub-005", "ses-04", [
        SUB5 / "Temp_260121_105933" / "Temp_260121_105933.mat",
        SUB5 / "Temp_260121_105933" / "Temp_260121_110933.mat",
    ]),
    ("sub-005", "ses-05", [
        SUB5 / "Temp_260121_125018" / "Temp_260121_125018.mat",
        SUB5 / "Temp_260121_125018" / "Temp_260121_130018.mat",
    ]),
    ("sub-005", "ses-06", [
        SUB5 / "Temp_260121_130023" / "Temp_260121_130023.mat",
    ]),
    ("sub-006", "ses-01", [
        DAY0123 / "bistable_sub6_1" / "Temp_260123_115236" / "Temp_260123_115236.mat",
        DAY0123 / "bistable_sub6_1" / "Temp_260123_115236" / "Temp_260123_120236.mat",
    ]),
    ("sub-006", "ses-02", [
        DAY0123 / "bistable_sub6_2" / "Temp_260123_120327" / "Temp_260123_120327.mat",
        DAY0123 / "bistable_sub6_2" / "Temp_260123_120327" / "Temp_260123_121328.mat",
    ]),
    ("sub-006", "ses-03", [
        DAY0123 / "bistable_sub6_3" / "Temp_260123_121427" / "Temp_260123_121427.mat",
    ]),
]
# Inclusive channel labels. sub-007..012 and sub-005..006 are 1-based
# Intan names (A-017, A-065). sub-004 names start at A-000.
REGIONS = {
    "sub-007": [
        (17, 32, "ATL"),
        (33, 48, "VmPFC"),
        (65, 80, "HG"),
        (97, 112, "Amygdala"),
    ],
    "sub-008": [
        (17, 32, "ATL"),
        (33, 48, "Amygdala"),
        (49, 64, "HG"),
        (97, 112, "VmPFC"),
    ],
    "sub-009": [
        (1, 16, "Amygdala"),
        (17, 32, "VmPFC"),
        (33, 48, "HG"),
    ],
    "sub-010": [
        (17, 32, "Amygdala"),
        (33, 48, "VmPFC"),
    ],
    "sub-011": [
        (17, 32, "HG"),
        (33, 48, "ATL"),
    ],
    "sub-012": [
        (1, 16, "ATL"),
        (17, 32, "HG"),
        (33, 48, "Amygdala"),
        # Same VmPFC spelling as the other subjects.
        (49, 64, "VmPFC"),
    ],
    "sub-004": [
        (0, 15, "Amygdala"),
        (16, 31, "HG"),
        (32, 47, "ATL"),
        (48, 63, "VmPFC"),
    ],
    "sub-005": [
        (65, 80, "ATL"),
        (81, 96, "HG"),
        (97, 112, "VmPFC"),
        (113, 128, "Amygdala"),
    ],
    "sub-006": [
        (65, 80, "ATL"),
        (81, 96, "HG"),
        (97, 112, "Amygdala"),
        (113, 128, "VmPFC"),
    ],
    "sub-013": [
        (1, 16, "ATL"),
        (17, 32, "HG"),
        # Same VmPFC spelling as the other subjects.
        (33, 48, "VmPFC"),
        (49, 64, "Amygdala"),
    ],
}
# sub-013 raw chunks. The file names are read from the folder at run time.
SUB013_RAW = Path("/share/workspace3/ieeg/micro/gzw/1123/Temp_261123_160534")
TEMP_STAMP = re.compile(r"^Temp_(\d{6})_(\d{6})\.mat$")
# A contiguous file is copied in pieces no larger than this.
MAX_READ_BYTES = 256 * 1024 ** 2
# One HDF5 chunk, read once. Larger than this is refused.
HARD_READ_BYTES = 8 * 1024 ** 3
PROGRESS_BYTES = 256 * 1024 ** 2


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
    for ref in np.asarray(group[key], dtype=object).ravel():
        arr = np.asarray(h5[ref]).ravel()
        if arr.dtype.kind in {"U", "S"}:
            names.append("".join(str(x) for x in arr).strip())
        elif np.issubdtype(arr.dtype, np.integer):
            names.append("".join(chr(int(c)) for c in arr if 0 < int(c) < 256).strip())
        else:
            names.append("")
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


def inspect_file(path):
    info = {"path": path}
    if not h5py.is_hdf5(str(path)):
        raise ValueError(f"{path.name} is not an HDF5/v7.3 mat file")
    with h5py.File(path, "r") as h5:
        if "amplifier_data" not in h5:
            raise KeyError(f"{path.name} has no amplifier_data")
        amp_shape = tuple(int(x) for x in h5["amplifier_data"].shape)
        amp_names = channel_names(h5, "amplifier_channels")
        n_amp, n_amp_time, amp_axis = time_axis(amp_shape, len(amp_names))
        info.update(
            amp_shape=amp_shape,
            amp_names=amp_names,
            n_amp=n_amp,
            n_amp_time=n_amp_time,
            amp_time_axis=amp_axis,
        )
        if "board_dig_in_data" not in h5:
            info.update(dig_shape=None, dig_names=[], n_dig=None, n_dig_time=None, dig_time_axis=None)
            return info
        dig_shape = tuple(int(x) for x in h5["board_dig_in_data"].shape)
        dig_names = channel_names(h5, "board_dig_in_channels")
        n_dig, n_dig_time, dig_axis = time_axis(dig_shape, len(dig_names))
        info.update(
            dig_shape=dig_shape,
            dig_names=dig_names,
            n_dig=n_dig,
            n_dig_time=n_dig_time,
            dig_time_axis=dig_axis,
        )
    return info


def usable(names):
    return bool(names) and all(names)


def name_number(name):
    digits = "".join(ch for ch in name if ch.isdigit())
    if not digits:
        return None
    return int(digits)


def wanted(subject):
    numbers = []
    regions = []
    for start, end, region in REGIONS[subject]:
        for number in range(start, end + 1):
            numbers.append(number)
            regions.append(region)
    return numbers, regions


def channel_indices(info, numbers):
    """Return (indices, how). how is 'name', 'position', or an error string."""
    names = info["amp_names"]
    if usable(names):
        by_number = {}
        for i, name in enumerate(names):
            number = name_number(name)
            if number is None:
                return None, f"could not read a channel number from name {name!r}"
            if number in by_number:
                return None, f"channel number {number} appears twice ({name})"
            by_number[number] = i
        missing = [n for n in numbers if n not in by_number]
        if missing:
            return None, f"requested channels not in file: {missing}"
        return [by_number[n] for n in numbers], "name"
    # sub-004 labels are A-000..A-079, so a missing name list is 0-based.
    zero_based = bool(numbers) and min(numbers) == 0
    if zero_based:
        missing = [n for n in numbers if n < 0 or n >= info["n_amp"]]
        if missing:
            last = info["n_amp"] - 1
            return None, f"requested channels outside 0..{last}: {missing}"
        return list(numbers), "position"
    missing = [n for n in numbers if n < 1 or n > info["n_amp"]]
    if missing:
        return None, f"requested channels outside 1..{info['n_amp']}: {missing}"
    return [n - 1 for n in numbers], "position"


def position_message(numbers):
    if numbers and min(numbers) == 0:
        return "  channel names were not found; selected channels by 0-based label position"
    return "  channel names were not found; selected channels by 1-based position"


def mismatch_lines(files_info):
    detail = []
    reasons = []
    for info in files_info:
        dig = "none" if info["n_dig"] is None else str(info["n_dig"])
        detail.append(
            f"  {info['path'].name}: amplifier_channels={info['n_amp']} "
            f"amplifier_samples={info['n_amp_time']} "
            f"dig_channels={dig} shape={info['amp_shape']}"
        )

    if len({info["amp_time_axis"] for info in files_info}) != 1:
        reasons.append("amplifier array orientation differs across files")

    has_dig = [info["n_dig"] is not None for info in files_info]
    if any(has_dig) and not all(has_dig):
        reasons.append("board_dig_in_data is missing from some files")
    if all(has_dig):
        n_dig = {info["n_dig"] for info in files_info}
        if len(n_dig) != 1:
            reasons.append(f"digital channel counts differ: {sorted(n_dig)}")
        if len({info["dig_time_axis"] for info in files_info}) != 1:
            reasons.append("digital array orientation differs across files")
        for info in files_info:
            if info["n_dig_time"] != info["n_amp_time"]:
                reasons.append(
                    f"{info['path'].name}: amplifier samples {info['n_amp_time']} "
                    f"!= digital samples {info['n_dig_time']}"
                )
        dig_name_lists = [tuple(info["dig_names"]) for info in files_info]
        if any(usable(names) for names in dig_name_lists):
            if not all(usable(names) for names in dig_name_lists) or len(set(dig_name_lists)) != 1:
                reasons.append("digital channel names differ or are missing in some files")
    return detail, reasons


def format_bytes(n):
    n = int(n)
    if n < 1024:
        return f"{n} B"
    if n < 1024 ** 2:
        return f"{n / 1024:.1f} KiB"
    if n < 1024 ** 3:
        return f"{n / 1024 ** 2:.1f} MiB"
    return f"{n / 1024 ** 3:.2f} GiB"


def assert_output_fits(kind, out_bytes, source_bytes, disk_bytes):
    """Refuse a write that invents samples or dwarfs the raw files.

    disk_bytes is ignored when it is 0. Callers pass 0 for a compressed
    source, because the uncompressed array is then legitimately larger
    than the file.
    """
    if out_bytes > source_bytes:
        raise RuntimeError(
            f"refusing to write {format_bytes(out_bytes)} of {kind}; "
            f"the source arrays contain {format_bytes(source_bytes)}"
        )
    if (
        disk_bytes > 0
        and out_bytes > disk_bytes * 8
        and out_bytes > disk_bytes + (1 << 30)
    ):
        raise RuntimeError(
            f"refusing to write {format_bytes(out_bytes)} of {kind}; "
            f"the raw files are {format_bytes(disk_bytes)}"
        )


def array_is_compressed(path, key):
    with h5py.File(path, "r") as h5:
        if key not in h5:
            return False
        return bool(h5[key].compression)


def _axis_range(selection, axis, length):
    sel = selection[axis]
    if isinstance(sel, slice):
        start, stop, step = sel.indices(int(length))
        if step != 1:
            raise ValueError("HDF5 chunk is not contiguous")
        return start, stop
    index = int(sel)
    return index, index + 1


def _selection_nbytes(dataset, selection):
    count = 1
    for axis, length in enumerate(dataset.shape):
        start, stop = _axis_range(selection, axis, length)
        count *= stop - start
    return count * int(dataset.dtype.itemsize)


def _piece(block, time_axis, local_channel):
    if time_axis == 1:
        piece = block[local_channel]
    else:
        piece = block[:, local_channel]
    return np.asarray(piece).reshape(-1)


def _write_piece(out_ds, time_axis, out_row, time_pos, piece):
    n = int(piece.size)
    if n == 0:
        return
    if time_axis == 1:
        out_ds[out_row, time_pos:time_pos + n] = piece
    else:
        out_ds[time_pos:time_pos + n, out_row] = piece


def _refuse_huge_chunk(label, nbytes):
    if nbytes > HARD_READ_BYTES:
        raise MemoryError(
            f"{label}: one HDF5 chunk is {format_bytes(nbytes)}; "
            "refusing to decompress it"
        )


def visit_channel(dataset, time_axis, channel, consumer):
    """Call consumer(time_pos, samples) for one channel.

    A chunk is read at most once. Slicing 200,000 samples off a MATLAB
    v7.3 channel decompresses that channel's whole chunk, then the next
    slice decompresses it again.
    """
    channel = int(channel)
    n_time = int(dataset.shape[time_axis])
    if n_time == 0:
        return
    if not dataset.chunks:
        item = max(int(dataset.dtype.itemsize), 1)
        span = max(1, min(n_time, MAX_READ_BYTES // item))
        pos = 0
        while pos < n_time:
            take = min(span, n_time - pos)
            if time_axis == 1:
                piece = dataset[channel, pos:pos + take]
            else:
                piece = dataset[pos:pos + take, channel]
            consumer(pos, np.asarray(piece).reshape(-1))
            pos += take
        return
    channel_axis = 1 - time_axis
    n_chan = int(dataset.shape[channel_axis])
    for selection in dataset.iter_chunks():
        c0, c1 = _axis_range(selection, channel_axis, n_chan)
        if channel < c0 or channel >= c1:
            continue
        _refuse_huge_chunk("channel", _selection_nbytes(dataset, selection))
        t0, _t1 = _axis_range(selection, time_axis, n_time)
        block = np.asarray(dataset[selection])
        consumer(t0, _piece(block, time_axis, channel - c0))


def copy_dataset(dataset, time_axis, channel_index, out_ds, start, label=""):
    """Copy the selected channels, reading each HDF5 chunk once."""
    index = [int(i) for i in np.asarray(channel_index).tolist()]
    out_of = {src: row for row, src in enumerate(index)}
    n_time = int(dataset.shape[time_axis])
    copied = 0
    next_report = PROGRESS_BYTES

    def take(src, pos, piece):
        nonlocal copied, next_report
        _write_piece(out_ds, time_axis, out_of[src], start + pos, piece)
        copied += int(piece.size) * int(np.dtype(piece.dtype).itemsize)
        if copied >= next_report:
            print(f"    [COPY] {label} {format_bytes(copied)}", flush=True)
            next_report += PROGRESS_BYTES

    print(
        f"  [COPY] {label}: {len(index)} channels x {n_time} samples "
        f"{dataset.dtype} chunks={dataset.chunks}",
        flush=True,
    )
    if dataset.chunks:
        channel_axis = 1 - time_axis
        n_chan = int(dataset.shape[channel_axis])
        for selection in dataset.iter_chunks():
            c0, c1 = _axis_range(selection, channel_axis, n_chan)
            kept = [c for c in range(c0, c1) if c in out_of]
            if not kept:
                continue
            _refuse_huge_chunk(label, _selection_nbytes(dataset, selection))
            t0, _t1 = _axis_range(selection, time_axis, n_time)
            block = np.asarray(dataset[selection])
            for src in kept:
                take(src, t0, _piece(block, time_axis, src - c0))
    else:
        for src in index:
            visit_channel(
                dataset,
                time_axis,
                src,
                lambda pos, piece, src=src: take(src, pos, piece),
            )
    return start + n_time


def copy_blocks(src_path, key, time_axis, channel_index, out_ds, start):
    # A small raw-data cache. The default cache will hold every channel
    # chunk that a short time slice touches, which is the whole file.
    with h5py.File(src_path, "r", rdcc_nbytes=1 << 20, rdcc_nslots=521) as src:
        return copy_dataset(
            src[key],
            time_axis,
            channel_index,
            out_ds,
            start,
            label=f"{Path(src_path).name} {key}",
        )


def recording_name(info):
    return info.get("source_name", info["path"].name)


def region_by_number(subject):
    region_of = {}
    for start, end, region in REGIONS[subject]:
        for number in range(start, end + 1):
            region_of[number] = region
    return region_of


def label_channel_names(subject, names):
    """Return (numbers, regions) or (None, error)."""
    region_of = region_by_number(subject)
    numbers = []
    regions = []
    seen = set()
    for name in names:
        number = name_number(name)
        if number is None:
            return None, f"could not read a channel number from name {name!r}"
        if number in seen:
            return None, f"channel number {number} appears twice"
        seen.add(number)
        numbers.append(number)
        regions.append(region_of.get(number, ""))
    return (numbers, regions), None


def plan_amplifier(subject, files_info):
    """Align amplifier rows across chunks.

    Return (plan, error). plan["missing"] lists (recording, channel name)
    for a channel that vanished from that recording. Those channels are
    left out of every chunk. Shared channels keep the first chunk's order.
    """
    named = [
        usable(info["amp_names"]) and len(info["amp_names"]) == info["n_amp"]
        for info in files_info
    ]
    if any(named) and not all(named):
        return None, (
            "amplifier channel names are missing from some recordings, "
            "so a vanished channel cannot be verified"
        )
    if all(named):
        return plan_named_channels(subject, files_info)
    counts = sorted({info["n_amp"] for info in files_info})
    if len(counts) != 1:
        return None, (
            f"amplifier channel counts differ ({counts}) and channel names "
            "are missing, so the vanished channel cannot be verified"
        )
    return plan_unnamed_channels(subject, files_info), None


def plan_named_channels(subject, files_info):
    lists = []
    for info in files_info:
        names = list(info["amp_names"])
        if len(names) != len(set(names)):
            return None, f"{recording_name(info)} has a repeated amplifier channel name"
        lists.append(names)
    shared = set(lists[0])
    for names in lists[1:]:
        shared &= set(names)
    def kept(names):
        return [name for name in names if name in shared]
    order = kept(lists[0])
    if not order:
        return None, "recordings share no amplifier channel names"
    if any(kept(names) != order for names in lists):
        return None, (
            "shared amplifier channels are in different orders, "
            "so this is not a vanished channel"
        )
    appeared = []
    for names in lists:
        for name in names:
            if name not in shared and name not in appeared:
                appeared.append(name)
    missing = []
    for name in appeared:
        for info, names in zip(files_info, lists):
            if name not in names:
                missing.append((recording_name(info), name))
    indices = []
    for names in lists:
        locate = {name: i for i, name in enumerate(names)}
        indices.append([locate[name] for name in order])
    labeled, err = label_channel_names(subject, order)
    if err:
        return None, err
    numbers, regions = labeled
    return {
        "indices": indices,
        "numbers": numbers,
        "regions": regions,
        "names": order,
        "missing": missing,
    }, None


def plan_unnamed_channels(subject, files_info):
    """Equal channel counts and no names. Keep every row, in file order."""
    n_amp = files_info[0]["n_amp"]
    zero_based = min(start for start, _end, _region in REGIONS[subject]) == 0
    numbers = list(range(n_amp)) if zero_based else list(range(1, n_amp + 1))
    region_of = region_by_number(subject)
    return {
        "indices": [list(range(n_amp)) for _info in files_info],
        "numbers": numbers,
        "regions": [region_of.get(number, "") for number in numbers],
        "names": [f"A-{number:03d}" for number in numbers],
        "missing": [],
    }


def report_missing(subject, session, missing):
    if not missing:
        return
    label = subject if session is None else f"{subject} {session}"
    for recording, channel in missing:
        print(
            f"[MISSING] {label}: recording {recording} is missing channel {channel}"
        )
    dropped = list(dict.fromkeys(channel for _recording, channel in missing))
    print(
        f"[DROP] {label}: removed {', '.join(dropped)} "
        "from every recording in this session"
    )


def write_merged(files_info, out_path, indices_per_file, numbers, regions, names=None):
    first = files_info[0]
    amp_axis = first["amp_time_axis"]
    n_keep = len(indices_per_file[0])
    if any(len(indices) != n_keep for indices in indices_per_file):
        raise ValueError("aligned amplifier channel counts differ")
    n_time = sum(info["n_amp_time"] for info in files_info)
    amp_shape = (n_keep, n_time) if amp_axis == 1 else (n_time, n_keep)

    tmp = out_path.with_suffix(".mat.partial")
    if tmp.exists():
        tmp.unlink()
    try:
        with h5py.File(files_info[0]["path"], "r") as src:
            amp_dtype = src["amplifier_data"].dtype
            dig_dtype = src["board_dig_in_data"].dtype if first["n_dig"] is not None else None
        amp_item = int(np.dtype(amp_dtype).itemsize)
        amp_bytes = n_keep * n_time * amp_item
        source_amp = sum(info["n_amp"] * info["n_amp_time"] for info in files_info) * amp_item
        disk_bytes = sum(Path(info["path"]).stat().st_size for info in files_info)
        compressed = any(
            array_is_compressed(info["path"], "amplifier_data") for info in files_info
        )
        assert_output_fits(
            "amplifier_data", amp_bytes, source_amp, 0 if compressed else disk_bytes
        )
        if first["n_dig"] is not None:
            dig_item = int(np.dtype(dig_dtype).itemsize)
            dig_bytes = first["n_dig"] * n_time * dig_item
            source_dig = sum(
                info["n_dig"] * info["n_dig_time"] for info in files_info
            ) * dig_item
            assert_output_fits("board_dig_in_data", dig_bytes, source_dig, 0)
        print(
            f"  [SIZE] amplifier {n_keep} x {n_time} {amp_dtype} = "
            f"{format_bytes(amp_bytes)} (raw files {format_bytes(disk_bytes)})",
            flush=True,
        )
        with h5py.File(tmp, "w") as out:
            amp = out.create_dataset("amplifier_data", shape=amp_shape, dtype=amp_dtype)
            written = 0
            for info, indices in zip(files_info, indices_per_file):
                written = copy_blocks(
                    info["path"], "amplifier_data", amp_axis, indices, amp, written
                )
            if first["n_dig"] is not None:
                dig_axis = first["dig_time_axis"]
                n_dig = first["n_dig"]
                dig_index = list(range(n_dig))
                dig_shape = (n_dig, n_time) if dig_axis == 1 else (n_time, n_dig)
                dig = out.create_dataset("board_dig_in_data", shape=dig_shape, dtype=dig_dtype)
                written_dig = 0
                for info in files_info:
                    written_dig = copy_blocks(
                        info["path"], "board_dig_in_data", dig_axis, dig_index, dig, written_dig
                    )
            text = h5py.string_dtype(encoding="utf-8")
            out.create_dataset("channel_number", data=np.asarray(numbers, dtype=np.int32))
            out.create_dataset("brain_region", data=np.asarray(regions, dtype=text))
            if names:
                out.create_dataset(
                    "amplifier_channel_names", data=np.asarray(names, dtype=text)
                )
            source = [info.get("source_name", info["path"].name) for info in files_info]
            out.create_dataset("source_files", data=np.asarray(source, dtype=text))
        tmp.replace(out_path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return n_keep, n_time


def emit_merged(subject, session, files_info, out_path):
    """Align, report any vanished channel, and write the merged file."""
    label = subject if session is None else f"{subject} {session}"
    verb = "not written" if len(files_info) == 1 else "not merged"
    detail, reasons = mismatch_lines(files_info)
    for line in detail:
        print(line)
    plan, err = plan_amplifier(subject, files_info)
    if err:
        print(f"[STOP] {label}: {verb}.")
        print(f"  {err}")
        return False
    report_missing(subject, session, plan["missing"])
    if reasons:
        print(f"[STOP] {label}: {verb}.")
        for line in reasons:
            print(f"  {line}")
        return False
    if not usable(files_info[0]["amp_names"]):
        print(position_message(plan["numbers"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_keep, n_time = write_merged(
        files_info,
        out_path,
        plan["indices"],
        plan["numbers"],
        plan["regions"],
        plan["names"],
    )
    print(f"[WROTE] {out_path}")
    if len(files_info) == 1:
        source = recording_name(files_info[0])
        print(f"  single file, no concatenation; source {source}")
    print(f"  amplifier_channels={n_keep} samples={n_time} files={len(files_info)}")
    for start, end, region in REGIONS[subject]:
        print(f"  {region}: {start}-{end}")
    return True


def raw_directory(subject, session, root):
    if session is None:
        return root / subject
    return root / subject / session


def output_path(subject, root):
    return root / subject / f"{subject}.mat"


def session_output_path(subject, session, root):
    return root / subject / session / f"{subject}_{session}.mat"


def text_list(dataset):
    values = []
    for item in np.asarray(dataset).ravel():
        if isinstance(item, bytes):
            values.append(item.decode())
        else:
            values.append(str(item))
    return values


def layout_status(path, numbers, regions):
    """Return 'prepared', 'raw', or a reason the file cannot be used."""
    if not path.is_file():
        return "missing"
    if not h5py.is_hdf5(str(path)):
        return "raw"
    with h5py.File(path, "r") as h5:
        if "amplifier_data" not in h5:
            return f"{path.name} has no amplifier_data"
        if "channel_number" not in h5 or "brain_region" not in h5:
            return "raw"
        got_numbers = [int(x) for x in np.asarray(h5["channel_number"]).ravel()]
        got_regions = text_list(h5["brain_region"])
        shape = tuple(int(x) for x in h5["amplifier_data"].shape)
    if got_numbers == list(numbers) and got_regions == list(regions) and len(numbers) in shape:
        return "prepared"
    return (
        f"{path.name} already has channel_number and brain_region, "
        "but they do not match the word_boun channel map"
    )


def as_text(value):
    if isinstance(value, bytes):
        return value.decode().strip()
    if isinstance(value, str):
        return value.strip()
    arr = np.asarray(value).ravel()
    if arr.size == 0:
        return ""
    if arr.dtype.kind in {"U", "S"}:
        return "".join(str(x) for x in arr).strip()
    if np.issubdtype(arr.dtype, np.integer):
        return "".join(chr(int(c)) for c in arr if 0 < int(c) < 256).strip()
    return ""


def legacy_channel_names(channels):
    names = []
    for obj in np.asarray(channels).ravel():
        name = ""
        if isinstance(obj, np.void) and obj.dtype.names:
            for field in ("native_channel_name", "custom_channel_name"):
                if field in obj.dtype.names:
                    name = as_text(obj[field])
                    if name:
                        break
        else:
            for field in ("native_channel_name", "custom_channel_name"):
                if hasattr(obj, field):
                    name = as_text(getattr(obj, field))
                    if name:
                        break
        names.append(name)
    return names


def write_name_refs(h5, group_name, names):
    group = h5.create_group(group_name)
    ref_dtype = h5py.special_dtype(ref=h5py.Reference)
    refs = []
    for i, name in enumerate(names):
        ds = h5.create_dataset(
            f"_names/{group_name}/{i}",
            data=np.array([ord(c) for c in name], dtype=np.uint16),
        )
        refs.append(ds.ref)
    group.create_dataset(
        "native_channel_name",
        data=np.array(refs, dtype=ref_dtype).reshape(len(names), 1),
    )


def convert_legacy_mat(src, dest):
    """Copy a pre-v7.3 .mat into the HDF5 layout inspect_file reads."""
    try:
        from scipy.io import loadmat
    except ImportError as exc:
        raise RuntimeError(
            f"{src.name} is not an HDF5/v7.3 mat file, and scipy is not installed"
        ) from exc
    mat = loadmat(str(src), squeeze_me=True, struct_as_record=True)
    if "amplifier_data" not in mat:
        raise KeyError(f"{src.name} has no amplifier_data")
    amp = np.asarray(mat["amplifier_data"])
    if amp.ndim != 2:
        raise ValueError(f"{src.name}: amplifier_data shape {amp.shape} is not 2D")
    names = legacy_channel_names(mat["amplifier_channels"]) if "amplifier_channels" in mat else []
    if not names or len(names) not in amp.shape:
        names = []
    if dest.exists():
        dest.unlink()
    with h5py.File(dest, "w") as h5:
        h5.create_dataset("amplifier_data", data=amp)
        if names:
            write_name_refs(h5, "amplifier_channels", names)
        if "board_dig_in_data" in mat:
            dig = np.asarray(mat["board_dig_in_data"])
            if dig.ndim != 2:
                raise ValueError(f"{src.name}: board_dig_in_data shape {dig.shape} is not 2D")
            h5.create_dataset("board_dig_in_data", data=dig)
            if "board_dig_in_channels" in mat:
                dig_names = legacy_channel_names(mat["board_dig_in_channels"])
                if dig_names and len(dig_names) in dig.shape:
                    write_name_refs(h5, "board_dig_in_channels", dig_names)


def list_raw_mats(directory, out_path, other_names=False):
    """Raw inputs in directory. The merged output file is not an input.

    Chunks are named Temp_*.mat. A single-file subject may instead have one
    differently named .mat.
    """
    temps = sorted(p for p in directory.glob("Temp_*.mat") if p.is_file())
    if temps or not other_names:
        mats = temps
    else:
        mats = sorted(p for p in directory.glob("*.mat") if p.is_file())
    skipped = out_path.resolve() if out_path.exists() else None
    return [p for p in mats if skipped is None or p.resolve() != skipped]


def write_one(subject, src, out_path, session=None):
    """Convert one raw file if needed and write the merged layout."""
    converted = None
    read_path = src
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if not h5py.is_hdf5(str(src)):
            converted = out_path.with_name(out_path.name + ".legacy.h5")
            convert_legacy_mat(src, converted)
            read_path = converted
            print(f"  transformed {src.name} from MATLAB into HDF5")
        info = inspect_file(read_path)
        info["source_name"] = src.name
        return emit_merged(subject, session, [info], out_path)
    finally:
        if converted is not None and converted.exists():
            converted.unlink()


def place_single(subject, session, root):
    """Put one raw subject file at the merged-file path."""
    src_dir = raw_directory(subject, session, root)
    out_path = output_path(subject, root)
    numbers, regions = wanted(subject)
    print(f"\n{subject}")
    print("  one raw file: select channels and write the merged-file layout")
    mats = list_raw_mats(src_dir, out_path, other_names=True) if src_dir.is_dir() else []
    if len(mats) > 1:
        print(f"[STOP] {subject}: expected one raw .mat in {src_dir}, found {len(mats)}")
        for path in mats:
            print(f"  {path.name}")
        return False
    if not mats:
        if not src_dir.is_dir() and not out_path.is_file():
            print(f"[STOP] {subject}: raw folder not found: {src_dir}")
            return False
        status = layout_status(out_path, numbers, regions)
        if status == "prepared":
            print(f"[SKIP] {out_path} is already the merged file")
            return True
        if status == "raw":
            print(f"  raw file is already at {out_path}; rewriting the merged layout")
            return write_one(subject, out_path, out_path)
        print(f"[STOP] {subject}: no raw .mat in {src_dir}")
        if status != "missing":
            print(f"  {status}")
        return False

    src = mats[0]
    status = layout_status(src, numbers, regions)
    if status == "prepared":
        if src.resolve() == out_path.resolve():
            print(f"[SKIP] {out_path} is already the merged file")
            return True
        out_path.parent.mkdir(parents=True, exist_ok=True)
        holding = out_path.with_name(out_path.name + ".moving")
        if holding.exists():
            holding.unlink()
        shutil.move(str(src), str(holding))
        if out_path.exists():
            out_path.unlink()
        holding.replace(out_path)
        print(f"[MOVED] {src} -> {out_path}")
        return True
    if status != "raw":
        print(f"[STOP] {subject}: not written.")
        print(f"  {status}")
        return False
    return write_one(subject, src, out_path)


def merge_subject(subject, session, root):
    session_dir = raw_directory(subject, session, root)
    out_path = output_path(subject, root)
    print(f"\n{subject}")
    if not session_dir.is_dir():
        print(f"[STOP] {subject}: raw folder not found: {session_dir}")
        return False
    mats = list_raw_mats(session_dir, out_path)
    if not mats:
        print(f"[STOP] {subject}: no Temp_*.mat files in {session_dir}")
        return False
    try:
        files_info = [inspect_file(path) for path in mats]
    except Exception as exc:
        print(f"[STOP] {subject}: could not read chunks: {exc}")
        return False

    return emit_merged(subject, session, files_info, out_path)


def open_chunk(src, scratch, index):
    """Return (info, temp_path or None). Legacy mats are converted into scratch."""
    if h5py.is_hdf5(str(src)):
        info = inspect_file(src)
        info["source_name"] = src.name
        return info, None
    scratch.mkdir(parents=True, exist_ok=True)
    converted = scratch / f"{index:02d}_{src.stem}.h5"
    convert_legacy_mat(src, converted)
    print(f"  transformed {src.name} from MATLAB into HDF5")
    info = inspect_file(converted)
    info["source_name"] = src.name
    return info, converted


def file_stamp(path):
    """Return YYMMDDHHMMSS from a Temp file name, or None."""
    match = TEMP_STAMP.match(path.name.strip())
    if match is None:
        return None
    return match.group(1) + match.group(2)


def order_paths(paths):
    """Temp timestamps first, then any other .mat names."""
    stamped = []
    loose = []
    for path in paths:
        stamp = file_stamp(path)
        if stamp is None:
            print(
                f"  {path.name} has no Temp timestamp and is appended "
                "after the timed chunks"
            )
            loose.append(path)
        else:
            stamped.append((stamp, path.name, path))
    stamped.sort()
    loose.sort(key=lambda path: path.name)
    return [path for _stamp, _name, path in stamped] + loose


def mats_in_folder(directory):
    """Return .mat chunks in timestamp order, or None when the folder is absent.

    A chunk directly in the folder is included. So is a .mat one folder
    down, which is where a continuation file sometimes sits.
    """
    directory = Path(directory)
    if not directory.is_dir():
        return None
    found = []
    seen = set()

    def take(path):
        if not path.is_file():
            return
        name = path.name.strip()
        if not name.endswith(".mat") or name.endswith(".mat.partial"):
            return
        key = path.resolve()
        if key in seen:
            return
        seen.add(key)
        found.append(path)

    for path in directory.iterdir():
        if path.is_dir():
            for child in path.iterdir():
                take(child)
            continue
        take(path)
    return order_paths(found)


def merge_listed(subject, session, paths, out_path):
    """Merge one session from an explicit file list. One file is not concatenated."""
    label = subject if session is None else f"{subject} {session}"
    print(f"\n{label}")
    if len(paths) < 1:
        print(f"[STOP] {label}: no raw files listed")
        return False
    missing = [path for path in paths if not path.is_file()]
    if missing:
        print(f"[STOP] {label}: raw file not found: {missing[0]}")
        return False
    if len(paths) == 1:
        print("  one raw file: select channels and write the merged-file layout")
        try:
            return write_one(subject, paths[0], out_path, session=session)
        except Exception as exc:
            print(f"[STOP] {label}: could not read chunks: {exc}")
            return False

    scratch = out_path.parent / f".{out_path.stem}.scratch"
    temps = []
    try:
        files_info = []
        for index, src in enumerate(paths):
            info, temp = open_chunk(src, scratch, index)
            files_info.append(info)
            if temp is not None:
                temps.append(temp)
        return emit_merged(subject, session, files_info, out_path)
    except Exception as exc:
        print(f"[STOP] {label}: could not read chunks: {exc}")
        return False
    finally:
        for temp in temps:
            if temp.exists():
                temp.unlink()
        if scratch.exists():
            try:
                scratch.rmdir()
            except OSError:
                pass


def merge_v2(root=ROOT):
    ok = True
    for subject, session in SUBJECTS:
        if subject in SINGLE_FILE_SUBJECTS:
            done = place_single(subject, session, root)
        else:
            done = merge_subject(subject, session, root)
        if not done:
            ok = False
    return ok


# One array task per session in merge_early_sub004_006.sbatch.
EARLY_MERGE_JOBS = len(EARLY_SESSIONS)
USAGE = (
    "usage: python merge_subject_mats.py [all|v2|early [JOB N_JOBS]|sub013]"
)


def early_slice(job, n_jobs, sessions=None):
    """Return the sessions for one array task. JOB is 1-based."""
    sessions = list(EARLY_SESSIONS if sessions is None else sessions)
    n = len(sessions)
    if n_jobs < 1 or n_jobs > n or job < 1 or job > n_jobs:
        raise SystemExit(f"JOB must be from 1 to N_JOBS, and N_JOBS from 1 to {n}")
    start = (job - 1) * n // n_jobs
    stop = job * n // n_jobs
    return sessions[start:stop]


def early_output_ready(path, source_names, subject):
    """True when this session file already came from these raw names.

    A killed job leaves the previous session in place and a .mat.partial
    for the one it was writing. The finished file is not written again.
    """
    if not path.is_file() or not h5py.is_hdf5(str(path)):
        return False
    try:
        with h5py.File(path, "r") as h5:
            if "amplifier_data" not in h5 or "source_files" not in h5:
                return False
            if "channel_number" not in h5 or "brain_region" not in h5:
                return False
            sources = text_list(h5["source_files"])
            numbers = [int(x) for x in np.asarray(h5["channel_number"]).ravel()]
            regions = text_list(h5["brain_region"])
            shape = tuple(int(x) for x in h5["amplifier_data"].shape)
    except Exception:
        return False
    if sources != list(source_names):
        return False
    if len(numbers) != len(regions) or len(set(numbers)) != len(numbers):
        return False
    if len(numbers) not in shape:
        return False
    by_number = dict(zip(numbers, regions))
    wanted_numbers, wanted_regions = wanted(subject)
    return all(
        by_number.get(number) == region
        for number, region in zip(wanted_numbers, wanted_regions)
    )


def merge_sub013(root=ROOT, raw_dir=SUB013_RAW):
    """Merge every .mat under the sub-013 raw folder into one file."""
    print(
        "Merging sub-013. Each [SIZE] line is the array that will be written.",
        flush=True,
    )
    paths = mats_in_folder(raw_dir)
    if paths is None:
        print(f"[STOP] sub-013: raw folder not found: {raw_dir}", flush=True)
        return False
    if not paths:
        print(f"[STOP] sub-013: no .mat files in {raw_dir}", flush=True)
        return False
    for path in paths:
        print(f"  {path}", flush=True)
    out_path = output_path("sub-013", root)
    names = [path.name for path in paths]
    if early_output_ready(out_path, names, "sub-013"):
        print(f"[SKIP] {out_path} is already the merged file", flush=True)
        return True
    return merge_listed("sub-013", None, paths, out_path)


def merge_early(root=ROOT, sessions=None, job=None, n_jobs=None):
    chosen = list(EARLY_SESSIONS if sessions is None else sessions)
    if job is None:
        print(
            "Merging sub-004, sub-005, and sub-006. "
            "Each [SIZE] line is the array that will be written.",
            flush=True,
        )
    else:
        print(f"[JOB] {job}/{n_jobs} sessions={len(chosen)}", flush=True)
        for subject, session, _paths in chosen:
            print(f"  {subject} {session}", flush=True)
    ok = True
    for subject, session, paths in chosen:
        out_path = session_output_path(subject, session, root)
        names = [path.name for path in paths]
        if early_output_ready(out_path, names, subject):
            print(f"[SKIP] {out_path} is already the merged file", flush=True)
            continue
        if not merge_listed(subject, session, paths, out_path):
            ok = False
    return ok


def parse_args(argv):
    """Return (which, job or None, n_jobs or None)."""
    if len(argv) == 1:
        return "all", None, None
    if len(argv) == 2 and argv[1] in {"all", "v2", "early", "sub013", "sub-013"}:
        which = "sub013" if argv[1] in {"sub013", "sub-013"} else argv[1]
        return which, None, None
    if len(argv) == 4 and argv[1] == "early":
        try:
            job = int(argv[2])
            n_jobs = int(argv[3])
        except ValueError:
            raise SystemExit(USAGE) from None
        early_slice(job, n_jobs)
        return "early", job, n_jobs
    raise SystemExit(USAGE)


def main(argv=None):
    if argv is None:
        argv = sys.argv
    which, job, n_jobs = parse_args(argv)
    ok = True
    if which in {"all", "v2"}:
        ok = merge_v2() and ok
    if which in {"all", "early"}:
        if job is None:
            ok = merge_early() and ok
        else:
            ok = merge_early(sessions=early_slice(job, n_jobs), job=job, n_jobs=n_jobs) and ok
    if which == "sub013":
        ok = merge_sub013() and ok
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
