#!/usr/bin/env python3
"""Apply the reviewed DC05 block selections to existing nk_story.h5 exports.

Run with Python 3.8+, numpy and h5py. The default run checks all 18 subjects.
Only the six reviewed subjects can be modified. Each replacement is staged
beside its source and verified before publication. Re-running checks the
archived original detections instead of renumbering a second time.
"""

import argparse
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile

import h5py
import numpy as np


BASE = Path("/share/workspace3/ieeg/seeg/story_listen_v2")
REVIEW_ROOT = Path.home() / "story_listen_v2_review"
SUBJECTS = "sub001 sub002 sub004 sub005 sub007 sub008 sub009 sub010 sub011 sub012 sub013 sub014 sub017 sub018 sub019 sub020 sub021 sub023".split()
PROTOCOL = 14
SEGMENT = "recording_001/segment_001"

# Original detection count and one-based IDs to retain, in presentation order.
SELECTIONS = {
    "sub004": (18, list(range(2, 16))),
    "sub005": (18, list(range(1, 7)) + list(range(11, 19))),
    "sub009": (15, list(range(2, 16))),
    "sub011": (12, list(range(1, 13))),
    "sub012": (18, list(range(5, 19))),
    "sub017": (15, list(range(1, 15))),
}

# Reviewed story number, boundary and time in seconds from segment start.
ANCHORS = {
    "sub004": [(1, "onset", 120.1610), (14, "offset", 2471.5415)],
    "sub005": [(7, "onset", 1775.2055), (14, "offset", 3018.7610)],
    "sub009": [(1, "onset", 214.6690)],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def segments(h):
    return [h[rec][seg] for rec in h if rec.startswith("recording_")
            for seg in h[rec] if seg.startswith("segment_")]


def validate_rows(rows, seg):
    hz = float(seg.attrs["sampling_rate_hz"])
    require(np.isfinite(hz) and hz > 0, "Invalid sampling rate")
    require(np.array_equal(rows["block"], np.arange(1, len(rows) + 1)),
            "Unexpected block numbering")
    starts, stops = rows["onset_sample"], rows["offset_sample"]
    require(np.all((0 <= starts) & (starts < stops) & (stops <= len(seg["words"]))),
            "Missing or out-of-bounds story boundary")
    require(np.all(stops[:-1] <= starts[1:]), "Overlapping or unordered blocks")
    for field in ("onset", "offset"):
        samples = rows[field + "_sample"]
        require(np.allclose(rows[field + "_s"], samples / hz, rtol=0, atol=1e-9),
                f"{field} seconds disagree with sample indices")


def corrected_rows(h, subject):
    parts = segments(h)
    require(len(parts) == 1 and parts[0].name == "/" + SEGMENT,
            "The manual selections require recording_001/segment_001 only")
    seg = parts[0]
    source = (h["trigger_review/original_story_blocks"] if "trigger_review" in h
              else seg["story_blocks"])
    original = source[:]
    count, ids = SELECTIONS[subject]
    require(len(original) == count and np.array_equal(original["block"], np.arange(1, count + 1)),
            f"Expected the reviewed {count} original detections numbered 1 through {count}")
    rows = original[np.asarray(ids) - 1]
    rows["block"] = np.arange(1, len(rows) + 1)
    hz = float(seg.attrs["sampling_rate_hz"])
    for number, field, seconds in ANCHORS.get(subject, []):
        sample = round(seconds * hz)
        require(abs(seconds * hz - sample) < 1e-6, "Boundary falls between samples")
        require(rows[field + "_sample"][number - 1] == sample,
                f"Story {number} {field} does not match the reviewed {seconds:.4f} s. "
                "Check that this is the original reviewed export.")
    validate_rows(rows, seg)
    return rows


def verify(h, subject, expected_rows=None):
    require(h.attrs["subject"] == subject, "Subject identifier mismatch")
    expected = 12 if subject == "sub011" else PROTOCOL
    total = 0
    for seg in segments(h):
        rows = seg["story_blocks"][:]
        validate_rows(rows, seg)
        total += len(rows)
        require(seg.attrs["trigger_status"] == "ok", f"Check {seg.name} trigger status")
    require(total == expected == h.attrs["story_blocks"] == h.attrs["expected_story_blocks"],
            f"Found {total} rows, expected {expected}. Check block counts and metadata.")
    require(bool(h.attrs["trigger_qc_pass"]), "Trigger QC flag is false")
    if expected_rows is not None:
        require(np.array_equal(h[SEGMENT + "/story_blocks"][:], expected_rows),
                "Stored rows differ from the reviewed selection")
        require(np.array_equal(h["trigger_review/kept_detection_ids"][:], SELECTIONS[subject][1]),
                "Original detection IDs differ from the reviewed selection")
        require(h.attrs["protocol_story_blocks"] == PROTOCOL, "Wrong protocol count")
        if subject == "sub011":
            require(np.array_equal(h.attrs["missing_story_blocks"], [13, 14]),
                    "Missing stories must be 13 and 14")


def update_copy(h, subject, rows):
    seg = h[SEGMENT]
    archive = h.create_group("trigger_review")
    for key in ("story_blocks", "expected_story_blocks", "trigger_qc_pass"):
        archive.attrs[key] = h.attrs[key]
    archive.attrs["trigger_status"] = seg.attrs["trigger_status"]
    archive.create_dataset("kept_detection_ids", data=SELECTIONS[subject][1], dtype="i4")
    h.move(SEGMENT + "/story_blocks", "trigger_review/original_story_blocks")
    seg.create_dataset("story_blocks", data=rows)
    seg.attrs["trigger_status"] = "ok"
    h.attrs["protocol_story_blocks"] = PROTOCOL
    h.attrs["expected_story_blocks"] = len(rows)
    h.attrs["story_blocks"] = len(rows)
    h.attrs["trigger_qc_pass"] = True
    if subject == "sub011":
        h.attrs["missing_story_blocks"] = np.array([13, 14], dtype="i4")


def verify_waveform(original, staged):
    a = original[SEGMENT + "/words"]
    b = staged[SEGMENT + "/words"]
    require(a.shape == b.shape and a.dtype == b.dtype, "Waveform layout changed")
    for start in range(0, len(a), 16384):
        window = slice(start, start + 16384)
        require(np.array_equal(a[window], b[window]), f"EEG mismatch near sample {start}")


def correct_file(path, subject, dry_run):
    path = path.resolve(strict=True)
    before = path.stat()
    with h5py.File(path, "r") as h:
        require(h.attrs["subject"] == subject, "Subject identifier mismatch")
        if subject not in SELECTIONS:
            verify(h, subject)
            return "checked 14 blocks"
        rows = corrected_rows(h, subject)
        if "trigger_review" in h:
            verify(h, subject, rows)
            return f"already corrected, verified {len(rows)} blocks"

    summary = (f"{SELECTIONS[subject][0]} -> {len(rows)} blocks, "
               f"{rows['onset_s'][0]:.4f} to {rows['offset_s'][-1]:.4f} s")
    if dry_run:
        return "planned " + summary

    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".nk_review_", delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        shutil.copyfile(path, staged)
        with h5py.File(staged, "r+") as h:
            update_copy(h, subject, rows)
        with h5py.File(path, "r") as original, h5py.File(staged, "r") as result:
            verify(result, subject, rows)
            require(result["trigger_review/original_story_blocks"][:].tobytes()
                    == original[SEGMENT + "/story_blocks"][:].tobytes(),
                    "Original detections were not preserved")
            verify_waveform(original, result)
        staged.chmod(stat.S_IMODE(before.st_mode))
        after = path.stat()
        require(os.path.samestat(before, after) and before.st_mtime_ns == after.st_mtime_ns,
                "Source file changed during correction")
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)
    return "corrected and verified " + summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--review-root", "--output-root", type=Path, default=REVIEW_ROOT)
    parser.add_argument("--subjects", nargs="+", choices=SUBJECTS, default=SUBJECTS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    failures = []
    for subject in args.subjects:
        try:
            paths = []
            for root in (args.base, args.review_root):
                path = root / subject / "nk_story.h5"
                if path.is_file() and path.resolve() not in paths:
                    paths.append(path.resolve())
            if not paths:
                raise FileNotFoundError(f"No nk_story.h5 under {args.base} or {args.review_root}")
            for path in paths:
                print(f"{subject}  {path}", flush=True)
                print("  " + correct_file(path, subject, args.dry_run), flush=True)
        except (OSError, KeyError, ValueError, RuntimeError, TypeError, IndexError) as exc:
            failures.append(subject)
            print(f"{subject}  CHECK  {exc}", file=sys.stderr, flush=True)
    if failures:
        print("Needs review: " + ", ".join(failures), file=sys.stderr)
        return 1
    print(f"All {len(args.subjects)} selected subjects passed "
          + ("the dry run." if args.dry_run else "verification."))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
