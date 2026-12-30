#!/usr/bin/env python3
"""Extract and sort each kept microwire with Combinato's own commands.

Reads the merged subject files written by merge_subject_mats.py.
For every kept channel it runs:

  css-extract
  css-mask-artifacts
  css-simple-clustering
  css-plot-sorted --label sort_pos_simple

The overview plot for that channel is written to:

  /share/home/mitan/combinato_result/word_boun/sub-009/A-001/overview/

This is the default positive-spike pass. The folder name sort_pos_simple
is the label Combinato stores.

There are 304 kept channels for sub-007 through sub-012. Those channels
are split into 38 jobs with 8 channels each:

  python combinato_step1.py 1 38
  python combinato_step1.py 2 38

sub-004, sub-005, and sub-006 add 12 sessions and 768 kept channels.
Pass early so those sessions are sorted, and sub-007 through sub-012
are left as they are:

  python combinato_step1.py 1 96 early

Each early session has its own result folder, for example:

  /share/home/mitan/combinato_result/word_boun/sub-004/ses-01/A-000/overview/
  /share/home/mitan/combinato_result/word_boun/sub-005/ses-06/A-065/overview/

sub-013 has 64 kept channels. Pass sub013 so only that subject is
sorted:

  python combinato_step1.py 1 8 sub013

The overview plot for that subject is written to:

  /share/home/mitan/combinato_result/word_boun/sub-013/A-001/overview/

Rows with a blank brain_region are stored in the merged file and are not
sorted. Removing a vanished channel such as A-008 leaves that session
with 127 amplifier channels. The microwires in REGIONS are unchanged,
so this array still sorts 8 microwires per job.

JOB is 1-based. Each job writes its own channel folders, so different
jobs can run at the same time. Results stay under combinato_result/word_boun.
The early array is 96 jobs of 8 channels. combinato_step1_sub004_006.sbatch
submits that array with the same 8 CPUs, 8 GB, gpu3node, gpu05, and
8-hour limit as combinato_step1.sbatch. combinato_step1_sub013.sbatch
sorts the 64 sub-013 channels in 8 jobs of 8.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

from merge_subject_mats import (
    EARLY_SESSIONS,
    REGIONS,
    output_path,
    session_output_path,
    visit_channel,
    wanted,
)

DATA_ROOT = Path("/share/workspace3/ieeg/micro/word_boun_perce_v2")
RESULT_ROOT = Path("/share/home/mitan/combinato_result/word_boun")
SUBJECTS = ["sub-007", "sub-008", "sub-009", "sub-010", "sub-011", "sub-012"]
SR = 30000.0
# Intan ADC counts to microvolts. The merged files are still raw integers.
SCALE_TO_UV = np.float32(0.195)
# 64+64+48+32+32+64 kept channels. 8 channels in each of 38 jobs.
EXPECTED_CHANNELS = 304
N_JOBS = 38
# 64 channels in each of 3 + 6 + 3 sessions. 8 channels in each of 96 jobs.
EARLY_CHANNELS = sum(len(wanted(subject)[0]) for subject, _session, _paths in EARLY_SESSIONS)
EARLY_JOBS = 96
# 64 kept channels. 8 channels in each of 8 jobs.
SUB013_CHANNELS = 64
SUB013_JOBS = 8
COMMANDS = (
    "css-extract",
    "css-mask-artifacts",
    "css-simple-clustering",
    "css-plot-sorted",
)

ENV = os.environ.copy()
ENV["MPLBACKEND"] = "Agg"
ENV["OMP_NUM_THREADS"] = "1"
ENV["MKL_NUM_THREADS"] = "1"
ENV["OPENBLAS_NUM_THREADS"] = "1"
ENV["NUMEXPR_NUM_THREADS"] = "1"


def run(cmd, cwd):
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), env=ENV, check=True)


def time_axis(shape, n_channels):
    if shape[0] == n_channels:
        return 1
    if shape[1] == n_channels:
        return 0
    raise ValueError(f"channel count {n_channels} does not match shape {shape}")


def write_continuous(merged, index, axis, out_path):
    """One channel as HDF5 /data plus /sr, which css-extract --h5 reads.

    The channel is read in whole HDF5 chunks. A 200k-sample slice of a
    MATLAB v7.3 file would decompress that channel's entire chunk on
    every slice.
    """
    with h5py.File(merged, "r", rdcc_nbytes=1 << 20, rdcc_nslots=521) as src, h5py.File(
        out_path, "w"
    ) as out:
        amp = src["amplifier_data"]
        n = int(amp.shape[axis])
        scale = SCALE_TO_UV if np.issubdtype(amp.dtype, np.integer) else np.float32(1)
        out.create_dataset("sr", data=np.array([SR], dtype=np.float64))
        data = out.create_dataset("data", shape=(n,), dtype=np.float32)

        def store(pos, piece):
            values = np.asarray(piece, dtype=np.float32).reshape(-1) * scale
            data[pos:pos + values.size] = values

        visit_channel(amp, axis, index, store)


def channel_list(merged):
    with h5py.File(merged, "r") as f:
        if "channel_number" not in f or "amplifier_data" not in f:
            raise KeyError("merged file needs amplifier_data and channel_number")
        numbers = [int(x) for x in f["channel_number"][:]]
        if "brain_region" in f:
            regions = []
            for item in f["brain_region"][:]:
                if isinstance(item, bytes):
                    regions.append(item.decode())
                else:
                    regions.append(str(item))
        else:
            regions = [""] * len(numbers)
        axis = time_axis(tuple(int(x) for x in f["amplifier_data"].shape), len(numbers))
    return numbers, regions, axis


def sort_channel(subject, number, region, merged, axis, index, result_root, run_cmd=run):
    name = f"A-{number:03d}"
    subject_dir = result_root / subject
    ch_dir = subject_dir / name
    data_h5 = ch_dir / f"data_{name}.h5"
    overview = ch_dir / "overview"
    subject_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{subject} {name} {region}")
    if overview.is_dir() and any(overview.glob("*.png")):
        print(f"[SKIP] {next(overview.glob('*.png'))}")
        return True

    if not data_h5.is_file():
        continuous_dir = subject_dir / "continuous"
        continuous_dir.mkdir(parents=True, exist_ok=True)
        continuous = continuous_dir / f"{name}.h5"
        write_continuous(merged, index, axis, continuous)
        run_cmd(
            ["css-extract", "--h5", "--files", str(continuous), "--destination", str(subject_dir)],
            subject_dir,
        )
        continuous.unlink()
    if not data_h5.is_file():
        print(f"[STOP] {subject} {name}: css-extract did not write {data_h5}")
        return False

    run_cmd(["css-mask-artifacts", "--datafile", str(data_h5)], ch_dir)
    run_cmd(["css-simple-clustering", "--datafile", str(data_h5)], ch_dir)
    run_cmd(
        ["css-plot-sorted", "--datafile", str(data_h5), "--label", "sort_pos_simple"],
        ch_dir,
    )
    plots = sorted(overview.glob("*.png")) if overview.is_dir() else []
    if not plots:
        print(f"[WARN] {subject} {name}: no overview plot was written")
        return False
    print(f"[PLOT] {plots[0]}")
    return True


def recordings_for(cohort, data_root):
    """Return (result_key, merged_path) in job order."""
    if cohort == "v2":
        return [
            (subject, data_root / subject / f"{subject}.mat")
            for subject in SUBJECTS
        ]
    if cohort == "early":
        return [
            (f"{subject}/{session}", session_output_path(subject, session, data_root))
            for subject, session, _paths in EARLY_SESSIONS
        ]
    if cohort == "sub013":
        return [("sub-013", output_path("sub-013", data_root))]
    raise SystemExit("cohort must be v2, early, or sub013")


def is_microwire(result_key, region):
    subject = result_key.split("/")[0]
    if not region or subject not in REGIONS:
        return False
    return any(region == name for _start, _end, name in REGIONS[subject])


def collect_tasks(data_root=DATA_ROOT, cohort="v2"):
    tasks = []
    for key, merged in recordings_for(cohort, data_root):
        if not merged.is_file():
            print(f"[STOP] {key}: merged file not found: {merged}")
            continue
        try:
            numbers, regions, axis = channel_list(merged)
        except Exception as exc:
            print(f"[STOP] {key}: {exc}")
            continue
        for index, (number, region) in enumerate(zip(numbers, regions)):
            if not is_microwire(key, region):
                continue
            tasks.append((key, number, region, merged, axis, index))
    return tasks


def parse_job(argv):
    """Return (job, n_jobs, cohort). No arguments sorts every v2 channel in one job."""
    usage = "usage: python combinato_step1.py [JOB N_JOBS [v2|early|sub013]]"
    if len(argv) == 1:
        return 1, 1, "v2"
    if len(argv) not in (3, 4):
        raise SystemExit(usage)
    job = int(argv[1])
    n_jobs = int(argv[2])
    cohort = argv[3] if len(argv) == 4 else "v2"
    if cohort not in {"v2", "early", "sub013"}:
        raise SystemExit(usage)
    if n_jobs < 1 or job < 1 or job > n_jobs:
        raise SystemExit("JOB must be from 1 to N_JOBS")
    return job, n_jobs, cohort


def slice_tasks(tasks, job, n_jobs):
    n = len(tasks)
    start = (job - 1) * n // n_jobs
    stop = job * n // n_jobs
    return tasks[start:stop]


def main(argv=None, data_root=DATA_ROOT, result_root=RESULT_ROOT, run_cmd=run):
    if argv is None:
        argv = sys.argv
    job, n_jobs, cohort = parse_job(argv)
    tasks = collect_tasks(data_root, cohort)
    expected = {
        "v2": (N_JOBS, EXPECTED_CHANNELS),
        "early": (EARLY_JOBS, EARLY_CHANNELS),
        "sub013": (SUB013_JOBS, SUB013_CHANNELS),
    }
    jobs_expected, channels_expected = expected[cohort]
    if n_jobs == jobs_expected and len(tasks) != channels_expected:
        print(
            f"[WARN] expected {channels_expected} channels for {n_jobs} jobs, "
            f"found {len(tasks)}"
        )
    chosen = slice_tasks(tasks, job, n_jobs)
    print(f"[JOB] {job}/{n_jobs} channels={len(chosen)} of {len(tasks)}")
    if not chosen:
        if not tasks:
            raise SystemExit(1)
        return
    if run_cmd is run:
        missing = [cmd for cmd in COMMANDS if shutil.which(cmd) is None]
        if missing:
            raise SystemExit("Combinato command not on PATH: " + ", ".join(missing))
    result_root.mkdir(parents=True, exist_ok=True)
    print(f"[DIR] {result_root}")
    ok = True
    for subject, number, region, merged, axis, index in chosen:
        if not sort_channel(subject, number, region, merged, axis, index, result_root, run_cmd):
            ok = False
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
