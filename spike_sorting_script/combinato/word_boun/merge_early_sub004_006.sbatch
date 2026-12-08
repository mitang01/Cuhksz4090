#!/bin/bash
# Merge sub-004, sub-005, and sub-006 one session at a time.
# 12 tasks, and only one runs at once: 1 CPU and 8 GB.
# A failed task does not stop the others. A session that already
# finished is skipped, so submit the array again after a crash.
#
#   mkdir -p /share/home/mitan/combinato_result/word_boun/logs
#   cd /share/home/mitan/Cuhksz4090/spike_sorting_script/combinato/word_boun
#   sbatch merge_early_sub004_006.sbatch
#
# Tasks, in order:
#   1 sub-004 ses-01    2 sub-004 ses-02    3 sub-004 ses-03
#   4 sub-005 ses-01    5 sub-005 ses-02    6 sub-005 ses-03
#   7 sub-005 ses-04    8 sub-005 ses-05    9 sub-005 ses-06
#  10 sub-006 ses-01   11 sub-006 ses-02   12 sub-006 ses-03
# Rerun one session, for example sub-005 ses-01:
#   sbatch --array=4 merge_early_sub004_006.sbatch
#
# The log prints [SIZE] before each write. That is the real array size.
#SBATCH --job-name=word-boun-merge
#SBATCH --array=1-12%1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --partition=gpu3node
#SBATCH --nodelist=gpu05
#SBATCH --time=04:00:00
#SBATCH --output=/share/home/mitan/combinato_result/word_boun/logs/merge_%A_%a.out
#SBATCH --error=/share/home/mitan/combinato_result/word_boun/logs/merge_%A_%a.err

set -euo pipefail

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

eval "$(conda shell.bash hook)"
conda activate data-proc

cd "${SLURM_SUBMIT_DIR}"
python merge_subject_mats.py early "${SLURM_ARRAY_TASK_ID}" 12
