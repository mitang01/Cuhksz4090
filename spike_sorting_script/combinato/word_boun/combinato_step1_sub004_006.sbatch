#!/bin/bash
# sub-004, sub-005, and sub-006. 12 sessions, 64 channels each, 768 channels.
# 96 jobs, 8 channels each. At most 8 jobs run at once:
# 8 x 8 CPUs = 64 CPUs and 8 x 8 GB = 64 GB.
# Merge first, from this directory. It is one process, not an array.
# The log prints [SIZE] before each write: that is the real array size,
# about the same size as the raw session, not a full hour per file.
#   python merge_subject_mats.py early
# Then:
#   mkdir -p /share/home/mitan/combinato_result/word_boun/logs
#   cd /share/home/mitan/Cuhksz4090/spike_sorting_script/combinato/word_boun
#   sbatch combinato_step1_sub004_006.sbatch
#SBATCH --job-name=word-boun-004-006
#SBATCH --array=1-96%8
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --partition=gpu3node
#SBATCH --nodelist=gpu05
#SBATCH --time=08:00:00
#SBATCH --output=/share/home/mitan/combinato_result/word_boun/logs/%A_%a.out
#SBATCH --error=/share/home/mitan/combinato_result/word_boun/logs/%A_%a.err

set -euo pipefail

eval "$(conda shell.bash hook)"
conda activate data-proc

cd "${SLURM_SUBMIT_DIR}"
python combinato_step1.py "${SLURM_ARRAY_TASK_ID}" 96 early
