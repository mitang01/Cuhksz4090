#!/bin/bash
# Merge sub-013 only. One task, 1 CPU and 8 GB.
# A finished merged file is skipped, so submit again after a crash.
#
#   mkdir -p /share/home/mitan/combinato_result/word_boun/logs
#   cd /share/home/mitan/Cuhksz4090/spike_sorting_script/combinato/word_boun
#   sbatch merge_sub013.sbatch
#
# Raw chunks are every .mat under:
#   /share/workspace3/ieeg/micro/gzw/1123/Temp_261123_160534
# The merged file is:
#   /share/workspace3/ieeg/micro/word_boun_perce_v2/sub-013/sub-013.mat
#
# The log prints [SIZE] before the write. That is the real array size.
#SBATCH --job-name=word-boun-merge-013
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --partition=gpu3node
#SBATCH --nodelist=gpu05
#SBATCH --time=04:00:00
#SBATCH --output=/share/home/mitan/combinato_result/word_boun/logs/merge_sub013_%j.out
#SBATCH --error=/share/home/mitan/combinato_result/word_boun/logs/merge_sub013_%j.err

set -euo pipefail

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

eval "$(conda shell.bash hook)"
conda activate data-proc

cd "${SLURM_SUBMIT_DIR}"
python merge_subject_mats.py sub013
