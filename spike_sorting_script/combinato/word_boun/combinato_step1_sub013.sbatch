#!/bin/bash
# sub-013 only. 64 kept channels, 8 jobs of 8 channels.
# At most 8 jobs run at once:
# 8 x 8 CPUs = 64 CPUs and 8 x 8 GB = 64 GB.
# Merge first, from this directory:
#   sbatch merge_sub013.sbatch
# Then:
#   mkdir -p /share/home/mitan/combinato_result/word_boun/logs
#   cd /share/home/mitan/Cuhksz4090/spike_sorting_script/combinato/word_boun
#   sbatch combinato_step1_sub013.sbatch
#SBATCH --job-name=word-boun-step1-013
#SBATCH --array=1-8%8
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --partition=gpu3node
#SBATCH --nodelist=gpu05
#SBATCH --time=08:00:00
#SBATCH --output=/share/home/mitan/combinato_result/word_boun/logs/sub013_%A_%a.out
#SBATCH --error=/share/home/mitan/combinato_result/word_boun/logs/sub013_%A_%a.err

set -euo pipefail

eval "$(conda shell.bash hook)"
conda activate data-proc

cd "${SLURM_SUBMIT_DIR}"
python combinato_step1.py "${SLURM_ARRAY_TASK_ID}" 8 sub013
