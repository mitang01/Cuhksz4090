#!/bin/bash
#SBATCH --job-name=trf_v5
#SBATCH --partition=gpu3node
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --chdir=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit
#SBATCH --output=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/%x_%j.out
#SBATCH --error=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/%x_%j.err

set -euo pipefail
export TRF_HOME="$PWD" V5_OUT="$PWD/results_v5"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$V5_OUT/.mpl" XDG_CACHE_HOME="$V5_OUT/.cache"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
export PATH="/share/home/mitan/.conda/envs/data-proc/bin:$PATH"
python=/share/home/mitan/.conda/envs/data-proc/bin/python
echo RUNNING > "$V5_OUT/report.status"
"$python" trf_v5/analysis.py
"$python" trf_v5/figures.py
echo COMPLETE > "$V5_OUT/report.status"
echo "COMPLETE V5"
