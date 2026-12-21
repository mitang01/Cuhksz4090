#!/bin/bash
#SBATCH --job-name=story_bands
#SBATCH --partition=gpu3node
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-4%2
#SBATCH --chdir=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/speech-envelope-encoding_all-freq
#SBATCH --output=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/%x_%A_%a.out
#SBATCH --error=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/%x_%A_%a.err

set -euo pipefail
bands=(delta theta alpha beta gamma)
index="${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm array}"
[[ "$index" =~ ^[0-4]$ ]] || exit 2
export STORY_BAND="${bands[$index]}"
export PATH="/share/home/mitan/.conda/envs/data-proc/bin:$PATH"
python=/share/home/mitan/.conda/envs/data-proc/bin/python
export STORY_INPUT=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit
export STORY_OUTPUT="${STORY_OUTPUT:-$STORY_INPUT/results_all_freq}"
export STORY_SCORES="$STORY_INPUT"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$STORY_OUTPUT/$STORY_BAND/.mpl"
export XDG_CACHE_HOME="$STORY_OUTPUT/$STORY_BAND/.cache"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
printf 'Array task %s | %s | %s\n' "$index" "$STORY_BAND" "$PWD"
exec "$python" -m src.pipeline "${1:-all}"
