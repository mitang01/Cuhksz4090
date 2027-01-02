#!/bin/bash
#SBATCH --job-name=bs_03_neural
#SBATCH --partition=gpu3node
#SBATCH --nodelist=gpu05
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --array=0-17%3
#SBATCH --chdir=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2
#SBATCH --output=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/%x_%A_%a.out
#SBATCH --error=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/%x_%A_%a.err

set -eo pipefail
cd /share/home/mitan/Cuhksz4090/seeg_story_listen_v2
if command -v conda >/dev/null 2>&1; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
else
    for init in "$HOME"/{miniconda3,anaconda3,miniforge3}/etc/profile.d/conda.sh /opt/conda/etc/profile.d/conda.sh; do
        if [[ -r "$init" ]]; then source "$init"; break; fi
    done
fi
if command -v conda >/dev/null 2>&1; then
    conda activate data-proc
else
    echo "Conda shell hook unavailable. Using data-proc directly."
fi
export PATH="/share/home/mitan/.conda/envs/data-proc/bin:$PATH"
test -x /share/home/mitan/.conda/envs/data-proc/bin/python
set -u
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export BS_OUT="$PWD/boundary_results"
export MPLCONFIGDIR="$BS_OUT/cache/mpl" XDG_CACHE_HOME="$BS_OUT/cache"
mkdir -p "$MPLCONFIGDIR"
python -c 'import sys; print(sys.executable,sys.version)'
python bs_neural.py
echo "COMPLETE bs_03_neural"
