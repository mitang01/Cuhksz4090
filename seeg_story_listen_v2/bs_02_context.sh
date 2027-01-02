#!/bin/bash
#SBATCH --job-name=bs_02_context
#SBATCH --partition=gpu3node
#SBATCH --nodelist=gpu05
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:1
#SBATCH --chdir=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2
#SBATCH --output=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/%x_%j.out
#SBATCH --error=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/%x_%j.err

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
# If automatic discovery reports more than one matching local checkpoint, specify it here.
# export CHINESE_GPT2=/share/home/mitan/models/gpt2-chinese-cluecorpussmall
python bs_context.py
echo "COMPLETE bs_02_context"
