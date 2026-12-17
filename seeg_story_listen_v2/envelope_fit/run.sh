#!/bin/bash
# Shared body for the numbered Slurm jobs. Submit the numbered files only.
set -euo pipefail
cd /share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate data-proc

env_path=/share/home/mitan/.conda/envs/data-proc
export PATH="$env_path/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/results_v2/cache/mpl"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
python="$env_path/bin/python"
out=results_v2
mkdir -p "$MPLCONFIGDIR"
"$python" -c 'import sys; print(sys.executable,sys.version)'
need_stage() {
    if [[ ! -f "$out/$1.status" ]] || ! grep -qx COMPLETE "$out/$1.status"; then
        echo "The $1 job must finish successfully first." >&2
        exit 1
    fi
}
stage="$1"
case "$stage" in
  audit)
    echo RUNNING > "$out/audit.status"
    echo PENDING > "$out/neural.status"
    "$python" design.py
    "$python" preprocess.py audit
    "$python" coverage_plot.py
    ;;
  neural)
    need_stage audit
    echo RUNNING > "$out/neural.status"
    "$python" preprocess.py neural
    "$python" coverage_plot.py
    "$python" encoding.py
    "$python" figures.py
    ;;
  extract)
    need_stage audit
    echo RUNNING > "$out/extract.status"
    echo PENDING > "$out/probe.status"
    "$python" speech.py extract
    ;;
  probe)
    need_stage neural
    need_stage extract
    echo RUNNING > "$out/probe.status"
    "$python" speech.py probe
    "$python" figures.py --models
    ;;
  recovery)
    need_stage neural
    echo RUNNING > "$out/recovery.status"
    "$python" recovery.py
    ;;
  redraw)
    need_stage neural
    echo RUNNING > "$out/redraw.status"
    "$python" coverage_plot.py
    "$python" figures.py
    ;;
  *) echo "Unknown job $stage" >&2; exit 2 ;;
esac
echo COMPLETE > "$out/$stage.status"
echo "COMPLETE $stage"
