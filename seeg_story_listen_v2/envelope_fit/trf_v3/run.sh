#!/bin/bash
# Called by the three Slurm wrappers. No pip, activation, or terminal job is needed.
set -euo pipefail
export TRF_HOME="$PWD"
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/results_v3/.mpl"
export XDG_CACHE_HOME="$PWD/results_v3/.cache"
export PATH="/share/home/mitan/.conda/envs/data-proc/bin:$PATH"
python=/share/home/mitan/.conda/envs/data-proc/bin/python
out="$TRF_HOME/results_v3"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
stage="$1"
echo RUNNING > "$out/$stage.status"
if [[ $stage == figures ]]; then
    for prior in neural speech; do
        if ! grep -qx COMPLETE "$out/$prior.status"; then
            echo "The V3 $prior fit must finish before figures." >&2
            exit 1
        fi
    done
else
    echo PENDING > "$out/figures.status"
fi
"$python" -c 'import sys; print(sys.executable,sys.version)'
"$python" "trf_v3/$stage.py"
echo COMPLETE > "$out/$stage.status"
echo "COMPLETE $stage"
