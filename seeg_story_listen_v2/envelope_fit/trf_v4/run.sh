#!/bin/bash
#SBATCH --job-name=trf_v4
#SBATCH --partition=gpu3node
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --chdir=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit
#SBATCH --output=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/%x_%j.out
#SBATCH --error=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/%x_%j.err

# Submit with sbatch trf_v4/run.sh. Optional modes are described in README.md.
set -euo pipefail
export TRF_HOME="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out="$TRF_HOME/results_v4"
export MPLBACKEND=Agg MPLCONFIGDIR="$out/.mpl" XDG_CACHE_HOME="$out/.cache"
export PATH="/share/home/mitan/.conda/envs/data-proc/bin:$PATH"
python=/share/home/mitan/.conda/envs/data-proc/bin/python
# Optional, only for "sbatch trf_v4/run.sh boost" if Eelbrain is installed elsewhere.
# export EELBRAIN_PYTHON=/absolute/path/to/another/env/bin/python
mode="${1:-all}"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

finished() {
    [[ -f "$out/$1.status" ]] && grep -qx COMPLETE "$out/$1.status"
}

stage() {
    local name="$1"
    shift
    if [[ "$name" != report ]]; then echo PENDING > "$out/report.status"; fi
    echo "Starting $name"
    echo RUNNING > "$out/$name.status"
    "$@"
    echo COMPLETE > "$out/$name.status"
    echo "COMPLETE $name"
}

render_report() {
    "$python" trf_v4/inference.py
    "$python" trf_v4/figures.py
}

if [[ "$mode" == all || "$mode" == neural ]]; then
    for key in prepare neural speech boost report; do echo PENDING > "$out/$key.status"; done
elif ! grep -qsx 'native50-squared-v4' "$out/pipeline.version"; then
    echo 'Start a new 50 Hz run with sbatch trf_v4/run.sh first.' >&2
    exit 1
fi
echo 'native50-squared-v4' > "$out/pipeline.version"
echo "V4 | 50 Hz | squared Pearson correlation | $mode"
"$python" -c 'import sys; print(sys.executable,sys.version)'
case "$mode" in
  all|neural|resume)
    if ! finished prepare; then stage prepare "$python" trf_v4/prepare.py; fi
    if ! finished neural; then stage neural "$python" trf_v4/trf.py neural; fi
    # Preserve a complete neural report even if a network cache is unavailable.
    if ! finished report; then stage report render_report; fi
    if [[ "$mode" != neural ]] && ! finished speech; then
        stage speech "$python" trf_v4/trf.py speech
        stage report render_report
    fi
    ;;
  speech|boost|figures)
    if ! finished neural; then echo 'Finish the neural stage first.' >&2; exit 1; fi
    if [[ "$mode" == speech ]]; then stage speech "$python" trf_v4/trf.py speech; fi
    if [[ "$mode" == boost ]]; then stage boost "${EELBRAIN_PYTHON:-$python}" trf_v4/trf.py boost; fi
    stage report render_report
    ;;
  *) echo "Unknown mode. Use all, neural, resume, speech, figures or boost." >&2; exit 2 ;;
esac
echo "COMPLETE $mode"
