#!/bin/bash
#SBATCH --job-name=env_audit
#SBATCH --partition=gpu2node
#SBATCH --nodelist=gpu01
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --chdir=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit
#SBATCH --output=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/%x_%j.out
#SBATCH --error=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/%x_%j.err

set -euo pipefail
bash run.sh audit
