#!/bin/bash
#SBATCH --job-name=env_extract
#SBATCH --partition=gpu3node
#SBATCH --nodelist=gpu05
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --chdir=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit
#SBATCH --output=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/%x_%j.out
#SBATCH --error=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/%x_%j.err

set -euo pipefail
bash run.sh extract
