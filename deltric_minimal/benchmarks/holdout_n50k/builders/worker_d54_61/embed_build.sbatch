#!/bin/bash
#SBATCH --job-name=d54_61_embed
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/mnt/home/maseke423/data_hunt/logs/d54_61_embed_%j.log
set -euo pipefail
export HF_HOME=$HOME/data_hunt/hf_cache
export HF_HUB_OFFLINE=1
P=$HOME/data_hunt/venv_worker_d54_61/bin/python
cd $HOME/data_hunt/scripts/worker_d54_61
nvidia-smi -L || true
$P -I build.py d55
$P -I build.py d59
$P -I build.py d58
echo ALLDONE
