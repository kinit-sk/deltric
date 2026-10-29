#!/bin/bash
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --job-name=d39_44
#SBATCH --output=/mnt/home/maseke423/data_hunt/logs/%x_%j.log
PY=/mnt/home/maseke423/deltric_minimal/.venv/bin/python
"$PY" -I "$1"
