#!/bin/bash
#SBATCH --partition=cpu_long
#SBATCH --time=12:00:00
#SBATCH --mem=96G
#SBATCH --cpus-per-task=4
#SBATCH --job-name=d69_ts2
#SBATCH --output=/mnt/home/maseke423/data_hunt/logs/d69_%j.log
PY=/mnt/home/maseke423/data_hunt/venv_bio/bin/python
S=/mnt/home/maseke423/data_hunt/scripts/worker_bio/build_d69.py
set -e
$PY -I $S pass1
$PY -I $S pass2
$PY -I $S final
