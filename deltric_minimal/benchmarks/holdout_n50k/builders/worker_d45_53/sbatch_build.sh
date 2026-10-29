#!/bin/bash
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --job-name=d45_53_build
#SBATCH --output=/mnt/home/maseke423/data_hunt/logs/build_%j.log
cd ~/data_hunt/scripts/worker_d45_53
~/deltric_minimal/.venv/bin/python -I build_d45_53.py "$@"
