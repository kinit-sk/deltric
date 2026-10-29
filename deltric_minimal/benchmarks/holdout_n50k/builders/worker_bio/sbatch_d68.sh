#!/bin/bash
#SBATCH --partition=cpu_short
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --job-name=d68_tm
#SBATCH --output=/mnt/home/maseke423/data_hunt/logs/d68_%j.log
/mnt/home/maseke423/data_hunt/venv_bio/bin/python -I /mnt/home/maseke423/data_hunt/scripts/worker_bio/build_d68.py
