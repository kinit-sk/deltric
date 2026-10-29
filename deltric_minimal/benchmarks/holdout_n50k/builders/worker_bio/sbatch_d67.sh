#!/bin/bash
#SBATCH --partition=cpu_short
#SBATCH --time=02:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --job-name=d67_allen
#SBATCH --output=/mnt/home/maseke423/data_hunt/logs/d67_%j.log
/mnt/home/maseke423/data_hunt/venv_bio/bin/python -I /mnt/home/maseke423/data_hunt/scripts/worker_bio/build_d67.py
