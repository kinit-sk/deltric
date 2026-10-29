#!/bin/bash
#SBATCH -p cpu_short
#SBATCH -J d29_build
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH -o /mnt/home/maseke423/data_hunt/logs/d29_build_%j.log
cd /mnt/home/maseke423/data_hunt/scripts/worker_ts
~/deltric_minimal/.venv/bin/python -I -u build_d29.py
