#!/bin/bash
#SBATCH -p cpu_short
#SBATCH -J d33_38_build
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o /mnt/home/maseke423/data_hunt/logs/d33_38_build_%j.log
cd /mnt/home/maseke423/data_hunt/scripts/worker_ts
~/deltric_minimal/.venv/bin/python -I -u build_big.py D33 D38
