#!/bin/bash
#SBATCH -p cpu_long
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 2-00:00:00
#SBATCH -J d73_build
#SBATCH -o /mnt/home/maseke423/data_hunt/logs/d73_build_%j.log
cd /mnt/home/maseke423/data_hunt && venv_d70_89/bin/python -I scripts/d70_89/big_build.py D73
