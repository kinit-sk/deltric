#!/bin/bash
#SBATCH -p cpu_long
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 2-00:00:00
#SBATCH -o /mnt/project/perun2601346/deltric_data_hunt/logs/build_%x_%j.log
cd /mnt/project/perun2601346/deltric_data_hunt
/mnt/home/maseke423/data_hunt/venv_d70_89/bin/python -I scripts/d70_89/big_build.py "$1"
