#!/bin/bash
#SBATCH -p cpu_long
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 4-00:00:00
#SBATCH -o /mnt/project/perun2601346/deltric_data_hunt/logs/pull_%x_%j.log
# usage: sbatch -J d72_pull run_pull_build.sbatch data.cityofnewyork.us erm2-nwe9 72_nyc_311
cd /mnt/project/perun2601346/deltric_data_hunt
/mnt/home/maseke423/data_hunt/venv_d70_89/bin/python -I scripts/d70_89/socrata_pull.py "$1" "$2" "raw/$3"
