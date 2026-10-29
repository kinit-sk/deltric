#!/bin/bash
#SBATCH --partition=cpu_short
#SBATCH --time=02:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --job-name=d66_gtex
#SBATCH --output=/mnt/home/maseke423/data_hunt/logs/d66_%j.log
set -e
gzip -t /mnt/home/maseke423/data_hunt/raw/D66_gtex_v8/GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_tpm.gct.gz && echo GZIP_OK
/mnt/home/maseke423/data_hunt/venv_bio/bin/python -I /mnt/home/maseke423/data_hunt/scripts/worker_bio/build_d66.py
