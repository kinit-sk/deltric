#!/bin/bash
cd /mnt/home/maseke423/data_hunt/raw/D69_tabula_sapiens_v2
while read name url md5; do
  for try in 1 2 3 4 5; do
    curl -sSfL -C - -o "$name" "$url" && break
    sleep 10
  done
done < filelist.tsv
echo ALLDONE > DONE.flag
