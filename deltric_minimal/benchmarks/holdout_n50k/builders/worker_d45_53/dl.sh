#!/bin/bash
# download remaining raw files for D45-D53 (resumable)
R=~/data_hunt/raw
cd $R/47_cifar10 && curl -sfL -C - -O https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
cd $R/48_cifar100 && curl -sfL -C - -O https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz
cd $R/49_coil100 && curl -sfL -C - -O https://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-100/coil-100.zip
cd $R/50_caltech101 && curl -sfL -C - -o caltech-101.zip https://data.caltech.edu/api/records/mzrjq-6wc02/files/caltech-101.zip/content
cd $R/51_caltech256 && curl -sfL -C - -o 256_ObjectCategories.tar https://data.caltech.edu/api/records/nyy15-4j048/files/256_ObjectCategories.tar/content
cd $R/52_stl10 && curl -sfL -C - -O https://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz
echo DONE $(date)
