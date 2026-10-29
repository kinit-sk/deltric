#!/bin/bash
# Download raw sources for D54-D60 (D61 is LDC-walled: not attempted).
set -u
R=$HOME/data_hunt/raw
UA="deltric-bench/1.0"
get() { # url dest_dir filename
  local d="$R/$2"; mkdir -p "$d"
  curl -sSL -C - -A "$UA" -m 3600 --retry 3 -o "$d/$3" "$1" && echo "ok $2/$3"
}
get http://kdd.ics.uci.edu/databases/reuters21578/reuters21578.tar.gz D55_reuters21578 reuters21578.tar.gz
get http://mlg.ucd.ie/files/datasets/bbc-fulltext.zip D56_bbc_news bbc-fulltext.zip
get http://mlg.ucd.ie/files/datasets/bbcsport-fulltext.zip D57_bbc_sport bbcsport-fulltext.zip
get https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip D60_sms_spam smsspamcollection.zip
get https://huggingface.co/datasets/khalidalt/HuffPost/resolve/main/News_Category_Dataset_v2.json D59_huffpost News_Category_Dataset_v2.json
get https://huggingface.co/datasets/khalidalt/HuffPost/resolve/main/README.md D59_huffpost README.md
get https://huggingface.co/datasets/lmcinnes/20newsgroups_embedded/resolve/main/data/train-00000-of-00001.parquet D54_20newsgroups_embedded train-00000-of-00001.parquet
get https://huggingface.co/datasets/fancyzhx/dbpedia_14/resolve/main/dbpedia_14/train-00000-of-00001.parquet D58_dbpedia14 train-00000-of-00001.parquet
get https://huggingface.co/datasets/fancyzhx/dbpedia_14/resolve/main/dbpedia_14/test-00000-of-00001.parquet D58_dbpedia14 test-00000-of-00001.parquet
get https://huggingface.co/datasets/fancyzhx/dbpedia_14/resolve/main/README.md D58_dbpedia14 README.md
echo ALLDONE
