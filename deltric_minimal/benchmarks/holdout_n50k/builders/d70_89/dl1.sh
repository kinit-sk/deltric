#!/bin/bash
X=~/data_hunt/scripts/d70_89/download.sh
$X 70_nyc_taxi https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2026-01.parquet yellow_tripdata_2026-01.parquet
$X 70_nyc_taxi https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv taxi_zone_lookup.csv
$X 74_airbnb_nyc https://data.insideairbnb.com/united-states/ny/new-york-city/2026-09-14/visualisations/listings.csv listings.csv
$X 76_geonames_cities5000 https://download.geonames.org/export/dump/cities5000.zip cities5000.zip
$X 75_intel_berkeley https://db.csail.mit.edu/labdata/data.txt.gz data.txt.gz
$X 75_intel_berkeley https://db.csail.mit.edu/labdata/mote_locs.txt mote_locs.txt
$X 81_uci_default_cc https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip default_cc.zip
$X 82_uci_taiwan_bankrupt https://archive.ics.uci.edu/static/public/572/taiwanese+bankruptcy+prediction.zip taiwan.zip
$X 83_uci_german_credit https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip german.zip
$X 85_miniboone https://archive.ics.uci.edu/ml/machine-learning-databases/00199/MiniBooNE_PID.txt MiniBooNE_PID.txt
$X 87_galaxy_zoo1 http://galaxy-zoo-1.s3.amazonaws.com/schawinski_GZ_2010_catalogue.fits.gz schawinski.fits.gz
$X 86_kepler_koi "https://exoplanetarchive.ipac.caltech.edu/cgi-bin/nstedAPI/nph-nstedAPI?table=cumulative&format=csv" koi_cumulative.csv
$X 78_blte_ethereum https://raw.githubusercontent.com/salam-ammari/graph-neural-network-based-fraudulent-address-classification-in-ethereum-network/main/BLTE_multiclass_v2.csv BLTE_multiclass_v2.csv
echo DONE_DL1 >> ~/data_hunt/logs/d70_89_downloads.log
