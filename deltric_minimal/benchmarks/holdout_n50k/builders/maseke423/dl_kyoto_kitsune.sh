#!/bin/bash
cd ~/data_hunt
curl -L -C - --retry 5 -o raw/D41_kitsune/kitsune.zip "https://archive.ics.uci.edu/static/public/516/kitsune+network+attack+dataset.zip"
for y in 2006 2007 2008 2009 2010 2011 2012 2013 2014 2015; do
  curl -L -C - --retry 5 -o raw/D42_kyoto2006/$y.zip "http://www.takakura.com/Kyoto_data/new_data201704/$y/$y.zip"
done
echo DONE
