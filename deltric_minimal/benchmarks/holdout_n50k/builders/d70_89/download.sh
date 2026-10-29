#!/bin/bash
# usage: download.sh <id_slug> <url> <filename>
D=~/data_hunt/raw/$1
mkdir -p "$D"
cd "$D" || exit 1
curl -sSL -C - --retry 5 --retry-delay 10 -A "Mozilla/5.0 deltric-data-hunt" -o "$3" "$2"
rc=$?
echo "$1 $3 curl_rc=$rc bytes=$(stat -c %s "$3" 2>/dev/null)" >> ~/data_hunt/logs/d70_89_downloads.log
exit $rc
