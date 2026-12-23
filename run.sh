#!/bin/sh
set -e
cd "$(dirname "$0")"
gcc -O2 -o src/enumerate src/enumerate.c
mkdir -p features results
for k in 5 6 7 8 9 10 11 12 13 14 15; do ./src/enumerate $k features/features_k$k.txt; done
python3 src/analysis.py
python3 src/realdata.py
