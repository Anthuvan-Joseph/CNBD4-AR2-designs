#!/bin/sh
set -e
cd "$(dirname "$0")"
gcc -O2 -o src/small_cnbd src/small_cnbd.c
mkdir -p results
./src/small_cnbd 61 3000000 > results/small_cnbd4_search.txt
