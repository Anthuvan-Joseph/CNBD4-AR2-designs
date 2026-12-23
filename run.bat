@echo off
cd /d "%~dp0"
gcc -O2 -o src\enumerate.exe src\enumerate.c
if not exist features mkdir features
if not exist results mkdir results
for %%k in (5 6 7 8 9 10 11 12 13 14 15) do src\enumerate.exe %%k features\features_k%%k.txt
python src\analysis.py
python src\realdata.py
