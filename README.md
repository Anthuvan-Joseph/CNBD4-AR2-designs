# Optimal CNBD(4) designs under AR(2) errors

Code and data for the paper

> M. Jeevitha, S. Amala Revathy and Anthuvan Joseph Benjamin.
> *Optimal circular neighbor balanced designs for total effects under undirectional interference and second-order autoregressive errors.*
> Submitted to *Statistical Papers*.

The repository reproduces every table, figure and numerical statement in the paper.

## Contents

| Folder or file | Description |
|---|---|
| `src/enumerate.c` | Exhaustive enumeration of block sequences of length 5 to 15 up to relabeling, and their feature vectors |
| `src/analysis.py` | Optimal continuous block designs, efficiency of CNBD(4), robustness study, exact designs, numerical checks of the main theorem and the figures |
| `src/small_cnbd.c` | Computer search for the CNBD(4) base sequences with few blocks |
| `src/realdata.py` | REML fits of the AR(1) and AR(2) models to the two uniformity trials |
| `data/` | Wiebe (1935) and Mercer and Hall (1911) wheat uniformity trials |
| `features/` | Feature vectors produced by `enumerate.c` for block sizes 5 to 15 |
| `results/` | Output of the scripts, as reported in the paper |
| `run.sh`, `run.bat` | Run the full analysis on Linux or macOS, and on Windows |
| `run_search.sh` | Run the search for CNBD(4) base sequences |
| `requirements.txt` | Python packages |

## Requirements

- A C compiler, such as `gcc`
- Python 3.9 or later, with the packages in `requirements.txt`:

```sh
pip install -r requirements.txt
```

## Reproducing the results

On Linux or macOS:

```sh
sh run.sh
```

On Windows, with `gcc` and Python on the path:

```bat
run.bat
```

The scripts compile the enumeration, write the feature vectors to `features/`, and write all results to `results/`. The enumeration for block size 15 covers about 1.38 billion sequences.

To repeat the search for CNBD(4) base sequences:

```sh
sh run_search.sh
```

## Output files and the paper

| File in `results/` | Content in the paper |
|---|---|
| `table_optimal_designs.txt` | Optimal continuous block designs, Tables 3 and 4 |
| `table_efficiency.txt`, `grid_summary.txt` | Efficiency of CNBD(4), Table 5 |
| `fig_efficiency_contour.pdf`, `fig_efficiency_ar1.pdf` | Figures 1 and 2 |
| `robustness.txt`, `robustness_grid.txt` | Robustness study, Table 6 and the whole-grid summary |
| `exact_designs.txt` | Exact designs from the affine group |
| `realdata.txt` | Uniformity-trial analysis, Table 7 |
| `small_cnbd4_search.txt`, `small_cnbd4_check.txt` | CNBD(4)s with few blocks, Table 2 |
| `theorem_check.txt` | Numerical check of the main theorem |
| `counterexample_cnbd2.txt` | Example of a CNBD(2) that is not optimal, Remark 3.1 |

## Data

Both datasets are taken from the R package `agridat`, version 1.27 (Wright, 2025):

- `wiebe.wheat.uniformity`: Wiebe, G. A. (1935). Variation and correlation in grain yield among 1,500 wheat nursery plots. *Journal of Agricultural Research*, 50(4), 331–357.
- `mercer.wheat.uniformity`: Mercer, W. B. and Hall, A. D. (1911). The experimental error of field trials. *The Journal of Agricultural Science*, 4, 107–132.

## Citation

If you use this code, please cite the paper above and this archive:

> Jeevitha, M., Amala Revathy, S. and Benjamin, A. J. (2026). Code and data for "Optimal circular neighbor balanced designs for total effects under undirectional interference and second-order autoregressive errors". Zenodo. https://doi.org/10.5281/zenodo.25571231

## License

The code is released under the MIT License. The data files are distributed under the terms of the `agridat` package.

## Contact

Anthuvan Joseph Benjamin, Department of Mathematics "Tullio Levi-Civita", University of Padua, Italy.
anthuvanjoseph.benjamin@studenti.unipd.it; anthuvanjoseph.benjamin@gmail.com
