import os
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.linalg import toeplitz, cholesky, solve_triangular

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def acf_ar2(r1, r2, k):
    g = np.zeros(k)
    g[0] = (1 - r2) / ((1 + r2) * ((1 - r2) ** 2 - r1 ** 2))
    if k > 1:
        g[1] = g[0] * r1 / (1 - r2)
    for h in range(2, k):
        g[h] = r1 * g[h - 1] + r2 * g[h - 2]
    return g


def circ_cov(r1, r2, k):
    H = A.shift(k)
    B = np.eye(k) - r1 * H - r2 * H @ H
    return np.linalg.inv(B.T @ B)


def contrast_basis(k):
    Q, _ = np.linalg.qr(np.column_stack([np.ones(k), np.eye(k)[:, : k - 1]]))
    return Q[:, 1:]


def inside(r1, r2):
    return r1 + r2 < 1 - 1e-6 and r2 - r1 < 1 - 1e-6 and abs(r2) < 1 - 1e-6


def reml(blocks, k, r1, r2, circular):
    if not inside(r1, r2):
        return np.inf
    V = circ_cov(r1, r2, k) if circular else toeplitz(acf_ar2(r1, r2, k))
    L = contrast_basis(k)
    M = L.T @ V @ L
    Mi = np.linalg.inv(M)
    _, ld = np.linalg.slogdet(M)
    Z = blocks @ L
    n = Z.shape[0] * (k - 1)
    q = np.einsum("ij,jk,ik->", Z, Mi, Z)
    s2 = q / n
    return 0.5 * (n * np.log(s2) + Z.shape[0] * ld + n)


def fit(blocks, k, circular=False, ar1=False):
    if ar1:
        f = lambda p: reml(blocks, k, p[0], 0.0, circular)
        best = min((minimize(f, [s], method="Nelder-Mead") for s in (-0.5, 0.0, 0.5)), key=lambda r: r.fun)
        return best.x[0], 0.0, best.fun
    f = lambda p: reml(blocks, k, p[0], p[1], circular)
    starts = [(0.0, 0.0), (0.4, 0.2), (0.6, -0.2), (-0.3, 0.2), (0.3, 0.4)]
    best = min((minimize(f, list(s), method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 4000}) for s in starts), key=lambda r: r.fun)
    return best.x[0], best.x[1], best.fun


def hessian_se(blocks, k, r1, r2, h=1e-4):
    f = lambda a, b: reml(blocks, k, a, b, False)
    H = np.zeros((2, 2))
    p = np.array([r1, r2])
    for i in range(2):
        for j in range(2):
            e_i = np.eye(2)[i] * h
            e_j = np.eye(2)[j] * h
            H[i, j] = (f(*(p + e_i + e_j)) - f(*(p + e_i - e_j)) - f(*(p - e_i + e_j)) + f(*(p - e_i - e_j))) / (4 * h * h)
    return np.sqrt(np.diag(np.linalg.inv(H)))


def make_blocks(series_list, k):
    out = []
    for y in series_list:
        for s in range(0, len(y) - k + 1, k):
            out.append(y[s:s + k])
    return np.array(out, dtype=float)


def wiebe_series():
    d = pd.read_csv(os.path.join(BASE, "data", "wiebe.wheat.uniformity.txt"), sep="\t")
    return [d[d.col == c].sort_values("row")["yield"].to_numpy(float) for c in sorted(d.col.unique())]


def mercer_series():
    d = pd.read_csv(os.path.join(BASE, "data", "mercer.wheat.uniformity.txt"), sep="\t")
    return [d[d.row == r].sort_values("col")["grain"].to_numpy(float) for r in sorted(d.row.unique())]


def wiebe_design(k, drill=True):
    d = pd.read_csv(os.path.join(BASE, "data", "wiebe.wheat.uniformity.txt"), sep="\t")
    Y, P = [], []
    for c in sorted(d.col.unique()):
        g = d[d.col == c].sort_values("row")
        y, r = g["yield"].to_numpy(float), g["row"].to_numpy()
        for s in range(0, len(y) - k + 1, k):
            Y.append(y[s:s + k])
            P.append((r[s:s + k] - 1) % 8)
    Y, P = np.array(Y), np.array(P)
    nb = len(Y)
    X = np.zeros((nb * k, nb + (7 if drill else 0)))
    for b in range(nb):
        X[b * k:(b + 1) * k, b] = 1
        if drill:
            for j in range(k):
                if P[b, j] > 0:
                    X[b * k + j, nb + P[b, j] - 1] = 1
    return Y.reshape(-1), X, nb


def reml_x(par, y, X, nb, k, circular=False):
    r1, r2 = par
    if not inside(r1, r2):
        return np.inf
    if circular:
        V = circ_cov(r1, r2, k)
        V = V / V[0, 0]
    else:
        V = toeplitz(acf_ar2(r1, r2, k))
    Lc = cholesky(V, lower=True)
    Wy = solve_triangular(Lc, y.reshape(nb, k).T, lower=True).T.reshape(-1)
    WX = np.vstack([solve_triangular(Lc, X[b * k:(b + 1) * k], lower=True) for b in range(nb)])
    n, p = WX.shape
    Q, Rr = np.linalg.qr(WX)
    res = Wy - Q @ (Q.T @ Wy)
    s2 = res @ res / (n - p)
    return 0.5 * ((n - p) * np.log(s2) + nb * 2 * np.log(np.diag(Lc)).sum() + 2 * np.log(np.abs(np.diag(Rr))).sum())


def fit_x(y, X, nb, k, ar1=False, circular=False):
    if ar1:
        f = lambda q: reml_x((q[0], 0.0), y, X, nb, k, circular)
        starts = [[-0.3], [0.2], [0.5]]
    else:
        f = lambda q: reml_x(q, y, X, nb, k, circular)
        starts = [[0.0, 0.0], [0.4, 0.2], [0.3, -0.2], [0.2, 0.4]]
    best = min((minimize(f, s, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-7}) for s in starts), key=lambda r: r.fun)
    x = best.x if not ar1 else np.array([best.x[0], 0.0])
    return x, best.fun


def hessian_se_x(x, y, X, nb, k, h=1e-3):
    H = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            ei, ej = np.eye(2)[i] * h, np.eye(2)[j] * h
            H[i, j] = (reml_x(x + ei + ej, y, X, nb, k) - reml_x(x + ei - ej, y, X, nb, k) - reml_x(x - ei + ej, y, X, nb, k) + reml_x(x - ei - ej, y, X, nb, k)) / (4 * h * h)
    return np.sqrt(np.diag(np.linalg.inv(H)))


def drill_test(fh):
    from scipy.stats import f as fdist
    d = pd.read_csv(os.path.join(BASE, "data", "wiebe.wheat.uniformity.txt"), sep="\t")
    d["pos"] = (d.row - 1) % 8
    d["res"] = d["yield"] - d.groupby("col")["yield"].transform("mean")
    groups = [g.res.to_numpy() for _, g in d.groupby("pos")]
    ssb = sum(len(g) * (g.mean() - d.res.mean()) ** 2 for g in groups)
    ssw = sum(((g - g.mean()) ** 2).sum() for g in groups)
    F = (ssb / 7) / (ssw / (len(d) - 8))
    fh.write("drill-row position means (series-centred): " + ", ".join(f"{m:.1f}" for m in d.groupby("pos")["res"].mean()) + "\n")
    fh.write(f"F = {F:.2f} on 7 and {len(d) - 8} df, p = {fdist.sf(F, 7, len(d) - 8):.1e}\n")


def wiebe_drill(fh):
    from scipy.stats import chi2
    fh.write("== Wiebe (1935) wheat, block and drill-row position effects\n")
    drill_test(fh)
    fh.write("k\tblocks\trho1\tse1\trho2\tse2\tLR\tp_value\tEff_CNBD4\tEff_opt_at_0\trho1_circ\trho2_circ\tEff_CNBD4_circfit\n")
    for k in (5, 6, 8, 10, 12, 15):
        y, X, nb = wiebe_design(k, True)
        x2, n2 = fit_x(y, X, nb, k)
        _, n1 = fit_x(y, X, nb, k, ar1=True)
        s = hessian_se_x(x2, y, X, nb, k)
        xc, _ = fit_x(y, X, nb, k, circular=True)
        lr = 2 * (n1 - n2)
        d0 = A.optimal_design(k, 0.0, 0.0)[2]
        eff0 = A.design_value(d0, k, x2[0], x2[1]) / A.cstar(k, x2[0], x2[1])[1]
        fh.write(f"{k}\t{nb}\t{x2[0]:.3f}\t{s[0]:.3f}\t{x2[1]:.3f}\t{s[1]:.3f}\t{lr:.2f}\t{chi2.sf(lr, 1):.1e}\t{A.efficiency(k, *x2):.3f}\t{eff0:.3f}\t{xc[0]:.3f}\t{xc[1]:.3f}\t{A.efficiency(k, *xc):.3f}\n")


def main():
    from scipy.stats import chi2
    out = os.path.join(BASE, "results", "realdata.txt")
    with open(out, "w") as fh:
        wiebe_drill(fh)
        for name, series in [("Wiebe (1935) wheat, block effects only", wiebe_series()),
                             ("Mercer and Hall (1911) wheat, 20 rows x 25 plots", mercer_series())]:
            fh.write(f"== {name}\n")
            fh.write("k\tblocks\trho1\tse1\trho2\tse2\trho1_AR1\tLR\tp_value\tEff_CNBD4\tEff_opt_at_0\tEff_CNBD4_circfit\n")
            for k in (5, 6, 8, 10, 12, 15):
                bl = make_blocks(series, k)
                r1, r2, nll2 = fit(bl, k)
                se1, se2 = hessian_se(bl, k, r1, r2)
                c1, c2, _ = fit(bl, k, circular=True)
                a1, _, nll1 = fit(bl, k, ar1=True)
                lr = 2 * (nll1 - nll2)
                pv = chi2.sf(lr, 1)
                eff = A.efficiency(k, r1, r2)
                d0 = A.optimal_design(k, 0.0, 0.0)[2]
                eff0 = A.design_value(d0, k, r1, r2) / A.cstar(k, r1, r2)[1]
                effc = A.efficiency(k, c1, c2)
                fh.write(f"{k}\t{len(bl)}\t{r1:.3f}\t{se1:.3f}\t{r2:.3f}\t{se2:.3f}\t{a1:.3f}\t{lr:.2f}\t{pv:.1e}\t{eff:.3f}\t{eff0:.3f}\t{effc:.3f}\n")
                if k == 10:
                    fh.write(f"   optimal continuous design at the estimate, k=10: {A.optimal_design(k, r1, r2)[2]}\n")
    print(open(out).read())


if __name__ == "__main__":
    main()
