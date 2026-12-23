import os
import sys
import numpy as np
from multiprocessing import Pool

FEAT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "features")
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
KS = list(range(5, 16))
STEP = 0.05


def load(k):
    rows = []
    reps = []
    with open(os.path.join(FEAT_DIR, f"features_k{k}.txt")) as f:
        for line in f:
            p = line.split()
            rows.append([float(v) for v in p[:5]])
            reps.append(p[5])
    return np.array(rows), reps


FEATS = {}


def feats(k):
    if k not in FEATS:
        FEATS[k] = load(k)
    return FEATS[k]


def params(r1, r2):
    a0 = 1 + r1 * r1 + r2 * r2
    a1 = r1 * (1 - r2)
    a2 = r2
    c = (1 - r1 - r2) ** 2
    return a0, a1, a2, c


def quad(k, r1, r2):
    F, _ = feats(k)
    N1, N2, N3, N4, Q = F.T
    a0, a1, a2, c = params(r1, r2)
    A = k * a0 - 2 * a1 * N1 - 2 * a2 * N2 - c / k * Q
    B = -2 * k * (a0 + a1) + 2 * (a0 + 2 * a1 - a2) * N1 + 2 * (2 * a2 - a1) * N2 - 2 * a2 * N3
    D = (k * (6 * a0 + 8 * a1 - 2 * a2) + 2 * (4 * a2 - 4 * a0 - 7 * a1) * N1
         + 2 * (a0 + 4 * a1 - 6 * a2) * N2 + 2 * (4 * a2 - a1) * N3 - 2 * a2 * N4)
    return A, B, D


def cnbd_value(k, r1, r2):
    a0, a1, a2, c = params(r1, r2)
    g0 = a0 - 2 * (a0 + a1) ** 2 / (3 * a0 + 4 * a1 - a2)
    x0 = -(a0 + a1) / (3 * a0 + 4 * a1 - a2)
    return k * g0 - c, x0


def minimise(A, B, D, lo=-3.0, hi=2.0, n=201):
    psi = lambda x: np.max(A - 2 * x * B + x * x * D)
    xs = np.linspace(lo, hi, n)
    vals = np.array([psi(x) for x in xs])
    i = int(np.argmin(vals))
    a = xs[max(i - 1, 0)]
    b = xs[min(i + 1, n - 1)]
    g = (np.sqrt(5) - 1) / 2
    x1 = b - g * (b - a)
    x2 = a + g * (b - a)
    f1 = psi(x1)
    f2 = psi(x2)
    for _ in range(80):
        if f1 <= f2:
            b, x2, f2 = x2, x1, f1
            x1 = b - g * (b - a)
            f1 = psi(x1)
        else:
            a, x1, f1 = x1, x2, f2
            x2 = a + g * (b - a)
            f2 = psi(x2)
    x = (a + b) / 2
    return x, psi(x)


def cstar(k, r1, r2):
    A, B, D = quad(k, r1, r2)
    return minimise(A, B, D)


def efficiency(k, r1, r2):
    x, c = cstar(k, r1, r2)
    v, _ = cnbd_value(k, r1, r2)
    return v / c


def corollary_holds(k, r1, r2, tol=1e-9):
    A, B, D = quad(k, r1, r2)
    v, x0 = cnbd_value(k, r1, r2)
    psi0 = np.max(A - 2 * x0 * B + x0 * x0 * D)
    return psi0 <= v + tol * max(1.0, abs(v))


def optimal_design(k, r1, r2):
    _, reps = feats(k)
    A, B, D = quad(k, r1, r2)
    x, c = minimise(A, B, D)
    q = A - 2 * x * B + x * x * D
    tol = 1e-7 * max(1.0, abs(c))
    act = np.where(q >= c - tol)[0]
    dq = 2 * (x * D[act] - B[act])
    dtol = 1e-5 * max(1.0, np.max(np.abs(dq)))
    zero = act[np.abs(dq) <= dtol]
    if len(zero) > 0:
        s = zero[np.argmax(D[zero])]
        return x, c, [(1.0, reps[s])]
    pos = act[dq > 0]
    neg = act[dq < 0]
    dpos = dq[dq > 0]
    dneg = dq[dq < 0]
    sp = pos[np.argmin(dpos)]
    sn = neg[np.argmax(dneg)]
    gp = dpos.min()
    gn = dneg.max()
    pp = -gn / (gp - gn)
    return x, c, [(pp, reps[sp]), (1 - pp, reps[sn])]


def grid_points(step=STEP):
    n = int(round(1 / step))
    pts = []
    for j in range(-(n - 1), n):
        r2 = j * step
        for i in range(-2 * n + 1, 2 * n):
            r1 = i * step
            if abs(r1) < 1 - r2 - 1e-12:
                pts.append((round(r1, 10), round(r2, 10)))
    return pts


def grid_job(args):
    k, pts = args
    eff = np.array([efficiency(k, r1, r2) for r1, r2 in pts])
    cor = np.array([corollary_holds(k, r1, r2) for r1, r2 in pts])
    return k, eff, cor


def table_optimal(fh):
    points = [(0.0, 0.0), (0.5, 0.3), (0.3, -0.3), (-0.5, 0.2)]
    fh.write("k\trho1\trho2\tx_star\tc_star\tdesign\n")
    for k in KS:
        for r1, r2 in points:
            x, c, des = optimal_design(k, r1, r2)
            d = " + ".join(f"{p:.3f} {s}" if len(des) > 1 else s for p, s in des)
            fh.write(f"{k}\t{r1}\t{r2}\t{x:.4f}\t{c:.4f}\t{d}\n")


def table_efficiency(fh, grid_res, npts):
    points = [(0.0, 0.0), (0.5, 0.3), (0.9, 0.0), (0.9, -0.2), (0.3, -0.3), (-0.5, 0.2)]
    fh.write(f"grid points: {npts}\n")
    fh.write("k\t" + "\t".join(f"({a},{b})" for a, b in points) + "\tmedian\tmin\n")
    for k in KS:
        e = [efficiency(k, r1, r2) for r1, r2 in points]
        g = grid_res[k][0]
        fh.write(f"{k}\t" + "\t".join(f"{v:.3f}" for v in e) + f"\t{np.median(g):.3f}\t{g.min():.3f}\n")


def table_corollary(fh, grid_res, pts):
    fh.write(f"grid points: {len(pts)}\n")
    fh.write("k\tpoints_where_corollary_holds\tmin_efficiency\targmin_rho1\targmin_rho2\tpoints_eff_ge_0.80\n")
    for k in KS:
        e, cor = grid_res[k]
        i = int(np.argmin(e))
        fh.write(f"{k}\t{int(cor.sum())}\t{e.min():.5f}\t{pts[i][0]}\t{pts[i][1]}\t{int((e >= 0.80).sum())}\n")


def shift(k):
    H = np.zeros((k, k))
    H[0, k - 1] = 1
    for j in range(1, k):
        H[j, j - 1] = 1
    return H


def info_total(blocks, t, k, r1, r2):
    H = shift(k)
    Bm = np.eye(k) - r1 * H - r2 * H @ H
    Si = Bm.T @ Bm
    one = np.ones((k, 1))
    St = Si - Si @ one @ np.linalg.inv(one.T @ Si @ one) @ one.T @ Si
    U = H + H.T - 2 * np.eye(k)
    C11 = np.zeros((t, t))
    C12 = np.zeros((t, t))
    C22 = np.zeros((t, t))
    for s in blocks:
        T = np.zeros((k, t))
        T[range(k), s] = 1
        W = U @ T
        C11 += T.T @ St @ T
        C12 += T.T @ St @ W
        C22 += W.T @ St @ W
    return C11 - C12 @ np.linalg.pinv(C22, rcond=1e-10, hermitian=True) @ C12.T, Si


def neighbour_balance(blocks, t, k, g):
    M = np.zeros((t, t), dtype=int)
    for s in blocks:
        for j in range(k):
            M[s[j], s[(j + g) % k]] += 1
    off = M[~np.eye(t, dtype=bool)]
    return np.trace(M) == 0 and off.min() == off.max(), int(off[0])


def theorem_check(fh):
    rng = np.random.default_rng(2026)
    fh.write("p\tk\tb\trho1\trho2\ttrace_direct\ttrace_formula\tcompletely_symmetric\tSinv_closed_form\n")
    for p, k in [(7, 5), (7, 6), (7, 7), (11, 7)]:
        blocks = [[(c + j * a) % p for j in range(k)] for a in range(1, p) for c in range(p)]
        b = len(blocks)
        for g in range(1, k):
            ok, lam = neighbour_balance(blocks, p, k, g)
            if not ok or lam != b * k // (p * (p - 1)):
                fh.write(f"construction FAILED p={p} k={k} distance={g}\n")
        for r1, r2 in [(0.0, 0.0), (0.5, 0.3), (0.3, -0.3), (-0.5, 0.2), (0.9, -0.2)]:
            C, Si = info_total(blocks, p, k, r1, r2)
            v, _ = cnbd_value(k, r1, r2)
            a0, a1, a2, c = params(r1, r2)
            H = shift(k)
            Sc = a0 * np.eye(k) - a1 * (H + H.T) - a2 * (H @ H + H.T @ H.T)
            off = C[~np.eye(p, dtype=bool)]
            cs = np.ptp(np.diag(C)) < 1e-9 and np.ptp(off) < 1e-9
            fh.write(f"{p}\t{k}\t{b}\t{r1}\t{r2}\t{np.trace(C):.8f}\t{b * v:.8f}\t{cs}\t{np.allclose(Sc, Si)}\n")
    p, k = 7, 5
    worst = 0.0
    for _ in range(300):
        bl = [list(rng.choice(p, k, replace=False)) for _ in range(p * (p - 1))]
        for r1, r2 in [(0.5, 0.3), (-0.5, 0.2), (0.3, -0.3)]:
            C, _ = info_total(bl, p, k, r1, r2)
            v, _ = cnbd_value(k, r1, r2)
            worst = max(worst, np.trace(C) / (len(bl) * v))
    fh.write(f"max trace ratio over 300 random binary designs (p=7,k=5): {worst:.6f}\n")


def counterexample(fh):
    p, k = 37, 8
    S = [1, 7, 9, 10, 12, 16, 26, 33, 34]
    x = [3, 15, 10, 32, 28, 33, 21, 11]
    blocks = [[(c + a * v) % p for v in x] for a in S for c in range(p)]
    M = np.zeros((p, p), dtype=int)
    for s in blocks:
        for i in s:
            for j in s:
                if i != j:
                    M[i, j] += 1
    off = M[~np.eye(p, dtype=bool)]
    fh.write(f"p={p} k={k} b={len(blocks)} multipliers={S} x={x}\n")
    fh.write(f"balanced block design: {off.min() == off.max()}\n")
    for g in (1, 2, 3, 4):
        ok, _ = neighbour_balance(blocks, p, k, g)
        fh.write(f"neighbour balanced at distance {g}: {ok}\n")
    for r1, r2 in [(0.0, 0.0), (0.3, 0.0), (0.6, 0.0), (-0.5, 0.0)]:
        C, _ = info_total(blocks, p, k, r1, r2)
        o = C[~np.eye(p, dtype=bool)]
        cs = np.ptp(np.diag(C)) < 1e-9 and np.ptp(o) < 1e-9
        v, _ = cnbd_value(k, r1, r2)
        fh.write(f"rho1={r1} rho2={r2}: completely symmetric={cs} offdiag=[{o.min():.6f},{o.max():.6f}] trace={np.trace(C):.6f} bound={len(blocks) * v:.6f}\n")


def sequence_coef(seq, k, r1, r2):
    N = [sum(seq[j] == seq[(j - m) % k] for j in range(k)) for m in (1, 2, 3, 4)]
    Q = sum(seq.count(v) ** 2 for v in set(seq))
    a0, a1, a2, c = params(r1, r2)
    N1, N2, N3, N4 = N
    Aq = k * a0 - 2 * a1 * N1 - 2 * a2 * N2 - c / k * Q
    Bq = -2 * k * (a0 + a1) + 2 * (a0 + 2 * a1 - a2) * N1 + 2 * (2 * a2 - a1) * N2 - 2 * a2 * N3
    Dq = (k * (6 * a0 + 8 * a1 - 2 * a2) + 2 * (4 * a2 - 4 * a0 - 7 * a1) * N1
          + 2 * (a0 + 4 * a1 - 6 * a2) * N2 + 2 * (4 * a2 - a1) * N3 - 2 * a2 * N4)
    return Aq, Bq, Dq


def design_value(design, k, r1, r2):
    Aq = Bq = Dq = 0.0
    for p, s in design:
        a, b, d = sequence_coef(s, k, r1, r2)
        Aq += p * a
        Bq += p * b
        Dq += p * d
    return Aq - Bq * Bq / Dq


def robustness(fh):
    points = [(0.0, 0.0), (0.5, 0.3), (0.3, -0.3), (-0.5, 0.2)]
    for k in (7, 10, 15):
        fh.write(f"k={k}\n")
        fh.write("design_optimal_at\t" + "\t".join(f"true({a},{b})" for a, b in points) + "\n")
        designs = {p: optimal_design(k, *p)[2] for p in points}
        for p in points:
            row = [design_value(designs[p], k, *q) / cstar(k, *q)[1] for q in points]
            fh.write(f"({p[0]},{p[1]})\t" + "\t".join(f"{v:.3f}" for v in row) + "\n")
        fh.write("CNBD(4)\t" + "\t".join(f"{efficiency(k, *q):.3f}" for q in points) + "\n")
    t, k, b = 7, 5, 42
    for q in [(0.0, 0.0), (0.5, 0.3), (-0.5, 0.2)]:
        v, _ = cnbd_value(k, *q)
        lam = b * v / (t - 1)
        fh.write(f"example t=7 k=5 b=42 rho={q}: trace={b * v:.4f} var_contrast_over_sigma2={2 / lam:.4f}\n")


SMALL_CNBD4 = [
    (5, 11, [1, 10], [0, 6, 3, 10, 1]),
    (6, 7, [1], [6, 0, 5, 2, 1, 3]),
    (7, 29, [1, 12, 17, 28], [4, 10, 3, 16, 25, 0, 5]),
    (8, 13, [1, 3, 9], [6, 10, 8, 0, 9, 5, 7, 2]),
    (9, 13, [1, 5, 8, 12], [9, 0, 5, 11, 8, 1, 3, 2, 4]),
    (10, 11, [1], [4, 6, 9, 8, 1, 7, 5, 2, 3, 10]),
    (12, 13, [1, 12], [1, 0, 4, 11, 6, 10, 7, 5, 12, 9, 8, 3]),
]


def small_designs_check(fh):
    fh.write("k\tt\tb\tmultipliers\tbase\tbinary\tBIBD\tNB1-4\tCS_and_trace_ok\n")
    for k, p, S, x in SMALL_CNBD4:
        blocks = [[(c + a * v) % p for v in x] for a in S for c in range(p)]
        binary = all(len(set(s)) == k for s in blocks)
        M = np.zeros((p, p), dtype=int)
        for s in blocks:
            for i in s:
                for j in s:
                    if i != j:
                        M[i, j] += 1
        off = M[~np.eye(p, dtype=bool)]
        bibd = off.min() == off.max()
        nb = all(neighbour_balance(blocks, p, k, g)[0] for g in (1, 2, 3, 4))
        ok = True
        for q in [(0.0, 0.0), (0.5, 0.3), (-0.5, 0.2), (0.3, -0.3), (0.9, -0.2)]:
            C, _ = info_total(blocks, p, k, *q)
            v, _ = cnbd_value(k, *q)
            o = C[~np.eye(p, dtype=bool)]
            ok = ok and np.ptp(np.diag(C)) < 1e-8 and np.ptp(o) < 1e-8 and abs(np.trace(C) - len(blocks) * v) < 1e-6
        fh.write(f"{k}\t{p}\t{len(blocks)}\t{S}\t{x}\t{binary}\t{bibd}\t{nb}\t{ok}\n")


def contour_job(args):
    k, pts = args
    return k, np.array([efficiency(k, r1, r2) for r1, r2 in pts])


def figures(pool):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    fk = [5, 7, 10, 15]
    pts = grid_points(0.025)
    res = dict(pool.map(contour_job, [(k, pts) for k in fk]))
    r1 = np.array([p[0] for p in pts])
    r2 = np.array([p[1] for p in pts])
    tri = mtri.Triangulation(r1, r2)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
    levels = np.append(np.linspace(0.35, 0.95, 13), 1.0001)
    for ax, k in zip(axes.flat, fk):
        z = np.clip(res[k], 0.0, 1.0)
        cf = ax.tricontourf(tri, z, levels=levels, cmap="viridis")
        cl = ax.tricontour(tri, z, levels=[0.5, 0.6, 0.7, 0.8, 0.9], colors="k", linewidths=0.6)
        ax.clabel(cl, fmt="%.1f", fontsize=7)
        ax.plot([-2, 0, 2, -2], [-1, 1, -1, -1], color="k", linewidth=0.8)
        ax.set_title(f"$k={k}$")
        ax.set_xlim(-2, 2)
        ax.set_ylim(-1, 1)
    for ax in axes[1]:
        ax.set_xlabel(r"$\rho_1$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\rho_2$")
    fig.colorbar(cf, ax=axes, shrink=0.85, label="Efficiency", ticks=np.arange(0.4, 1.01, 0.1))
    fig.savefig(os.path.join(OUT_DIR, "fig_efficiency_contour.pdf"), bbox_inches="tight")
    plt.close(fig)
    rho = np.round(np.arange(-0.99, 0.991, 0.01), 10)
    lines = dict(pool.map(contour_job, [(k, [(r, 0.0) for r in rho]) for k in fk]))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k, ls in zip(fk, ["-", "--", "-.", ":"]):
        ax.plot(rho, lines[k], ls, label=f"$k={k}$")
    ax.set_xlabel(r"$\rho_1$")
    ax.set_ylabel("Efficiency")
    ax.set_xlim(-1, 1)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(os.path.join(OUT_DIR, "fig_efficiency_ar1.pdf"), bbox_inches="tight")
    plt.close(fig)

def affine_blocks(seq, p):
    labels = {ch: i for i, ch in enumerate(dict.fromkeys(seq))}
    base = [labels[ch] for ch in seq]
    return [[(a * x + c) % p for x in base] for a in range(1, p) for c in range(p)]


def min_single(k, r1, r2):
    A, B, D = quad(k, r1, r2)
    return np.where(D > 0, A - B * B / np.where(D > 0, D, 1.0), A)


def exact_designs(fh):
    cases = [
        (7, -0.5, 0.2, [("aabbccd", 1)], 5),
        (7, -0.5, 0.2, [("aabbccd", 1)], 7),
        (7, 0.0, 0.0, [("aaabbbc", 9), ("aaabcbc", 1)], 5),
        (7, 0.0, 0.0, [("aaabbbc", 1)], 5),
        (10, 0.0, 0.0, [("aaaabbbccc", 3), ("aaabbbcdcd", 1)], 5),
        (10, -0.5, 0.2, [("aaaabbbbcc", 4), ("aaaabbcbcc", 1)], 5),
        (15, 0.0, 0.0, [("aaaabbbbccccddd", 9), ("aaaabbbbcdcdede", 1)], 5),
        (15, 0.0, 0.0, [("aaaabbbbccccddd", 1)], 5),
        (15, -0.5, 0.2, [("aaaabbbbccccddd", 2), ("aaaaabbbbccdcdd", 1)], 5),
    ]
    fh.write("k\trho1\trho2\tp\tb\tsequences\tcompletely_symmetric\tefficiency\tefficiency_CNBD4\n")
    for k, r1, r2, mix, p in cases:
        blocks = []
        for seq, m in mix:
            blocks += affine_blocks(seq, p) * m
        C = info_total(blocks, p, k, r1, r2)[0]
        off = C[~np.eye(p, dtype=bool)]
        cs = bool(np.ptp(np.diag(C)) < 1e-8 and np.ptp(off) < 1e-8)
        eff = np.trace(C) / len(blocks) / cstar(k, r1, r2)[1]
        desc = "+".join(f"{m}x{seq}" for seq, m in mix)
        fh.write(f"{k}\t{r1}\t{r2}\t{p}\t{len(blocks)}\t{desc}\t{cs}\t{eff:.4f}\t{efficiency(k, r1, r2):.4f}\n")
    pts = grid_points()
    fh.write("\nbest single sequence over grid\nk\tmin\tmedian\n")
    for k in KS:
        e = np.array([min_single(k, a, b).max() / cstar(k, a, b)[1] for a, b in pts])
        fh.write(f"{k}\t{e.min():.3f}\t{np.median(e):.3f}\n")


def robustness_grid(fh):
    pts = grid_points()
    fh.write("k\tmedian_all\tmin_all\targmin\tmin_weak\tworse_than_CNBD4_weak\tn_weak\n")
    for k in KS:
        d0 = optimal_design(k, 0.0, 0.0)[2]
        rows = []
        for a, b in pts:
            rows.append((a, b, design_value(d0, k, a, b) / cstar(k, a, b)[1], efficiency(k, a, b)))
        R = np.array(rows)
        W = R[(R[:, 1] >= -0.5 - 1e-9) & (np.abs(R[:, 0] / (1 - R[:, 1])) <= 0.5 + 1e-9)]
        i = int(np.argmin(R[:, 2]))
        fh.write(f"{k}\t{np.median(R[:, 2]):.3f}\t{R[:, 2].min():.3f}\t({R[i, 0]:.2f},{R[i, 1]:.2f})\t{W[:, 2].min():.3f}\t{int((W[:, 2] < W[:, 3]).sum())}\t{len(W)}\n")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    pts = grid_points()
    with Pool() as pool:
        grid_res = {k: (e, c) for k, e, c in pool.map(grid_job, [(k, pts) for k in KS])}
        with open(os.path.join(OUT_DIR, "table_optimal_designs.txt"), "w") as fh:
            table_optimal(fh)
        with open(os.path.join(OUT_DIR, "table_efficiency.txt"), "w") as fh:
            table_efficiency(fh, grid_res, len(pts))
        with open(os.path.join(OUT_DIR, "grid_summary.txt"), "w") as fh:
            table_corollary(fh, grid_res, pts)
        with open(os.path.join(OUT_DIR, "theorem_check.txt"), "w") as fh:
            theorem_check(fh)
        with open(os.path.join(OUT_DIR, "counterexample_cnbd2.txt"), "w") as fh:
            counterexample(fh)
        with open(os.path.join(OUT_DIR, "robustness.txt"), "w") as fh:
            robustness(fh)
        with open(os.path.join(OUT_DIR, "small_cnbd4_check.txt"), "w") as fh:
            small_designs_check(fh)
        with open(os.path.join(OUT_DIR, "exact_designs.txt"), "w") as fh:
            exact_designs(fh)
        with open(os.path.join(OUT_DIR, "robustness_grid.txt"), "w") as fh:
            robustness_grid(fh)
        if "--no-figures" not in sys.argv:
            figures(pool)


if __name__ == "__main__":
    main()
