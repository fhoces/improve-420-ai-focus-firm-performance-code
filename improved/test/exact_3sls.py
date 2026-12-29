"""Diagnostic added by the second check (29 December 2026): our 3SLS and the tests' direct textbook formula, each
against the same formula computed at 50 digits (mpmath). It tells rounding from a real difference in the estimator.
Not a pass or fail check: the gap it explains was seen before it was written.

Usage: python3 test/exact_3sls.py <made-up inputs folder, as written by test/make_fake.py>     (about two minutes)
Writes test/RESULTS-exact.txt.
Only an orthonormal basis of the instruments is computed in float64 (after exact power-of-two scalings); the 2SLS
residuals, Sigma and the 3SLS solve are computed at 50 digits."""
import os
import sys

import mpmath as mp
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
sys.path.insert(0, HERE)
import chain  # noqa: E402
import run_tests  # noqa: E402

mp.mp.dps = 50


def exact_3sls(blocks, Z):
    p2 = lambda M: 2.0 ** np.round(np.log2(np.sqrt((M ** 2).mean(axis=0))))  # noqa: E731
    Zm = np.asarray(Z, float)
    Q, _ = np.linalg.qr(Zm / p2(Zm))
    Xs = [np.asarray(X, float) for _, _, X in blocks]
    cx = [p2(X) for X in Xs]
    Xs = [X / c for X, c in zip(Xs, cx)]
    ys = [y for _, y, _ in blocks]
    n, J = len(ys[0]), len(Xs)
    M = lambda A: mp.matrix(A.tolist())  # noqa: E731
    Xt = [M(Q.T @ X) for X in Xs]
    yt = [M((Q.T @ y).reshape(-1, 1)) for y in ys]
    E = []
    for j in range(J):
        b2 = mp.lu_solve(Xt[j].T * Xt[j], Xt[j].T * yt[j])
        E.append(M(ys[j].reshape(-1, 1)) - M(Xs[j]) * b2)
    S = mp.matrix(J, J)
    for a in range(J):
        for b in range(a, J):
            S[a, b] = S[b, a] = mp.fsum(E[a][i] * E[b][i] for i in range(n)) / n
    Si = mp.inverse(S)
    ks = [X.cols for X in Xt]
    off = [int(v) for v in np.cumsum([0] + ks)]
    A = mp.matrix(off[-1], off[-1])
    c = mp.matrix(off[-1], 1)
    for a in range(J):
        for b in range(J):
            blk = (Xt[a].T * Xt[b]) * Si[a, b]
            for r in range(ks[a]):
                for q in range(ks[b]):
                    A[off[a] + r, off[b] + q] = blk[r, q]
        v = mp.matrix(ks[a], 1)
        for b in range(J):
            v += (Xt[a].T * yt[b]) * Si[a, b]
        for r in range(ks[a]):
            c[off[a] + r] = v[r]
    V = mp.inverse(A)
    bb = V * c
    coef = np.array([float(bb[i]) for i in range(off[-1])]) / np.concatenate(cx)
    se = np.array([float(mp.sqrt(V[i, i])) for i in range(off[-1])]) / np.concatenate(cx)
    return coef, se


def direct(blocks, Z, sigma, colscale):
    """The tests' direct route (test/run_tests.py, chk_against_direct), returning its numbers."""
    Zm = Z.values
    Xr = [x.values for _, _, x in blocks]
    cs = [np.sqrt((x ** 2).mean(axis=0)) if colscale else np.ones(x.shape[1]) for x in Xr]
    Xr = [x / c for x, c in zip(Xr, cs)]
    ys = [y for _, y, _ in blocks]
    PX = [Zm @ np.linalg.lstsq(Zm, x, rcond=None)[0] for x in Xr]
    Si = np.linalg.inv(sigma)
    off = np.r_[0, np.cumsum([x.shape[1] for x in Xr])]
    A = np.zeros((off[-1], off[-1]))
    c = np.zeros(off[-1])
    for i in range(len(blocks)):
        for j in range(len(blocks)):
            A[off[i]:off[i + 1], off[j]:off[j + 1]] = Si[i, j] * (Xr[i].T @ PX[j])
            c[off[i]:off[i + 1]] += Si[i, j] * (PX[i].T @ ys[j])
    D = 1 / np.sqrt(np.diag(A))
    V = np.linalg.inv(A * np.outer(D, D)) * np.outer(D, D)
    cv = np.concatenate(cs)
    return (V @ c) / cv, np.sqrt(np.diag(V)) / cv


def main(fake):
    s = chain.load_settings()
    terms = chain.read_terms(os.path.join(fake, "MOESM1_ESM.docx"))
    funda = pd.read_csv(os.path.join(fake, "funda.csv"), dtype={"gvkey": str})
    slist = pd.read_csv(os.path.join(fake, "sample_firm_years.csv"), dtype={"gvkey": str})
    ranges = chain.read_ff12(os.path.join(fake, "Siccodes12.txt"))
    _, ai = chain.build_ai(os.path.join(fake, "tenk"), terms, s)
    d = chain.assemble(chain.build_panel(funda, ranges, s), chain.link_ai(ai, funda, s), slist, s)
    blocks, Z = chain.design(d, s)
    res, info = chain.three_sls(blocks, Z)
    ec, es = exact_3sls(blocks, Z)
    gap = lambda b, se: (np.max(np.abs(b - ec) / es), np.max(np.abs(se / es - 1)))  # noqa: E731
    lines = ["diagnostic (second check): our 3SLS against the same formula at 50 digits\t"
             "%d coefficients; max gap coef %.1e s.e., max relative gap se %.1e" % ((len(ec),) + gap(res["coef"].values, res["se"].values))]
    for cs, label in ((False, "raw units"), (True, "columns scaled")):
        lines.append("diagnostic (second check): the tests' direct formula (%s) against the same formula at 50 digits\t"
                     "%d coefficients; max gap coef %.1e s.e., max relative gap se %.1e"
                     % ((label, len(ec)) + gap(*direct(blocks, Z, info["sigma"], cs))))
    lm = run_tests.lm_3sls(blocks, Z)
    m = res[["equation", "variable"]].merge(lm, on=["equation", "variable"], how="left")
    lines.append("diagnostic (second check): linearmodels IV3SLS (rescaled inputs) against the same formula at 50 digits\t"
                 "%d coefficients; max gap coef %.1e s.e., max relative gap se %.1e" % ((len(ec),) + gap(m["coef"].values, m["se"].values)))
    with open(os.path.join(HERE, "RESULTS-exact.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1])
