"""Tests on made-up files, with planted errors that must fail. Run with the venv that has linearmodels:
    venv/bin/python test/run_tests.py <public inputs folder>     (writes test/RESULTS.txt)
Every check here is written apart from code/chain.py (plain loops, n-gram counts, an independent 3SLS)."""
import copy
import json
import math
import os
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
sys.path.insert(0, HERE)
import chain  # noqa: E402
import make_fake  # noqa: E402
import compare  # noqa: E402
from linearmodels.system import IV3SLS  # noqa: E402

LINES = []


def log(name, ours, other, ok, expect_ok=True):
    res = "passed" if ok == expect_ok else "FAILED"
    tag = "" if expect_ok else " [planted error: the check must fail]"
    LINES.append("%s%s\t%s\t%s\t%s" % (name, tag, ours, other, res))
    print(LINES[-1], flush=True)
    return ok


# ------------------------------------------------------------------ independent checks
def chk_filings(ai, truth):
    t = truth.set_index("accession")
    a = ai.set_index("accession")
    common = a.index.intersection(t.index)
    bad = int(((a.loc[common, "words"] != t.loc[common, "words"]) |
               (a.loc[common, "ai_count"] != t.loc[common, "ai_count"])).sum())
    return bad == 0 and len(common) == len(a), "%d filings, %d differ" % (len(a), bad)


def chk_link(ai_fy, truth_fy):
    m = ai_fy.merge(truth_fy, on=["gvkey", "fyear"], how="outer", suffixes=("", "_t"), indicator=True)
    both = m["_merge"] == "both"
    diff = (m.loc[both, "ai_focus"] - m.loc[both, "ai_focus_t"]).abs().max()
    ok = bool(both.all()) and diff < 1e-12
    return ok, "%d firm-years, %d unmatched, max diff %.2e" % (len(m), int((~both).sum()), diff if both.any() else -1)


def chk_lags(d, panel, ai_fy):
    look = {(g, y): r for g, y, r in zip(panel["gvkey"], panel["fyear"], panel.to_dict("records"))}
    for g, y, a in zip(ai_fy["gvkey"], ai_fy["fyear"], ai_fy["ai_focus"]):
        if (g, y) in look:
            look[(g, y)] = dict(look[(g, y)], ai=1000 * a)
    bad = 0
    for row in d.to_dict("records"):
        prev = look.get((row["gvkey"], row["fyear"] - 1))
        for c in chain.ENDOG_LAGGED:
            want = prev.get(c, np.nan) if prev is not None else np.nan
            got = row["L_" + c]
            if pd.isna(want) != pd.isna(got) or (not pd.isna(want) and not math.isclose(want, got, rel_tol=1e-12, abs_tol=1e-15)):
                bad += 1
    return bad == 0, "%d rows, %d lag values differ" % (len(d), bad)


def chk_hhi(funda, panel):
    tot, sq = {}, {}
    sic3 = {}
    for r in funda.to_dict("records"):
        if not (r["sale"] > 0):
            continue
        sic = r["sich"] if not pd.isna(r["sich"]) else r["sic"]
        k = (int(sic) // 10, r["fyear"])
        sic3[(r["gvkey"], r["fyear"])] = k
        tot[k] = tot.get(k, 0) + r["sale"]
    for r in funda.to_dict("records"):
        if r["sale"] > 0:
            k = sic3[(r["gvkey"], r["fyear"])]
            sq[k] = sq.get(k, 0) + (r["sale"] / tot[k]) ** 2
    bad = 0
    for g, y, h in zip(panel["gvkey"], panel["fyear"], panel["hhi"]):
        k = sic3.get((g, y))
        if k is None:
            bad += 0 if pd.isna(h) else 1
        elif not math.isclose(sq[k], h, rel_tol=1e-10):
            bad += 1
    return bad == 0, "%d firm-years, %d differ" % (len(panel), bad)


def chk_vars(funda, panel):
    F = {(r["gvkey"], r["fyear"]): r for r in funda.to_dict("records")}
    nz = lambda x: 0.0 if pd.isna(x) else x  # noqa: E731
    pos = lambda num, den: num / den if (not pd.isna(den) and den > 0 and not pd.isna(num)) else np.nan  # noqa: E731
    bad, n = 0, 0
    for p in panel.to_dict("records"):
        r = F[(p["gvkey"], p["fyear"])]
        prev = F.get((p["gvkey"], p["fyear"] - 1))
        sga30 = 0.3 * (r["xsga"] - nz(r["xrd"]))
        d_int = r["intan"] - prev["intan"] if prev is not None else np.nan
        eps = [F.get((p["gvkey"], p["fyear"] - k), {}).get("epspx", np.nan) for k in range(4)]
        want = {
            "size": math.log(r["at"]) if r["at"] > 0 else np.nan,
            "growth": pos(r["prcc_f"] * r["csho"], r["ceq"]),
            "lev": pos(r["dlc"] + r["dltt"], r["at"]),
            "liquidity": pos(r["che"], r["at"]),
            "tangible": pos(r["ppegt"], r["at"]),
            "intangible": pos(sga30 + d_int + nz(r["xrd"]), r["at"]),
            "risk": float(np.std(eps, ddof=1)) if not any(pd.isna(e) for e in eps) else np.nan,
            "adv_at": pos(nz(r["xad"]), r["at"]),
            "ln_emp": math.log(r["emp"]) if not pd.isna(r["emp"]) and r["emp"] > 0 else np.nan,
            "sale_at": pos(r["sale"], r["at"]),
            "sale_emp": pos(r["sale"], r["emp"]),
            "ni_sale": pos(r["ib"], r["sale"]),
            "ni_sga30": pos(r["ib"], sga30),
            "ni_emp": pos(r["ib"], r["emp"]),
        }
        for k, w in want.items():
            n += 1
            g = p[k]
            if pd.isna(w) != pd.isna(g) or (not pd.isna(w) and not math.isclose(w, g, rel_tol=1e-9, abs_tol=1e-12)):
                bad += 1
    return bad == 0, "%d values, %d differ" % (n, bad)


def lm_3sls(blocks, Z, endog=chain.ENDOG_LAGGED, scaled=True):
    """Independent 3SLS: linearmodels IV3SLS, one instrument set for all equations. With scaled=True each y is
    divided by its standard deviation and each column of X and Z by its root mean square before the call (the
    estimator is unchanged; the numbers are mapped back), since raw ratios differ in scale by up to 1e7."""
    eqs, back = {}, {}
    zs = np.sqrt((Z ** 2).mean()) if scaled else pd.Series(1.0, index=Z.columns)
    Zs = Z / zs
    for name, y, X in blocks:
        sy = y.std() if scaled else 1.0
        cx = np.sqrt((X ** 2).mean()) if scaled else pd.Series(1.0, index=X.columns)
        Xs = X / cx
        endo = [c for c in X.columns if c in endog]
        exo = [c for c in X.columns if c not in endo]
        inst = [c for c in Zs.columns if c not in exo]
        eqs["e" + name] = {"dependent": pd.Series(y / sy, name="y_" + name), "exog": Xs[exo], "endog": Xs[endo],
                           "instruments": Zs[inst]}
        back[name] = (sy, cx)
    r = IV3SLS(eqs).fit(method="gls", cov_type="unadjusted", debiased=False)
    out = []
    for name, y, X in blocks:
        sy, cx = back[name]
        for c in X.columns:
            key = "e%s_%s" % (name, c)
            out.append({"equation": name, "variable": c, "coef": r.params[key] * sy / cx[c],
                        "se": r.std_errors[key] * sy / cx[c]})
    return pd.DataFrame(out)


def chk_against_lm(res, blocks, Z, endog=chain.ENDOG_LAGGED, scaled=True):
    lm = lm_3sls(blocks, Z, endog, scaled)
    m = res.merge(lm, on=["equation", "variable"], suffixes=("", "_lm"))
    rel = ((m["coef"] - m["coef_lm"]).abs() / m["se_lm"]).max()  # gap in standard errors
    rels = ((m["se"] - m["se_lm"]).abs() / m["se_lm"]).max()
    ok = len(m) == len(res) and rel < 1e-3 and rels < 1e-3
    return ok, "%d coefficients; max gap coef %.1e s.e., max relative gap se %.1e" % (len(m), rel, rels)


def chk_against_direct(res, blocks, Z, info, colscale=False):
    """Third route: the textbook formula, exact projections by least squares, Sigma from our 2SLS. In raw units, or
    with each regressor column divided by its root mean square (colscale=True, added after the raw route missed its
    tolerance by rounding; see log/frozen.txt)."""
    Zm = Z.values
    Xr = [x.values for _, _, x in blocks]
    cs = [np.sqrt((x ** 2).mean(axis=0)) if colscale else np.ones(x.shape[1]) for x in Xr]
    Xr = [x / c for x, c in zip(Xr, cs)]
    ys = [y for _, y, _ in blocks]
    PX = [Zm @ np.linalg.lstsq(Zm, x, rcond=None)[0] for x in Xr]
    Si = np.linalg.inv(info["sigma"])
    off = np.r_[0, np.cumsum([x.shape[1] for x in Xr])]
    A = np.zeros((off[-1], off[-1])); c = np.zeros(off[-1])
    for i in range(len(blocks)):
        for j in range(len(blocks)):
            A[off[i]:off[i + 1], off[j]:off[j + 1]] = Si[i, j] * (Xr[i].T @ PX[j])
            c[off[i]:off[i + 1]] += Si[i, j] * (PX[i].T @ ys[j])
    D = 1 / np.sqrt(np.diag(A))
    V = np.linalg.inv(A * np.outer(D, D)) * np.outer(D, D)
    b = V @ c
    cv = np.concatenate(cs)
    b = b / cv
    se = np.sqrt(np.diag(V)) / cv
    gap = float(np.max(np.abs(res["coef"].values - b) / se))
    rse = float(np.max(np.abs(res["se"].values / se - 1)))
    return gap < 1e-3 and rse < 1e-6, "%d coefficients; max gap coef %.1e s.e., max relative gap se %.1e" % (len(b), gap, rse)


def sim_system(n=20000, seed=3):
    """A linear three-equation system with known coefficients, two endogenous regressors and lagged instruments."""
    g = np.random.default_rng(seed)
    z1, z2, w = g.normal(size=n), g.normal(size=n), g.normal(size=n)
    u = g.multivariate_normal([0, 0, 0], [[1, .5, .3], [.5, 1, .4], [.3, .4, 1]], size=n)
    x1 = 0.8 * z1 + 0.3 * w + 0.5 * u[:, 1] + g.normal(size=n)
    x2 = 0.7 * z2 - 0.2 * w + 0.4 * u[:, 0] + g.normal(size=n)
    y1 = 1.0 + 2.0 * x1 + 0.5 * w + u[:, 0]
    y2 = -1.0 - 1.5 * x2 + 0.3 * w + u[:, 1]
    y3 = 0.5 + 0.7 * x1 + 0.9 * x2 + u[:, 2]
    c = np.ones(n)
    D = pd.DataFrame({"const": c, "w": w, "x1": x1, "x2": x2})
    Z = pd.DataFrame({"const": c, "w": w, "z1": z1, "z2": z2})
    blocks = [("s1", y1, D[["x1", "w", "const"]]), ("s2", y2, D[["x2", "w", "const"]]), ("s3", y3, D[["x1", "x2", "const"]])]
    true = {("s1", "x1"): 2.0, ("s1", "w"): 0.5, ("s1", "const"): 1.0, ("s2", "x2"): -1.5, ("s2", "w"): 0.3,
            ("s2", "const"): -1.0, ("s3", "x1"): 0.7, ("s3", "x2"): 0.9, ("s3", "const"): 0.5}
    return blocks, Z, true


def main(pub):
    s0 = chain.load_settings()
    work = tempfile.mkdtemp(prefix="t420-")
    fake = make_fake.main(pub, os.path.join(work, "fake"), 7)
    truth_f = pd.read_csv(os.path.join(fake, "_truth", "filings.csv"), dtype={"gvkey": str})
    truth_fy = pd.read_csv(os.path.join(fake, "_truth", "firmyear_ai.csv"), dtype={"gvkey": str})
    planted = json.load(open(os.path.join(fake, "_truth", "planted.json")))
    funda = pd.read_csv(os.path.join(fake, "funda.csv"), dtype={"gvkey": str})
    slist = pd.read_csv(os.path.join(fake, "sample_firm_years.csv"), dtype={"gvkey": str})
    ranges = chain.read_ff12(os.path.join(fake, "Siccodes12.txt"))
    targets = pd.read_csv(os.path.join(HERE, "targets.tsv"), sep="\t", dtype=str)

    LINES.append("check\tours\tcompared with\tresult")
    terms = chain.read_terms(os.path.join(fake, "MOESM1_ESM.docx"))
    log("AI terms read from the supplement = count printed in the paper", len(terms),
        targets.iloc[0]["n"], len(terms) == int(targets.iloc[0]["n"]))

    def pipeline(s, ai_pair=None):
        allf, ai = ai_pair or chain.build_ai(os.path.join(fake, "tenk"), terms, s)
        ai_fy = chain.link_ai(ai, funda, s)
        panel = chain.build_panel(funda, ranges, s)
        d = chain.assemble(panel, ai_fy, slist, s)
        return (allf, ai), ai_fy, panel, d

    base_ai, ai_fy, panel, d = pipeline(s0)
    kept_truth = truth_f[(truth_f["form"] == "10-K") & truth_f["filed"].astype(str).str[:4].astype(int).between(2005, 2019)]
    ok, msg = chk_filings(base_ai[1], kept_truth); log("AI count and words by filing = generator's n-gram count", msg, "truth", ok)
    ok, msg = chk_link(ai_fy, truth_fy); log("AI focus by firm-year = generator's (last 10-K filed)", msg, "truth", ok)
    log("no amended filing kept", int(base_ai[1]["form"].ne("10-K").sum()), 0, base_ai[1]["form"].eq("10-K").all())
    ok, msg = chk_vars(funda, panel); log("14 firm-year variables = plain-loop recomputation", msg, "recomputed", ok)
    ok, msg = chk_hhi(funda, panel); log("HHI by 3-digit SIC over the whole file = plain-loop recomputation", msg, "recomputed", ok)
    ok, msg = chk_lags(d, panel, ai_fy); log("lags = value of the same firm at fiscal year t-1", msg, "lookup", ok)
    blocks, Z = chain.design(d, s0)
    res, info = chain.three_sls(blocks, Z)
    ok, msg = chk_against_direct(res, blocks, Z, info); log("our 3SLS = textbook formula computed directly in raw units (ten equations)", msg, "direct", ok)
    ok, msg = chk_against_direct(res, blocks, Z, info, True); log("our 3SLS = textbook formula computed directly, columns scaled (added after the line above)", msg, "direct", ok)
    ok, msg = chk_against_lm(res, blocks, Z); log("our 3SLS = linearmodels IV3SLS on rescaled inputs (ten equations, made-up sample)", msg, "linearmodels 7.1", ok)
    ok, msg = chk_against_lm(res, blocks, Z, scaled=False)
    LINES.append("diagnostic, not a pass or fail: linearmodels on raw-scale inputs, same sample\t%s\t\t(see report)" % msg)
    sd = np.sqrt(np.diag(info["sigma"]))
    LINES.append("diagnostic: condition number of the residual correlation matrix (ten equations)\t%.3g\t\t" % np.linalg.cond(info["sigma"] / np.outer(sd, sd)))
    print(LINES[-1])
    m6 = res[(res.equation == "6_ni_sale") & (res.variable == "ai")].iloc[0]
    LINES.append("diagnostic: our 3SLS, equation (6), AI (made-up data, means nothing for the study)\t%.6f (se %.6f, n %d)\t\t" % (m6.coef, m6.se, m6.n))
    b2 = chain.two_sls_one(blocks[5], Z).set_index("variable").loc["ai"]
    log("recovery: 2SLS of equation (6) alone, planted coefficient within 4 s.e.", "%.6f (se %.6f)" % (b2["coef"], b2["se"]),
        planted["b_ai"], abs(b2["coef"] - planted["b_ai"]) < 4 * b2["se"])
    sb, sZ, true = sim_system()
    sr, _ = chain.three_sls(sb, sZ)
    worst = max(abs(r.coef - true[(r.equation, r.variable)]) / r.se for r in sr.itertuples())
    log("recovery: simulated 3-equation system, every coefficient within 4 s.e.", "max |t| %.2f" % worst, "known values", worst < 4)
    ok, msg = chk_against_lm(sr, sb, sZ, ["x1", "x2"]); log("our 3SLS = linearmodels IV3SLS (simulated system)", msg, "linearmodels 7.1", ok)
    try:
        chain.assemble(panel, ai_fy, None, s0)
        log("missing firm-year list stops the run", "ran", "stop", False)
    except SystemExit as e:
        log("missing firm-year list stops the run", "stopped", "stop", "firm-year list" in str(e))
    log("match rule: 9.8004 against printed 9.800", "", "", compare.match(9.8004, "9.800"))
    log("match rule: 9.7949 against printed 9.800 (inside 4 percent, wrong digits)", "", "", compare.match(9.7949, "9.800"), expect_ok=False)
    log("match rule: -9.800 against printed 9.800 (wrong direction)", "", "", compare.match(-9.8, "9.800"), expect_ok=False)

    # ---------------------------------------------------------------- planted errors (each must fail)
    s = copy.deepcopy(s0); s["forms"] = ["10-K", "10-K/A"]
    p_ai, p_fy, _, _ = pipeline(s)
    ok, msg = chk_link(p_fy, truth_fy); log("a. amended 10-K/A kept: AI by firm-year", msg, "truth", ok, expect_ok=False)

    def link_by_filing_year(ai, funda_, s_):
        a = ai.copy(); a["fyear"] = a["filed"].str[:4].astype(int)
        f = funda_[["gvkey", "fyear", "cik"]].dropna(subset=["cik"]).copy(); f["cik"] = f["cik"].astype(int)
        m = a.merge(f, on=["cik", "fyear"]).sort_values(["gvkey", "fyear", "filed"]).drop_duplicates(["gvkey", "fyear"], keep="last")
        return m[["gvkey", "fyear", "accession", "ai_count", "words", "ai_focus"]]
    ok, msg = chk_link(link_by_filing_year(base_ai[1], funda, s0), truth_fy)
    log("b. merge key fiscal year = filing year: AI by firm-year", msg, "truth", ok, expect_ok=False)

    orig = chain.count_ai
    chain.count_ai = lambda text, pats, s_: (sum(1 for p in pats if p.search(text)), len(chain.WORD.findall(text)))
    p_ai, _, _, _ = pipeline(s0)
    chain.count_ai = orig
    ok, msg = chk_filings(p_ai[1], kept_truth); log("c. distinct terms counted, not occurrences: AI by filing", msg, "truth", ok, expect_ok=False)

    def lag_by_row(p_, cols):
        p_ = p_.sort_values(["gvkey", "fyear"]).copy()
        for c in cols:
            p_["L_" + c] = p_.groupby("gvkey")[c].shift(1)
        return p_
    full = panel.merge(ai_fy[["gvkey", "fyear", "ai_focus"]], on=["gvkey", "fyear"], how="left")
    full["ai"] = full["ai_focus"] * s0["ai_scale"]
    ok, msg = chk_lags(chain.add_lags(full, chain.ENDOG_LAGGED), panel, ai_fy)
    log("lags on the whole panel (gaps give blanks)", msg, "lookup", ok)
    ok, msg = chk_lags(lag_by_row(full, chain.ENDOG_LAGGED), panel, ai_fy)
    log("d. lag by row order (gaps ignored), whole panel", msg, "lookup", ok, expect_ok=False)

    orig_h = chain.hhi
    insample = set(zip(slist["gvkey"], slist["fyear"]))
    chain.hhi = lambda f_, r_, s_: orig_h(f_[[(g, y) in insample for g, y in zip(f_["gvkey"], f_["fyear"])]], r_, s_)
    _, _, p_panel, _ = pipeline(s0, base_ai)
    chain.hhi = orig_h
    ok, msg = chk_hhi(funda, p_panel); log("e. HHI over the sample list only", msg, "recomputed", ok, expect_ok=False)

    orig_inv = np.linalg.inv
    def three_sls_identity(bl, Z_, dfk=False):
        np.linalg.inv = lambda M: np.eye(M.shape[0]) if M.shape[0] == len(bl) else orig_inv(M)
        try:
            return orig_3sls(bl, Z_, dfk)
        finally:
            np.linalg.inv = orig_inv
    orig_3sls = chain.three_sls
    p_res, _ = three_sls_identity(blocks, Z)
    ok, msg = chk_against_direct(p_res, blocks, Z, info); log("f. identity weight (2SLS) in place of Sigma^-1, against the direct formula", msg, "direct", ok, expect_ok=False)
    ok, msg = chk_against_lm(p_res, blocks, Z); log("f. identity weight (2SLS) in place of Sigma^-1", msg, "linearmodels 7.1", ok, expect_ok=False)

    s = copy.deepcopy(s0); s["drop_doc_types"] = ["GRAPHIC"]
    p_ai, _, _, _ = pipeline(s)
    ok, msg = chk_filings(p_ai[1], kept_truth); log("g. XBRL documents kept as text: AI by filing", msg, "truth", ok, expect_ok=False)

    with open(os.path.join(HERE, "RESULTS.txt"), "w") as f:
        f.write("\n".join(LINES) + "\n")
    n_fail = sum(1 for l in LINES[1:] if l.endswith("FAILED"))
    print("%d checks, %d FAILED" % (len(LINES) - 1, n_fail))
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main(sys.argv[1])
