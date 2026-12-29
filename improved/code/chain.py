"""Chain from 10-K submission files and a Compustat-style firm-year file to the ten-equation 3SLS system of
Mishra, Ewing and Cooper (2022), Tables 7 and 8. Written by the census project from the paper; never run on the
authors' data. Every open choice is read from settings.json; the AI terms are read from the paper's supplement."""
import html
import json
import os
import re
import warnings
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

CONTROLS = ["size", "growth", "lev", "liquidity", "tangible", "intangible", "risk", "hhi"]
ENDOG_LAGGED = ["ai", "adv_at", "ln_emp", "sale_at", "sale_emp", "ni_sale", "ni_sga30", "ni_emp"]


def load_settings(path=None):
    with open(path or os.path.join(HERE, "settings.json")) as f:
        raw = json.load(f)
    return {k: v["value"] for k, v in raw.items() if not k.startswith("_")}


# ---------------------------------------------------------------- inputs read at run time
def _docx_text(fragment):
    return "".join(re.findall(r"<w:t(?: [^>]*)?>([^<]*)</w:t>", fragment))


def read_terms(docx_path):
    """The AI terms of Internet Appendix III: the cells of the one table between the headings III and IV."""
    x = zipfile.ZipFile(docx_path).read("word/document.xml").decode("utf-8")
    paras = [(m.start(), _docx_text(m.group(0)).strip()) for m in re.finditer(r"<w:p[ >].*?</w:p>", x, flags=re.S)]
    start = [p for p, t in paras if t == "Internet Appendix III"]
    end = [p for p, t in paras if t == "Internet Appendix IV"]
    if len(start) != 1 or len(end) != 1:
        raise SystemExit("STOP: Internet Appendix III not found in the supplement")
    seg = x[start[0]:end[0]]
    if seg.count("<w:tbl>") != 1:
        raise SystemExit("STOP: expected one table in Internet Appendix III")
    cells = [html.unescape(_docx_text(c)).strip() for c in re.findall(r"<w:tc>.*?</w:tc>", seg, flags=re.S)]
    terms = [c for c in cells if c]
    if len({t.lower() for t in terms}) != len(terms):
        raise SystemExit("STOP: duplicate AI terms in the supplement")
    return terms


def read_ff12(path):
    """Fama-French 12 industries from Siccodes12.txt: list of (code, lo, hi). Unlisted SIC = 12 (Other)."""
    rng, code = [], None
    for line in open(path, encoding="latin-1"):
        m = re.match(r"^\s*(\d+)\s+\S+\s+", line)
        r = re.match(r"^\s*(\d{4})-(\d{4})", line)
        if r:
            rng.append((code, int(r.group(1)), int(r.group(2))))
        elif m:
            code = int(m.group(1))
    if not rng:
        raise SystemExit("STOP: no SIC ranges read from " + path)
    return rng


def ff12_of(sic, ranges):
    if pd.isna(sic):
        return np.nan
    s = int(sic)
    for code, lo, hi in ranges:
        if lo <= s <= hi:
            return code
    return 12


# ---------------------------------------------------------------- 10-K text
def _hdr(text, key):
    m = re.search(key + r":\s*([^\r\n]+)", text)
    return m.group(1).strip() if m else None


def parse_submission(text):
    head = text.split("<DOCUMENT>", 1)[0]
    docs = []
    for d in re.findall(r"<DOCUMENT>(.*?)</DOCUMENT>", text, flags=re.S):
        t = re.search(r"<TYPE>([^\r\n<]+)", d)
        docs.append(((t.group(1).strip().upper() if t else ""), d))
    cik = _hdr(head, "CENTRAL INDEX KEY")
    return {
        "form": _hdr(head, "CONFORMED SUBMISSION TYPE"),
        "cik": int(cik) if cik else None,
        "period": _hdr(head, "CONFORMED PERIOD OF REPORT"),
        "filed": _hdr(head, "FILED AS OF DATE"),
        "accession": _hdr(head, "ACCESSION NUMBER"),
        "docs": docs,
    }


def clean_text(docs, form, s):
    keep = []
    for typ, body in docs:
        if any(typ == d or typ.startswith(d + ".") for d in s["drop_doc_types"]):
            continue
        if s["documents"] == "main_only" and typ != form:
            continue
        m = re.search(r"<TEXT>(.*?)</TEXT>", body, flags=re.S)  # SGML lines (TYPE, FILENAME) are not text
        keep.append(m.group(1) if m else "")
    txt = "\n".join(keep)
    txt = re.sub(r"(?ms)^begin \d{3} \S+$.*?^end$", " ", txt)  # uuencoded blocks
    txt = re.sub(r"<[^>]*>", " ", txt)
    return html.unescape(txt)


WORD = re.compile(r"[A-Za-z]+(?:['\u2019-][A-Za-z]+)*")


def term_patterns(terms, s):
    flags = re.IGNORECASE if s["term_case_insensitive"] else 0
    pats = []
    for t in terms:
        body = r"\s+".join(re.escape(w) for w in t.strip().split())
        pats.append(re.compile(r"(?<![A-Za-z0-9])" + body + r"(?![A-Za-z0-9])", flags))
    return pats


def count_ai(text, pats, s):
    words = len(WORD.findall(text))
    if s["term_overlap"] == "independent":
        n = sum(len(p.findall(text)) for p in pats)
    else:  # longest match first, no double counting
        alt = sorted((p.pattern for p in pats), key=len, reverse=True)
        n = len(re.findall("|".join("(?:%s)" % a for a in alt), text, flags=pats[0].flags))
    return n, words


def build_ai(tenk_dir, terms, s):
    pats = term_patterns(terms, s)
    rows = []
    for fn in sorted(os.listdir(tenk_dir)):
        if not fn.endswith(".txt"):
            continue
        with open(os.path.join(tenk_dir, fn), encoding="utf-8", errors="replace") as f:
            sub = parse_submission(f.read())
        rows.append({"file": fn, "form": sub["form"], "cik": sub["cik"], "period": sub["period"],
                     "filed": sub["filed"], "accession": sub["accession"],
                     "_docs": sub["docs"]})
    allf = pd.DataFrame(rows)
    if allf.empty:
        raise SystemExit("STOP: no 10-K submission files in " + tenk_dir)
    fdate = pd.to_datetime(allf["filed"], format="%Y%m%d")
    keep = allf["form"].isin(s["forms"]) & (fdate >= s["filed_from"]) & (fdate <= s["filed_to"])
    out = allf[keep].copy()
    counts = [count_ai(clean_text(d, f, s), pats, s) for d, f in zip(out["_docs"], out["form"])]
    out["ai_count"] = [c[0] for c in counts]
    out["words"] = [c[1] for c in counts]
    out["ai_focus"] = 100.0 * out["ai_count"] / out["words"].where(out["words"] > 0)
    return allf.drop(columns="_docs"), out.drop(columns="_docs")


def link_ai(ai, funda, s):
    """CIK and period of report matched to Compustat cik and datadate (same year and month)."""
    a = ai.copy()
    a["ym"] = a["period"].str[:6]
    f = funda[["gvkey", "fyear", "cik", "datadate"]].dropna(subset=["cik"]).copy()
    f["cik"] = f["cik"].astype(int)
    f["ym"] = pd.to_datetime(f["datadate"]).dt.strftime("%Y%m")
    m = a.merge(f, on=["cik", "ym"], how="inner")
    m = m.sort_values(["gvkey", "fyear", "filed"])
    m = m.drop_duplicates(["gvkey", "fyear"], keep="last" if s["duplicate_filing"] == "last_filed" else "first")
    return m[["gvkey", "fyear", "accession", "ai_count", "words", "ai_focus"]]


# ---------------------------------------------------------------- firm-year variables
def _ratio(a, b):
    return a / b.where(b > 0)


def _lagged(df, col, k=1):
    """Value of col for the same gvkey at fyear - k exactly (gaps give a blank)."""
    l = df[["gvkey", "fyear", col]].copy()
    l["fyear"] = l["fyear"] + k
    return df[["gvkey", "fyear"]].merge(l, on=["gvkey", "fyear"], how="left")[col].values


def hhi(funda, ranges, s):
    f = funda[funda["sale"] > 0].copy()
    f["sic_use"] = f["sich"].where(f["sich"].notna(), f["sic"])
    lvl = s["hhi_level"]
    if lvl == "ff12":
        f["ind"] = f["sic_use"].map(lambda x: ff12_of(x, ranges))
    else:
        div = {"sic2": 100, "sic3": 10, "sic4": 1}[lvl]
        f["ind"] = (f["sic_use"].astype(float) // div)
    f = f.dropna(subset=["ind"])
    f["share"] = f["sale"] / f.groupby(["ind", "fyear"])["sale"].transform("sum")
    h = (f["share"] ** 2).groupby([f["ind"], f["fyear"]]).sum().rename("hhi").reset_index()
    return f[["gvkey", "fyear", "ind"]].merge(h, on=["ind", "fyear"])[["gvkey", "fyear", "hhi"]]


def build_panel(funda, ranges, s):
    f = funda.copy()
    if f.duplicated(["gvkey", "fyear"]).any():
        raise SystemExit("STOP: the firm-year file has duplicate gvkey and fyear")
    f = f.sort_values(["gvkey", "fyear"]).reset_index(drop=True)
    xrd = f["xrd"].fillna(0) if s["xrd_missing_zero"] else f["xrd"]
    xad = f["xad"].fillna(0) if s["xad_missing_zero"] else f["xad"]
    sga30 = 0.3 * (f["xsga"] - xrd)
    intan_part = f["intan"] - _lagged(f, "intan") if s["intangible_intan"] == "change" else f["intan"]
    p = f[["gvkey", "fyear"]].copy()
    p["sic_use"] = f["sich"].where(f["sich"].notna(), f["sic"])
    p["ff12"] = p["sic_use"].map(lambda x: ff12_of(x, ranges))
    p["size"] = np.log(f["at"].where(f["at"] > 0))
    p["growth"] = _ratio(f["prcc_f"] * f["csho"], f["ceq"])
    p["lev"] = _ratio(f["dlc"] + f["dltt"], f["at"])
    p["liquidity"] = _ratio(f["che"], f["at"])
    p["tangible"] = _ratio(f["ppegt"], f["at"])
    p["intangible"] = _ratio(sga30 + intan_part + xrd, f["at"])
    eps = [f["epspx"].values] + [_lagged(f, "epspx", k) for k in range(1, s["risk_window"])]
    E = np.column_stack(eps)
    nobs = np.isfinite(E).sum(axis=1)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sd = np.nanstd(E, axis=1, ddof=1)
    p["risk"] = np.where(nobs >= s["risk_min_obs"], sd, np.nan)
    p["adv_at"] = _ratio(xad, f["at"])
    p["ln_emp"] = np.log(f["emp"].where(f["emp"] > 0))
    p["sale_at"] = _ratio(f["sale"], f["at"])
    p["sale_emp"] = _ratio(f["sale"], f["emp"])
    p["ni_sale"] = _ratio(f["ib"], f["sale"])
    p["ni_sga30"] = _ratio(f["ib"], sga30)
    p["ni_emp"] = _ratio(f["ib"], f["emp"])
    p = p.merge(hhi(funda, ranges, s), on=["gvkey", "fyear"], how="left")
    return p


def add_lags(panel, cols):
    p = panel.copy()
    for c in cols:
        p["L_" + c] = _lagged(p, c)
    return p


# ---------------------------------------------------------------- system
def equations(s):
    no_hhi = [c for c in CONTROLS if c != "hhi"]
    no_lev_risk = [c for c in CONTROLS if c not in ("lev", "risk")]
    eqs = [
        ("1_adv_at", "adv_at", ["ai"] + no_hhi),
        ("2_ln_emp", "ln_emp", ["ai"] + CONTROLS),
        ("3_sale_at", "sale_at", ["ln_emp", "adv_at", "ai"] + CONTROLS),
        ("4_sale_emp", "sale_emp", ["sale_at", "ai"] + CONTROLS),
        ("5_ni_sga30", "ni_sga30", ["sale_emp", "ai"] + CONTROLS),
        ("6_ni_sale", "ni_sale", ["sale_emp", "ai"] + CONTROLS),
        ("7_ni_emp", "ni_emp", ["sale_emp", "ai"] + CONTROLS),
        ("8_ai", "ai", ["ni_emp"] + no_lev_risk),
        ("9_ai", "ai", ["ni_sale"] + no_lev_risk),
        ("10_ai", "ai", ["ni_sga30"] + no_lev_risk),
    ]
    return eqs


def lag_list(s):
    return ENDOG_LAGGED if s["n_lags"] == 8 else [c for c in ENDOG_LAGGED if c != "ln_emp"]


def dummies(df):
    ind = pd.get_dummies(df["ff12"].astype(int), prefix="ind", dtype=float)
    yr = pd.get_dummies(df["fyear"].astype(int), prefix="yr", dtype=float)
    ind = ind.iloc[:, 1:]
    yr = yr.iloc[:, 1:]
    return pd.concat([ind, yr], axis=1)


def assemble(panel, ai_fy, sample_list, s):
    d = panel.merge(ai_fy[["gvkey", "fyear", "ai_focus"]], on=["gvkey", "fyear"], how="left")
    d["ai"] = d["ai_focus"] * s["ai_scale"]
    d = add_lags(d, ENDOG_LAGGED)
    if s["sample_route"] == "list":
        if sample_list is None:
            raise SystemExit("STOP: the authors' firm-year list is missing (sample_firm_years.csv). "
                             "The paper does not state the route from all 10-K filings to its sample. "
                             "Set sample_route to all_complete only for a diagnostic run of ours.")
        d = d.merge(sample_list[["gvkey", "fyear"]].drop_duplicates(), on=["gvkey", "fyear"], how="inner")
    need = sorted(set(ENDOG_LAGGED + CONTROLS + ["L_" + c for c in lag_list(s)] + ["ff12"]))
    d = d.dropna(subset=need).reset_index(drop=True)
    return d


def design(d, s):
    D = dummies(d)
    exog = pd.concat([pd.DataFrame({"const": np.ones(len(d))}), d[CONTROLS].reset_index(drop=True),
                      D.reset_index(drop=True)], axis=1)
    Z = pd.concat([exog, d[["L_" + c for c in lag_list(s)]].reset_index(drop=True)], axis=1)
    Z = Z.loc[:, Z.std(ddof=0).gt(0) | (Z.columns == "const")]
    blocks = []
    for name, y, rhs in equations(s):
        X = pd.concat([d[rhs].reset_index(drop=True), exog[["const"] + list(D.columns)]], axis=1)
        X = X.loc[:, X.std(ddof=0).gt(0) | (X.columns == "const")]
        blocks.append((name, d[y].values.astype(float), X))
    return blocks, Z


def three_sls(blocks, Z, dfk=False):
    """3SLS with one instrument set common to all equations (Zellner and Theil; Stata reg3 defaults).
    Computed on equilibrated data (each regressor scaled to unit root mean square, each equation by the standard
    deviation of its 2SLS residuals); the estimator is the same, the arithmetic is better conditioned when the
    variables differ in scale by many orders of magnitude (ADV/Asset against Sales/Emp)."""
    Zm = np.asarray(Z, float)
    Zm = Zm / np.sqrt((Zm ** 2).mean(axis=0))
    Q, _ = np.linalg.qr(Zm)
    n = Zm.shape[0]
    Xraw = [np.asarray(X, float) for _, _, X in blocks]
    cs = [np.sqrt((X ** 2).mean(axis=0)) for X in Xraw]
    Xs = [X / c for X, c in zip(Xraw, cs)]
    ys = [y for _, y, _ in blocks]
    Xh = [Q @ (Q.T @ X) for X in Xs]
    b2 = [np.linalg.lstsq(xh, y, rcond=None)[0] for xh, y in zip(Xh, ys)]
    E = np.column_stack([y - X @ b for y, X, b in zip(ys, Xs, b2)])
    S = E.T @ E
    if dfk:
        k = np.array([X.shape[1] for X in Xs])
        S = S / np.sqrt(np.outer(n - k, n - k))
    else:
        S = S / n
    dsd = np.sqrt(np.diag(S))
    R = S / np.outer(dsd, dsd)
    Ri = np.linalg.inv(R)
    m = len(blocks)
    ks = [X.shape[1] for X in Xs]
    off = np.concatenate([[0], np.cumsum(ks)])
    A = np.zeros((off[-1], off[-1]))
    c = np.zeros(off[-1])
    for i in range(m):  # unknowns of equation i are its coefficients divided by dsd[i]
        for j in range(m):
            A[off[i]:off[i + 1], off[j]:off[j + 1]] = Ri[i, j] * (Xh[i].T @ Xh[j])
            c[off[i]:off[i + 1]] += Ri[i, j] * (Xh[i].T @ (ys[j] / dsd[j]))
    Vs = np.linalg.inv(A)
    bs = np.linalg.solve(A, c)
    scale = np.concatenate([np.full(k, dsd[i]) / cs[i] for i, k in enumerate(ks)])
    b = bs * scale
    V = Vs * np.outer(scale, scale)
    res = []
    for i, (name, y, X) in enumerate(blocks):
        bi = b[off[i]:off[i + 1]]
        se = np.sqrt(np.diag(V)[off[i]:off[i + 1]])
        u = y - Xraw[i] @ bi
        r2 = 1 - (u @ u) / ((y - y.mean()) @ (y - y.mean()))
        for col, coef, s_ in zip(X.columns, bi, se):
            res.append({"equation": name, "variable": col, "coef": coef, "se": s_, "n": n, "r2": r2})
    return pd.DataFrame(res), {"b2sls": [bb / cc for bb, cc in zip(b2, cs)], "sigma": S}


def two_sls_one(block, Z):
    """2SLS of one equation (diagnostic and test use), classical standard errors."""
    name, y, X = block
    Zm, Xm = np.asarray(Z, float), np.asarray(X, float)
    Q, _ = np.linalg.qr(Zm)
    Xh = Q @ (Q.T @ Xm)
    A = np.linalg.inv(Xh.T @ Xh)
    b = A @ Xh.T @ y
    u = y - Xm @ b
    se = np.sqrt(np.diag(A) * (u @ u) / len(y))
    return pd.DataFrame({"variable": X.columns, "coef": b, "se": se})


def estimate(d, s):
    blocks, Z = design(d, s)
    if s["system"] == "ten":
        r, _ = three_sls(blocks, Z, s["sigma_dfk"])
        r["system"] = "ten"
        return r
    out = []
    for k in (7, 8, 9):
        r, _ = three_sls(blocks[:7] + [blocks[k]], Z, s["sigma_dfk"])
        r["system"] = "eqs1-7+" + blocks[k][0]
        out.append(r)
    return pd.concat(out)
