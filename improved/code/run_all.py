"""One command: python3 code/run_all.py <inputs folder> [--out <folder>] [--settings <file>] [--set key=value ...]

The inputs folder holds:
  MOESM1_ESM.docx          the paper's supplement (public; the AI terms of Internet Appendix III are read from it)
  Siccodes12.txt           Fama-French 12 industries (public, Kenneth French data library)
  tenk/                    10-K full submission files from EDGAR (public), one .txt per filing
  funda.csv                Compustat Fundamentals Annual extract (licensed), columns listed in log/frozen.txt
  sample_firm_years.csv    the authors' firm-year list (gvkey, fyear): not published; required unless
                           sample_route=all_complete (a diagnostic run of ours)
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chain  # noqa: E402

FUNDA_COLS = ["gvkey", "datadate", "fyear", "cik", "sich", "sic", "at", "sale", "ib", "emp", "xad", "xsga", "xrd",
              "intan", "ppegt", "che", "dlc", "dltt", "prcc_f", "csho", "ceq", "epspx"]


def need(path, what):
    if not os.path.exists(path):
        raise SystemExit("STOP: missing input %s (%s)" % (path, what))
    return path


def run(inp, out, s):
    os.makedirs(out, exist_ok=True)
    terms = chain.read_terms(need(os.path.join(inp, "MOESM1_ESM.docx"), "paper supplement"))
    ranges = chain.read_ff12(need(os.path.join(inp, "Siccodes12.txt"), "Fama-French 12 SIC ranges"))
    funda = pd.read_csv(need(os.path.join(inp, "funda.csv"), "Compustat firm-year file"), dtype={"gvkey": str})
    miss = [c for c in FUNDA_COLS if c not in funda.columns]
    if miss:
        raise SystemExit("STOP: firm-year file lacks columns " + ", ".join(miss))
    sl = os.path.join(inp, "sample_firm_years.csv")
    sample_list = pd.read_csv(sl, dtype={"gvkey": str}) if os.path.exists(sl) else None
    if s["sample_route"] == "list" and sample_list is None:
        raise SystemExit("STOP: the authors' firm-year list is missing (sample_firm_years.csv). The paper does not "
                         "state the route from all 10-K filings to its sample. Set sample_route=all_complete only "
                         "for a diagnostic run of ours.")
    allf, ai = chain.build_ai(need(os.path.join(inp, "tenk"), "10-K submission files"), terms, s)
    ai_fy = chain.link_ai(ai, funda, s)
    panel = chain.build_panel(funda, ranges, s)
    d = chain.assemble(panel, ai_fy, sample_list, s)
    res = chain.estimate(d, s)
    blocks, Z = chain.design(d, s)
    _, info = chain.three_sls(blocks, Z, s["sigma_dfk"])
    sd = np.sqrt(np.diag(info["sigma"]))
    cond_r = float(np.linalg.cond(info["sigma"] / np.outer(sd, sd)))

    ai.to_csv(os.path.join(out, "ai_by_filing.csv"), index=False)
    res.to_csv(os.path.join(out, "results.tsv"), sep="\t", index=False, float_format="%.6f")
    flow = [("submission files read", len(allf)),
            ("kept: form and filing window", len(ai)),
            ("linked to a firm-year (one per gvkey and fyear)", len(ai_fy)),
            ("firm-years in the firm-year file", len(funda)),
            ("firm-years in the authors' list" if sample_list is not None else "authors' list: not given", 0 if sample_list is None else len(sample_list)),
            ("estimation sample (all variables and lags present)", len(d))]
    pd.DataFrame(flow, columns=["step", "count"]).to_csv(os.path.join(out, "sample_flow.tsv"), sep="\t", index=False)

    checks = []
    def chk(name, a, b, ok):
        checks.append((name, a, b, "passed" if ok else "FAILED"))
    chk("AI terms read from Internet Appendix III, all distinct", len(terms), len({t.lower() for t in terms}),
        len(terms) == len({t.lower() for t in terms}))
    chk("no amended filing among kept filings", int(ai["form"].str.contains("/A").sum()), 0,
        not ai["form"].str.contains("/A").any())
    chk("one AI value per gvkey and fyear", int(ai_fy.duplicated(["gvkey", "fyear"]).sum()), 0,
        not ai_fy.duplicated(["gvkey", "fyear"]).any())
    chk("AI focus within 0 and 100 percent", round(float(ai["ai_focus"].min()), 6), round(float(ai["ai_focus"].max()), 6),
        bool(ai["ai_focus"].between(0, 100).all()))
    ns = res.groupby("system")["n"].nunique()
    chk("one common sample across equations", int(res["n"].iloc[0]), len(d), bool((ns == 1).all()) and int(res["n"].iloc[0]) == len(d))
    neq = res.groupby("system")["equation"].nunique()
    chk("equations estimated per system", int(neq.iloc[0]), 10 if s["system"] == "ten" else 8,
        int(neq.iloc[0]) == (10 if s["system"] == "ten" else 8))
    with open(os.path.join(out, "checks.txt"), "w") as f:
        f.write("check\tours\tcompared with\tresult\n")
        for c in checks:
            f.write("%s\t%s\t%s\t%s\n" % c)

    m = res[(res["equation"] == "6_ni_sale") & (res["variable"] == "ai")].iloc[0]
    with open(os.path.join(out, "main.txt"), "w") as f:
        f.write("Table 8 column (6), NI/Sales on AI focus x %s, 3SLS system %s\n" % (s["ai_scale"], m["system"]))
        f.write("coef %.6f  se %.6f  n %d  r2 %.6f\n" % (m["coef"], m["se"], m["n"], m["r2"]))
        f.write("condition number of the ten-equation residual correlation matrix: %.3g (above about 1e6, report the "
                "coefficients to no more digits than a second implementation agrees on)\n" % cond_r)
        if s["sample_route"] != "list":
            f.write("DIAGNOSTIC: sample route of ours (all complete firm-years), not the authors' sample\n")
    with open(os.path.join(out, "settings-used.json"), "w") as f:
        json.dump(s, f, indent=1)
    return res, d, checks, ai, ai_fy, panel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs")
    ap.add_argument("--out", default=None)
    ap.add_argument("--settings", default=None)
    ap.add_argument("--set", action="append", default=[], help="override a switch, key=json value")
    a = ap.parse_args()
    s = chain.load_settings(a.settings)
    for kv in a.set:
        k, v = kv.split("=", 1)
        if k not in s:
            raise SystemExit("STOP: unknown switch " + k)
        try:
            s[k] = json.loads(v)
        except json.JSONDecodeError:
            s[k] = v
    out = a.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")
    res, d, checks, *_ = run(a.inputs, out, s)
    for c in checks:
        print("%-55s %s" % (c[0], c[3]))
    print(open(os.path.join(out, "main.txt")).read())
    if any(c[3] != "passed" for c in checks):
        sys.exit(1)


if __name__ == "__main__":
    main()
