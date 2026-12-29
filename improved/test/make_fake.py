"""Made-up inputs that look like the real ones: EDGAR 10-K full submission files (SEC header, <DOCUMENT> blocks,
HTML main document, an exhibit, a uuencoded graphic, an XBRL instance), a Compustat Fundamentals Annual extract
(same column names, blanks where Compustat has them, fiscal-year ends in several months, gaps in panels, firms with
no CIK) and a firm-year list standing in for the authors' list. Nothing here comes from the study's data.

Usage: python3 test/make_fake.py <public inputs folder with MOESM1_ESM.docx and Siccodes12.txt> <out folder> [seed]
The truth the tests need (AI counts by filing, planted coefficient) goes to <out>/_truth/.
"""
import json
import os
import random
import shutil
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import chain  # noqa: E402  (only to read the term list from the supplement)

FILLER = ("company business operations revenue customers products services market growth strategy management "
          "results fiscal year period increase decrease compared primarily due higher lower costs expenses "
          "facilities employees risk factors competition regulation subsidiaries segment financial statements "
          "notes accounting policies income taxes liquidity capital resources debt agreement credit facility "
          "shareholders equity common stock dividends board directors officers compensation plan "
          "lease property equipment inventory suppliers distribution sales channels retail wholesale "
          "network systems software hardware licenses patents trademarks research development quality "
          "the of and to in for on with by as at from that which our we its are be has have not").split()
DISTRACT = ["robots", "algorithms", "robotics", "predictions", "automated", "pythons", "torches", "pooled",
            "embedded", "clustering", "processing", "data", "learning", "machine", "neural", "cloud"]
SICS = [2011, 2834, 2836, 3571, 3572, 3576, 3661, 3674, 3711, 3714, 4911, 4931, 5311, 5411, 5812, 6021,
        6022, 6311, 7370, 7372, 7373, 8062, 1311, 2911, 4813, 3841, 3845, 2080, 1000, 9995]


def term_tokens(t):
    return tuple(w.lower() for w in t.split())


def count_truth(tokens, term_toks):
    """Independent count: n-gram matches of each term on lower-case tokens, summed over terms."""
    low = [w.lower() for w in tokens]
    n = 0
    for tt in term_toks:
        k = len(tt)
        n += sum(1 for i in range(len(low) - k + 1) if tuple(low[i:i + k]) == tt)
    return n


def case_variant(w, rnd):
    r = rnd.random()
    return w.upper() if r < 0.15 else (w.capitalize() if r < 0.5 else w.lower())


def make_words(n_words, n_ai, ins_terms, rnd):
    toks = [rnd.choice(FILLER) for _ in range(n_words)]
    for _ in range(max(1, n_words // 150)):
        toks[rnd.randrange(len(toks))] = rnd.choice(DISTRACT)
    for _ in range(n_ai):  # a term is one element, so a paragraph break never splits it
        t = rnd.choice(ins_terms)
        toks.insert(rnd.randrange(len(toks)), " ".join(case_variant(w, rnd) for w in t.split()))
    return toks


def html_doc(tokens, rnd, paras):
    """HTML main document; the plain word list of each paragraph is appended to paras (for the truth count)."""
    out, i = ["<html><body><font style=\"font-family:Times New Roman\" size=\"2\">"], 0
    while i < len(tokens):
        k = rnd.randint(20, 60)
        para = tokens[i:i + k]
        paras.append(" ".join(para).split())
        if rnd.random() < 0.3 and len(para) > 2:
            j = rnd.randrange(1, len(para))
            para = para[:j - 1] + [para[j - 1] + "&nbsp;" + para[j]] + para[j + 1:]
        out.append("<p align=\"justify\">" + " ".join(para) + ".</p>")
        if rnd.random() < 0.1:
            out.append("<table><tr><td>2,019</td><td>1,234</td><td>&#36;56.7</td></tr></table>")
        i += k
    out.append("</font></body></html>")
    return "\n".join(out)


def uuencoded(rnd, terms):
    lines = ["begin 644 chart%d.jpg" % rnd.randint(1, 99)]
    for _ in range(12):
        lines.append("M" + "".join(rnd.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!#$%") for _ in range(60)))
    lines.append("M" + " ".join(rnd.choice(terms) for _ in range(5)))  # words that must not count
    lines.append("end")
    return "\n".join(lines)


def submission(form, cik, period, filed, acc, main_tokens, ex_tokens, rnd, terms, name, paras):
    hdr = ("<SEC-DOCUMENT>%s.txt : %s\n<SEC-HEADER>%s.hdr.sgml : %s\nACCESSION NUMBER:\t\t%s\n"
           "CONFORMED SUBMISSION TYPE:\t%s\nPUBLIC DOCUMENT COUNT:\t\t4\nCONFORMED PERIOD OF REPORT:\t%s\n"
           "FILED AS OF DATE:\t\t%s\n\nFILER:\n\n\tCOMPANY DATA:\t\n\t\tCOMPANY CONFORMED NAME:\t\t\t%s\n"
           "\t\tCENTRAL INDEX KEY:\t\t\t%010d\n\t\tFISCAL YEAR END:\t\t\t%s\n</SEC-HEADER>\n"
           % (acc, filed, acc, filed, acc, form, period, filed, name, cik, period[4:]))
    docs = [
        "<DOCUMENT>\n<TYPE>%s\n<SEQUENCE>1\n<FILENAME>d10k.htm\n<TEXT>\n%s\n</TEXT>\n</DOCUMENT>"
        % (form, html_doc(main_tokens, rnd, paras)),
        "<DOCUMENT>\n<TYPE>EX-21\n<SEQUENCE>2\n<FILENAME>dex21.htm\n<TEXT>\n%s\n</TEXT>\n</DOCUMENT>"
        % " ".join(ex_tokens),
        "<DOCUMENT>\n<TYPE>GRAPHIC\n<SEQUENCE>3\n<FILENAME>chart.jpg\n<TEXT>\n%s\n</TEXT>\n</DOCUMENT>"
        % uuencoded(rnd, terms),
        "<DOCUMENT>\n<TYPE>EX-101.INS\n<SEQUENCE>4\n<FILENAME>x-20101231.xml\n<TEXT>\n<XBRL>\n"
        "<us-gaap:Revenues contextRef=\"FY\">1000</us-gaap:Revenues>\n<dei:Note>%s machine learning "
        "artificial intelligence</dei:Note>\n</XBRL>\n</TEXT>\n</DOCUMENT>" % " ".join(rnd.choice(FILLER) for _ in range(80)),
    ]
    return hdr + "\n".join(docs) + "\n</SEC-DOCUMENT>\n"


def main(pub, out, seed=7):
    rnd = random.Random(seed)
    rng = np.random.default_rng(seed)
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, "tenk"))
    os.makedirs(os.path.join(out, "_truth"))
    for f in ("MOESM1_ESM.docx", "Siccodes12.txt"):
        shutil.copy(os.path.join(pub, f), os.path.join(out, f))
    terms = chain.read_terms(os.path.join(out, "MOESM1_ESM.docx"))
    ins = [t for t in terms if all(w.isalpha() for w in t.split())]
    term_toks = [term_tokens(t) for t in terms]
    B_AI = 2.0e-4  # planted coefficient of NI/Sales on AI focus x 1000 (made up)
    G_SE = 1.0e-4  # planted coefficient of NI/Sales on Sales/Emp (made up)

    n_firm, n_univ = 180, 60
    years = list(range(2001, 2020))
    rows, filings, truth = [], [], []
    acc_n = 0
    for i in range(n_firm + n_univ):
        gv = "%06d" % (1000 + i)
        has_cik = i < n_firm
        cik = 800000 + 37 * i if has_cik else None
        sic = rnd.choice(SICS)
        fye = rnd.choices([12, 6, 9, 3], weights=[80, 8, 6, 6])[0]
        y0 = rnd.choice([2001, 2001, 2001, 2003, 2006])
        y1 = rnd.choice([2019, 2019, 2019, 2016, 2013])
        gap = rnd.choice([None, None, None, rnd.randint(y0 + 3, max(y0 + 3, y1 - 2))])
        mu = rng.lognormal(np.log(0.4), 0.6)  # firm level of AI focus, percent (made up)
        a_prev = mu
        se_prev = rng.lognormal(np.log(300), 0.5)
        at = rng.lognormal(6.5, 1.6)
        eps_prev = rng.normal(1.5, 1.0)
        intan = at * rng.uniform(0, 0.3)
        for y in years:
            v = rng.normal(0, 0.12)
            a_lat = max(0.02, 0.6 * a_prev + 0.4 * mu + v)
            a_prev = a_lat
            at = at * np.exp(rng.normal(0.04, 0.12))
            sale_at = rng.lognormal(np.log(0.8), 0.5)
            sale = at * sale_at
            se_ = max(20.0, 0.7 * se_prev + 0.3 * 300 + rng.normal(0, 60))
            se_prev = se_
            emp = sale / se_
            lev = rng.uniform(0, 0.6)
            if y < y0 or y > y1 or y == gap:
                continue
            # Compustat fiscal year: a fiscal year ending January to May belongs to the year before
            period = ("%d0331" % (y + 1)) if fye == 3 else (("%d1231" % y) if fye == 12 else ("%d%02d30" % (y, fye)))
            # 10-K text for fiscal years 2003 to 2019 (filed 2004 to 2020; the window keeps 2005 to 2019)
            ai_focus = None
            if has_cik and 2003 <= y <= 2019 and rnd.random() > 0.06:
                pdt = pd.Timestamp(period)
                versions = [("10-K", pdt + pd.Timedelta(days=rnd.randint(60, 89)))]
                if rnd.random() < 0.03:
                    versions.append(("10-K", versions[0][1] + pd.Timedelta(days=rnd.randint(5, 30))))
                if rnd.random() < 0.06:
                    versions.append(("10-K/A", versions[-1][1] + pd.Timedelta(days=rnd.randint(30, 200))))
                for form, fdate in versions:
                    nw = rnd.randint(1500, 2600)
                    k = int(round(a_lat * nw / 100)) if form == "10-K" else int(round(5 * a_lat * nw / 100)) + 5
                    main_toks = make_words(nw, k, ins, rnd)
                    ex_toks = make_words(rnd.randint(30, 120), rnd.choice([0, 0, 1]), ins, rnd)
                    acc_n += 1
                    acc = "%010d-%02d-%06d" % (cik, (fdate.year % 100), acc_n)
                    filed = fdate.strftime("%Y%m%d")
                    paras = []
                    txt = submission(form, cik, period, filed, acc, main_toks, ex_toks, rnd, terms, "FAKE CO %d" % i, paras)
                    paras.append(" ".join(ex_toks).split())
                    fn = "%s_%s_edgar_data_%d_%s.txt" % (filed, form.replace("/", ""), cik, acc)
                    with open(os.path.join(out, "tenk", fn), "w") as f:
                        f.write(txt)
                    words_truth = sum(len(p) for p in paras)  # words of the two text documents
                    n_ai = sum(count_truth(p, term_toks) for p in paras)  # terms never cross a paragraph
                    filings.append({"accession": acc, "gvkey": gv, "fyear": y, "form": form, "filed": filed,
                                    "words": words_truth, "ai_count": n_ai})
                    if form == "10-K" and 2005 <= fdate.year <= 2019:
                        ai_focus = 100.0 * n_ai / words_truth  # last 10-K filed wins
            # financial items (Compustat names and units: $ millions, employees in thousands)
            ai_x = 1000 * ai_focus if ai_focus is not None else 1000 * a_lat
            e = 0.6 * v / 0.12 * 0.02 + rng.normal(0, 0.02)  # error tied to the AI innovation: AI is endogenous
            ni_sale = 0.01 + B_AI * ai_x + G_SE * se_ - 0.02 * lev + e
            xsga = sale * rng.uniform(0.1, 0.35)
            xrd = sale * rng.uniform(0, 0.08) if rnd.random() > 0.3 else np.nan
            xad = sale * rng.uniform(0, 0.03) if rnd.random() > 0.4 else np.nan
            intan = max(0.0, intan + at * rng.normal(0.005, 0.01))
            eps_prev = eps_prev + rng.normal(0, 0.5)
            ceq = at * rng.uniform(-0.05, 0.6)
            rows.append({
                "gvkey": gv, "datadate": pd.Timestamp(period).strftime("%Y-%m-%d"),
                "fyear": y, "cik": cik, "sich": (sic if rnd.random() > 0.2 else np.nan), "sic": sic,
                "at": round(at, 3), "sale": round(sale, 3), "ib": round(ni_sale * sale, 4),
                "emp": round(emp, 4) if rnd.random() > 0.02 else np.nan,
                "xad": None if np.isnan(xad) else round(xad, 3), "xsga": round(xsga, 3),
                "xrd": None if np.isnan(xrd) else round(xrd, 3),
                "intan": round(intan, 3) if rnd.random() > 0.05 else np.nan, "ppegt": round(at * rng.uniform(0.05, 0.9), 3),
                "che": round(at * rng.uniform(0.01, 0.3), 3), "dlc": round(at * lev * 0.3, 3), "dltt": round(at * lev * 0.7, 3),
                "prcc_f": round(rng.lognormal(3, 0.8), 2), "csho": round(at / rng.uniform(5, 60), 3), "ceq": round(ceq, 3),
                "epspx": round(eps_prev, 2) if rnd.random() > 0.03 else np.nan,
            })
            if ai_focus is not None:
                truth.append({"gvkey": gv, "fyear": y, "ai_focus": ai_focus})
    funda = pd.DataFrame(rows)
    funda["cik"] = funda["cik"].astype("Int64")
    funda["sich"] = funda["sich"].astype("Int64")
    funda.to_csv(os.path.join(out, "funda.csv"), index=False)
    fy = funda[funda["cik"].notna() & funda["fyear"].between(2005, 2019)][["gvkey", "fyear"]]
    fy.sample(frac=0.9, random_state=seed).sort_values(["gvkey", "fyear"]).to_csv(
        os.path.join(out, "sample_firm_years.csv"), index=False)
    pd.DataFrame(filings).to_csv(os.path.join(out, "_truth", "filings.csv"), index=False)
    pd.DataFrame(truth).to_csv(os.path.join(out, "_truth", "firmyear_ai.csv"), index=False)
    json.dump({"b_ai": B_AI, "g_sale_emp": G_SE, "seed": seed}, open(os.path.join(out, "_truth", "planted.json"), "w"))
    return out


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 7)
