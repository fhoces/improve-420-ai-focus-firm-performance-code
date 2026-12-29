"""Compare a results.tsv of a run on the real data with the printed numbers (test/targets.tsv), by the frozen
match rule: within 4 percent in levels and the same direction, AND it must round to the printed digits (the printed
numbers have few digits and a 4 percent band would pass wrong variants). N is the first gate.

Usage: python3 test/compare.py <results.tsv> [targets.tsv]
On made-up data this comparison means nothing; it exists for whoever runs the code on the authors' data."""
import os
import sys

import pandas as pd


def decimals(txt):
    return len(txt.split(".")[1]) if "." in txt else 0


def match(ours, printed_txt):
    p = float(printed_txt)
    band = abs(ours - p) <= 0.04 * abs(p) and (ours > 0) == (p > 0)
    rounds = round(ours, decimals(printed_txt)) == round(p, decimals(printed_txt))
    return band and rounds


def compare(results, targets):
    r = pd.read_csv(results, sep="\t")
    t = pd.read_csv(targets, sep="\t", dtype=str).dropna(subset=["equation"])
    out = []
    for _, row in t.iterrows():
        m = r[(r["equation"] == row["equation"]) & (r["variable"] == row["variable"])]
        if m.empty:
            out.append((row["what"], "absent", row["coef"], "MISS"))
            continue
        m = m.iloc[0]
        gate = int(m["n"]) == int(row["n"])
        ok = gate and match(float(m["coef"]), row["coef"])
        out.append((row["what"], "%.4f (se %.4f, n %d)" % (m["coef"], m["se"], m["n"]),
                    "%s (se %s, n %s)" % (row["coef"], row["se"], row["n"]), "match" if ok else "MISS"))
    return out


if __name__ == "__main__":
    tg = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "targets.tsv")
    for line in compare(sys.argv[1], tg):
        print("\t".join(line))
