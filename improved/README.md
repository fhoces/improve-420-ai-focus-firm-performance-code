# Artificial intelligence focus and firm performance (Mishra, Ewing and Cooper, 2022): code written from the paper

The report: [../IMPROVEMENT-REPORT.md](../IMPROVEMENT-REPORT.md).

The authors published no code and no data. AI focus comes from the text of 10-K filings (public on EDGAR) and the
firm variables from Compustat (licensed). This folder holds code written from the paper for the chain behind Tables 7
and 8, ready to run on those data, and tests on made-up files. It has never run on the authors' data.

## What each file does

- `code/chain.py`: reads the 122 AI terms from the supplement, counts terms and words in each 10-K submission file,
  links filings to firm-years, builds the variables of Internet Appendix II, the Herfindahl index and the lags, and
  estimates the ten equations together by three-stage least squares.
- `code/run_all.py`: one command for the whole chain; writes `out/results.tsv` (every coefficient), `out/main.txt`,
  `out/sample_flow.tsv` and `out/checks.txt`.
- `code/settings.json`: every choice the paper leaves open, as a named switch with its place in the paper; the list is
  also in `out/choices.tsv`. A switch can be changed for one run with `--set key=value`.
- `test/make_fake.py`: made-up 10-K submission files, a made-up Compustat-style file and a made-up firm-year list.
- `test/run_tests.py`: checks against independent recomputations and planted errors that must fail (`test/RESULTS.txt`).
- `test/exact_3sls.py`: our 3SLS, the tests' direct formula and linearmodels against the same formula at 50 digits
  (`test/RESULTS-exact.txt`).
- `test/compare.py` and `test/targets.tsv`: the frozen match rule and the printed numbers, for a run on the real data.
- `log/frozen.txt`: the note written before any run (main number, match rule, inputs, choices, tests).

The paper's supplement and the SIC table go in `inputs/raw/` (see `inputs/README.txt`).
