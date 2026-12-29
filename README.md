# Improvement of "Artificial intelligence focus and firm performance" (Mishra, Ewing and Cooper)

Journal of the Academy of Marketing Science 50, 1176-1197 (2022), https://doi.org/10.1007/s11747-022-00876-5.

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds one improvement made by the census of quantitative analyses of AI and the US economy: Python code,
written from the paper by the census project, from 10-K filings and a firm-year financial file to the ten-equation
three-stage least squares system of Tables 7 and 8, tested on made-up files. It has never run on the authors' data, so
it gives no number of the study. Everything is in `improved/`. It holds none of the authors' materials and no input data.

## Where to get the original materials

- **The paper** (open access): https://link.springer.com/article/10.1007/s11747-022-00876-5. The authors published no
  code and no data. Section 2 of the report lists the places searched.
- **The paper's supplement** (`MOESM1_ESM.docx`, Internet Appendix I to VII): on the same page, section
  "Supplementary Information". The code reads the 122 AI terms of Internet Appendix III from it at run time. Place it
  in `improved/inputs/raw/`. Its checksum is in `improved/inputs/SOURCES.tsv`.
- **Fama-French 12 industries** (public): https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/Siccodes12.zip.
  Place `Siccodes12.txt` from the zip in `improved/inputs/raw/`.
- **10-K filings, 2005 to 2019** (public): full submission text files on the SEC's EDGAR system. Not fetched here.
- **Compustat Fundamentals Annual** (licensed, through WRDS): not obtained.
- **The authors' firm-year list**: not published. The code needs it and stops without it.

## Running

Python 3.11 with numpy, pandas and scipy; linearmodels and mpmath for the tests. From `improved/`, with the two public
files in `inputs/raw/`:

    python3 test/run_tests.py inputs/raw          # made-up files, planted errors; about five minutes
    python3 test/make_fake.py inputs/raw test/fake
    python3 code/run_all.py test/fake              # the whole chain on made-up files (means nothing for the study)
    python3 test/exact_3sls.py test/fake           # the 3SLS against the same formula at 50 digits; about three minutes

With the real inputs in one folder (see `improved/inputs/README.txt`): `python3 code/run_all.py <folder>`, then
`python3 test/compare.py out/results.tsv`.
