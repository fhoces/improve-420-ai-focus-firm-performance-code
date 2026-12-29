This repository holds no input file. Two public files are needed for the tests and for any run; place them in
inputs/raw/ (the folder is not in the repository):
- MOESM1_ESM.docx, the paper's online supplement (Internet Appendix I to VII), from the article's page:
  https://link.springer.com/article/10.1007/s11747-022-00876-5 (section "Supplementary Information"). The 122 AI terms
  of Internet Appendix III are read from it at run time. Its sha256 is in SOURCES.tsv.
- Siccodes12.txt, inside Siccodes12.zip from the Kenneth French data library:
  https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/Siccodes12.zip

For a run on real data, put in one folder: those two files, tenk/ (10-K full submission .txt files from EDGAR, filed
2005 to 2019), funda.csv (Compustat Fundamentals Annual extract with the columns listed in log/frozen.txt) and
sample_firm_years.csv (the authors' firm-year list, gvkey and fyear; not published).
Then: python3 code/run_all.py <that folder>, and python3 test/compare.py out/results.tsv for the match with the paper.
