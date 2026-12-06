# Data sources

- CRSP and Compustat, including firm links: licensed access through WRDS.
- Welch-Goyal macro predictors: Amit Goyal's public website.
- Characteristic definitions and supporting material: Dacheng Xiu's website.

Keep licensed raw data in ignored local storage. Document source coverage,
availability lags, missingness, filters, and independent validation references.

The rebuilt panel uses legacy CRSP monthly and daily files with observed
delisting returns, historical name/exchange records and dated CRSP-Compustat
links. Both return sources end in December 2024. Annual accounting information
has a six-month delay; quarterly information has a four-month delay or a later
reported earnings date. Revised Compustat snapshots are not unrevised historical
vintages even after these lags are imposed.

The approved financial-signal policy uses USD statements. Stocks reporting in
CAD remain in the stock universe, with the affected financial signals treated
as missing. Industry inputs freeze the 74 nonzero SIC2 categories in the initial
training period; unknown or later unseen categories receive zero industry
vectors. The exact author industry crosswalk has not been independently
verified. Monthly pre-imputation coverage and all snapshot identities are saved.

Use the public workbook's monthly risk-free return for excess-return labels;
its annualized Treasury bill predictor is a different field. Predictor dates
refer to the formation month and return labels to the following month. Source
files, credentials, prepared panels and stock-level predictions stay outside
version control; public tables should contain aggregates.
