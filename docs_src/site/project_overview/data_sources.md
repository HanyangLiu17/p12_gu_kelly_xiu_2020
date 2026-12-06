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

The team approved excluding the 3,213 reviewed month-end ended-issue episodes
from new next-month forecast formations. The original files and earlier holding
returns remain intact, including delisting-month returns. A new panel must
recompute cross-sectional predictors and ranks, preserve retained outcomes and
pass an independent formation-key audit. Repair job `64604480` completed with
4,388,651 formation stock-months and 4,369,070 observed following returns; all
retained outcomes were preserved and the formation audit passed with zero
unresolved episodes. The industry vocabulary remains 74 categories.

The coverage report exports stock-month-weighted availability before imputation,
by target return year, frequency and characteristic. It retains eligible stocks
with missing following returns in its denominator. Aggregate CSVs and PNG/SVG
figures can be generated from the final checked panel; an entirely observed
post-imputation matrix does not imply complete original characteristic coverage.
