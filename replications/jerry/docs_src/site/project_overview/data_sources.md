# Data and availability

| Source and granularity | Join keys and variables | Use |
| --- | --- | --- |
| WRDS CRSP CIZ monthly and daily security files | PERMNO, observation date, exchange, shares, price, volume, total returns, SIC and daily trading ranges | Size, momentum, liquidity, volatility, formation weights and next-month realized returns |
| WRDS equal-weighted CRSP daily market index | Trading date and equal-weighted return; a dated local replacement may be supplied | Betas, residual volatility and event-window market adjustment |
| CRSP historical S&P 500 membership | PERMNO and membership interval at formation | Cap-weighted constituent prediction and realized benchmark in Table 5 |
| Compustat annual and quarterly statements and CCM link history | GVKEY and fiscal period, RDQ where available, PERMNO and effective link dates | Lagged accounting and industry-relative characteristics, event measures and NYSE-breakpoint sorts |
| Welch–Goyal monthly workbook | YYYYMM, Index (S&P 500 price index level), D12, E12, B/M, NTIS, TBL, LTY, BAA, AAA, SVAR and CRSP_SPvw | Eight monthly states, plus the independently supplied S&P total-return series used for Figure 9 and reconciliation |
| Kenneth French monthly factors | Month, RF, Mkt-RF, SMB, HML, RMW, CMA and momentum | Excess returns and the six-factor Table 8 regression; published percent values are converted to decimals |
| FRED USREC and CPIAUCNS | Calendar month, recession indicator and CPI level | Recession shading and price-level adjustments for accounting features |

The real preparer requests date-bounded WRDS partitions and stores them by SQL fingerprint and calendar year under `_data/inputs/wrds/`. Public source files also remain in `_data/inputs/`. A fresh vintage can use a new `--root` to retain earlier inputs and outputs. To use an updated Goyal file, supply `goyal.xlsx` before preparation or set `GKX_GOYAL_URL` for a new download. An audited decimal `monthly.parquet` can supply the entire monthly public panel; see `_public_series` in `src/gkx/data.py` for exact columns. An optional `market_daily.parquet` has columns `date,mkt_ret`. Check original publication timing and source revisions when using replacement files.

The generated snapshot contains `panel.parquet` (PERMNO × formation month), `monthly.parquet` (market series by month), `coverage.parquet` (counts before imputation), and `manifest.json` (inputs, last observed public dates, coverage and SHA-256). The team constructs the 94 characteristics locally, using effective links and report-availability conventions. The authors' supporting material is a definition/reference source.

Start with the committed December 2016 cutoff. For the update inspect all sources, including releases of accounting data, label availability, Goyal, French factors and dated index membership. For a fresh Midway campaign the controller freezes the jointly supported dates in its own coverage manifest and produces separate original and update reports. The standard local real-data build uses the dates in `src/settings.py`. Source publication schedules differ, so the final month must come from the measured snapshot.

[WRDS](https://wrds-www.wharton.upenn.edu/) · [Welch–Goyal predictors](https://sites.google.com/view/agoyal145) · [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) · [FRED](https://fred.stlouisfed.org/) · [Dacheng Xiu](https://dachxiu.chicagobooth.edu/)
