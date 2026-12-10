"""GKX Appendix A.6 catalogue and monthly point-in-time panel transformations."""

import numpy as np
import pandas as pd


FREQUENCIES = {
    "annual": tuple(
        """
        absacc acc age agr bm bm_ia cashdebt cashpr cfp cfp_ia chatoia chcsho chempia
        chinv chpmia convind currat depr divi divo dy egr ep gma grcapx grltnoa herf
        hire invest lev lgr mve_ia operprof orgcap pchcapx_ia pchcurrat pchdepr
        pchgm_pchsale pchquick pchsale_pchinvt pchsale_pchrect pchsale_pchxsga
        pchsaleinv pctacc ps quick rd rd_mve rd_sale realestate roic salecash saleinv
        salerec secured securedind sgr sin sp tang tb
    """.split()
    ),
    "quarterly": tuple(
        "aeavol cash chtx cinvest ear ms nincr roaq roavol roeq rsup stdacc stdcf".split()
    ),
    "monthly": tuple(
        """
        baspread beta betasq chmom dolvol idiovol ill indmom maxret mom12m mom1m
        mom36m mom6m mvel1 pricedelay retvol std_dolvol std_turn turn zerotrade
    """.split()
    ),
}
CHARS = tuple(sorted(name for names in FREQUENCIES.values() for name in names))
MACROS = tuple("macro_" + x for x in "dp ep bm ntis tbl tms dfy svar".split())


def month_end(dates):
    """Map monthly data to calendar month end, including compact YYYYMM[DD] dates."""
    if not pd.api.types.is_datetime64_any_dtype(dates):
        dates = dates.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
        six = dates.str.fullmatch(r"\d{6}").fillna(False)
        dates = pd.to_datetime(dates.mask(six, dates + "01"), format="mixed", errors="raise")
    return dates.dt.to_period("M").dt.to_timestamp("M")


def align_accounts(panel, disclosures, links, columns, months):
    """Resolve the effective CCM link on each formation date and as-of known filings.

    An annual filing may enter at fiscal end + 6 month ends. A quarterly filing
    must also have reached its actual RDQ when reported. Expire annual/quarterly
    signals 18/10 months from fiscal end. A security with ambiguous equally
    preferred links is rejected instead of allocating another firm's accounts.
    """
    base = panel[["permno", "date"]].reset_index(drop=True)
    history = base.merge(links, on="permno", how="inner")
    valid = history.linkdt.le(history.date) & (
        history.linkenddt.isna() | history.linkenddt.ge(history.date)
    )
    history = history.loc[valid].drop_duplicates(["permno", "date", "gvkey", "linkprim"])
    priority = history.linkprim.map({"P": 0, "C": 1})
    best = priority.groupby([history.permno, history.date]).transform("min")
    history = history.loc[priority.eq(best)].drop_duplicates(["permno", "date", "gvkey"])
    if history.duplicated(["permno", "date"]).any():
        raise ValueError("Ambiguous effective CCM links for one security/month")
    filings = disclosures.copy()
    fiscal_month = month_end(filings.datadate)
    filings["available"] = fiscal_month + pd.offsets.MonthEnd(months)
    if months == 4:
        filings["available"] = pd.concat([filings.available, filings.rdq], axis=1).max(axis=1)
    filings["expires"] = fiscal_month + pd.offsets.MonthEnd(18 if months == 6 else 10)
    filings = filings.dropna(subset=["available", "gvkey"])
    # A late announcement for a stale period must not replace a newer filing.
    filings = filings.sort_values(["available", "datadate"])
    newest = filings.groupby("gvkey").datadate.cummax()
    filings = filings.loc[filings.datadate.eq(newest)].drop_duplicates(
        ["gvkey", "available"], keep="last"
    )
    if history.empty or filings.empty:
        return pd.DataFrame(np.nan, index=base.index, columns=columns)
    joined = pd.merge_asof(
        history.sort_values("date"),
        filings[["gvkey", "available", "expires", *columns]],
        left_on="date",
        right_on="available",
        by="gvkey",
        direction="backward",
    )
    joined.loc[joined.date.gt(joined.expires), columns] = np.nan
    return base.merge(
        joined[["permno", "date", *columns]], on=["permno", "date"], how="left", validate="1:1"
    )[columns]


def rank_and_count(panel):
    """Rank within formation month across all eligible securities, before dropping missing labels."""
    panel = panel.sort_values(["date", "permno"]).reset_index(drop=True)
    if panel.duplicated(["date", "permno"]).any():
        raise ValueError("Duplicate formation month and PERMNO")
    block = panel.loc[:, list(CHARS)].replace([np.inf, -np.inf], np.nan)
    by_month = block.groupby(panel.date)
    coverage = by_month.count()
    coverage.insert(0, "n_labels", panel.excess_return.notna().groupby(panel.date).sum())
    coverage.insert(0, "stocks", by_month.size())
    # Missing or constant signals get zero. Ties get their average rank.
    ranks = by_month.rank(method="average")
    counts = by_month.transform("count")
    scaled = (2 * (ranks - 1) / (counts - 1).replace(0, np.nan) - 1).fillna(0).astype("float32")
    clean = pd.concat([panel.drop(columns=list(CHARS)), scaled], axis=1)
    # Future label availability must not affect formation weights or universe membership.
    return clean, coverage.reset_index()


def make_design(frame, industries=None):
    """Build Equation 21 for inspection or small jobs; pass the training SIC codes for forecasts."""
    from .training import Design

    codes = sorted(frame.sic2.dropna().unique()) if industries is None else industries
    design = Design(CHARS, MACROS, tuple(codes))
    names = [
        *CHARS,
        *(f"{name}__{macro}" for macro in MACROS for name in CHARS),
        *(f"sic2_{int(code):02d}" for code in codes),
    ]
    return pd.DataFrame(design.matrix(frame), columns=names, index=frame.index)
