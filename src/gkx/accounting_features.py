"""Accounting characteristic formulas before point-in-time monthly attachment.

Inputs are original standardized Compustat statements. Industry adjustments and
Mohanram's cross-sectional comparisons happen after availability-date matching,
so an earlier reporter cannot use later reporters' financial information.
Field/formula choices and differences from the linked GHZ-derived SAS reference
must accompany the empirical report; current WRDS statements are revised data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .panel_primitives import assert_unique, statement_available_month


def divide(numerator, denominator):
    """A zero denominator means unavailable, rather than an infinite predictor."""
    result = numerator / denominator.replace(0, np.nan)
    return result.replace([np.inf, -np.inf], np.nan)


class FiscalLags:
    """Cache exact fiscal-period lookup positions across many characteristic fields."""
    def __init__(self, frame, quarterly=False):
        self.frame = frame
        self.period = 4*frame.fyearq+frame.fqtr if quarterly else frame.fyear
        self.currency_name = "curcdq" if quarterly else "curcd"
        arrays, names = [frame.gvkey], ["gvkey"]
        if "_history_segment" in frame:
            arrays.append(frame._history_segment)
            names.append("history_segment")
        arrays.append(self.period)
        names.append("fiscal_period")
        self.index = pd.MultiIndex.from_arrays(arrays, names=names)
        if self.index.has_duplicates or self.period.isna().any() or self.period.mod(1).ne(0).any():
            raise ValueError("Duplicate or missing firm/fiscal-period keys require accounting-source review.")
        self.positions = {}

    def __call__(self, column, lag=1):
        if not isinstance(lag, (int, np.integer)) or lag < 1:
            raise ValueError("Fiscal lag must be a positive integer.")
        if lag not in self.positions:
            arrays = [self.frame.gvkey]
            if "_history_segment" in self.frame:
                arrays.append(self.frame._history_segment)
            arrays.append(self.period-lag)
            target = pd.MultiIndex.from_arrays(arrays, names=self.index.names)
            self.positions[lag] = self.index.get_indexer(target)
        positions = self.positions[lag]
        result = pd.Series(self.frame[column].to_numpy()[np.maximum(positions, 0)], index=self.frame.index)
        valid = positions >= 0
        prior_date = pd.to_datetime(self.frame.datadate).to_numpy()[np.maximum(positions, 0)] if "datadate" in self.frame else None
        if prior_date is not None:
            valid &= (prior_date < pd.to_datetime(self.frame.datadate).to_numpy())
        if "available_month" in self.frame:
            known = pd.PeriodIndex(self.frame.available_month, freq="M").asi8
            valid &= known[np.maximum(positions, 0)] <= known
        if self.currency_name in self.frame:
            currency = self.frame[self.currency_name].to_numpy()
            valid &= self.frame[self.currency_name].eq(currency[np.maximum(positions, 0)]).to_numpy()
        return result.where(valid)


def lag_fiscal(frame, column, lag=1, quarterly=False):
    """Lookup the same firm's exact fiscal period, preserving gaps and currency."""
    return FiscalLags(frame, quarterly)(column, lag)


def book_equity(frame):
    """Fama-French (2015) book-equity tiers, in Compustat's monetary units.

    Keep the original deferred-tax convention throughout the replication/update
    rather than silently switching the feature definition with library vintages.
    Negative book equity is retained here; portfolio eligibility is a later rule.
    """
    preferred = frame.pstkrv.combine_first(frame.pstkl).combine_first(frame.pstk).fillna(0)
    equity = frame.seq.combine_first(frame.ceq + frame.pstk.fillna(0)).combine_first(frame["at"] - frame["lt"])
    return equity + frame.txditc.fillna(0) - preferred


def annual_features(statements, fiscal_cpi):
    """Annual own-firm formulas plus ingredients for dated industry/score calculations."""
    f = statements.sort_values(["gvkey", "datadate"]).reset_index(drop=True).copy()
    assert_unique(f, ["gvkey", "datadate"], "annual statement")
    if f[["gvkey", "fyear"]].isna().any().any():
        raise ValueError("Annual fiscal year and firm identifiers must be present.")
    f["available_month"] = statement_available_month(f.datadate, "annual").astype(str)
    prev = FiscalLags(f)
    a, pa = f["at"], prev("at")
    avg_a = (a + pa) / 2
    growth = lambda column: divide(f[column] - prev(column), prev(column))
    # Standard Sloan balance-sheet accruals subtract depreciation. This corrects
    # the inconsistent parenthesization in the linked GHZ-derived SAS reference.
    balance_accrual = ((f.act - prev("act")) - (f.che - prev("che"))
                      - (f.lct - prev("lct")) + (f.dlc - prev("dlc"))
                      + (f.txp - prev("txp")) - f.dp)
    accrual = (f.ib - f.oancf).where(f.oancf.notna(), balance_accrual)
    cashflow = f.oancf.combine_first(f.ib - balance_accrual)
    me = (f.csho * f.prcc_f.abs()).where((f.csho > 0) & (f.prcc_f.abs() > 0))
    be = book_equity(f)
    act = f.act.combine_first(f.che + f.rect + f.invt)
    lct = f.lct.combine_first(f.ap)
    current, quick = divide(act, lct), divide(act - f.invt, lct)
    prior_current = divide(prev("act").combine_first(prev("che") + prev("rect") + prev("invt")),
                           prev("lct").combine_first(prev("ap")))
    prior_quick = divide(prev("act").combine_first(prev("che") + prev("rect") + prev("invt")) - prev("invt"),
                         prev("lct").combine_first(prev("ap")))
    capx = f.capx.combine_first(f.ppent - prev("ppent"))
    f["_capx"] = capx
    pcapx = prev("_capx")
    profit = f.revt.combine_first(f.sale) - f.cogs
    f["_profit"] = profit
    f["_book_equity"] = be
    f["_avg_assets"] = avg_a
    f["_market_equity_fiscal"] = me
    f["_operating_profit"] = (f.revt.combine_first(f.sale) - f.cogs - f.xsga.fillna(0) - f.xint.fillna(0))
    f["_cashflow"] = cashflow
    f["acc"] = divide(accrual, avg_a)
    f["absacc"] = f.acc.abs()
    f["pctacc"] = divide(accrual, f.ib.abs().where(f.ib != 0, .01))
    f["age"] = f.fyear - f.groupby("gvkey").fyear.cummin() + 1
    f["agr"], f["chcsho"], f["egr"], f["lgr"], f["sgr"] = (
        growth("at"), growth("csho"), growth("ceq"), growth("lt"), growth("sale"))
    f["bm"] = divide(be, me)
    f["cashpr"] = divide(me + f.dltt - a, f.che)
    f["cashdebt"] = divide(f.ib + f.dp, (f["lt"] + prev("lt")) / 2)
    f["cfp"], f["ep"], f["sp"], f["dy"] = (
        divide(cashflow, me), divide(f.ib, me), divide(f.sale, me), divide(f.dvt, me))
    f["lev"] = divide(f["lt"], me)
    f["roic"] = divide(f.ebit - f.nopi, f.ceq + f["lt"] - f.che)
    f["rd_sale"], f["rd_mve"] = divide(f.xrd, f.sale), divide(f.xrd, me)
    f["gma"] = divide(profit, pa)
    f["chinv"] = divide(f.invt - prev("invt"), avg_a)
    f["hire"] = divide(f.emp - prev("emp"), prev("emp"))
    f.loc[f.emp.isna() | prev("emp").isna(), "hire"] = 0.
    f["_chpm"] = divide(f.ib, f.sale) - divide(prev("ib"), prev("sale"))
    f["_chato"] = divide(f.sale, avg_a) - divide(prev("sale"), (pa + prev("at", 2)) / 2)
    f["pchgm_pchsale"] = divide(profit - prev("_profit"), prev("_profit")) - f.sgr
    for variable, output in [("invt", "pchsale_pchinvt"), ("rect", "pchsale_pchrect"),
                             ("xsga", "pchsale_pchxsga")]:
        f[output] = f.sgr - growth(variable)
    f["depr"] = divide(f.dp, f.ppent)
    f["pchdepr"] = divide(f.depr - divide(prev("dp"), prev("ppent")), divide(prev("dp"), prev("ppent")))
    f["_pchcapx"] = divide(capx - pcapx, pcapx)
    f["grcapx"] = divide(capx - prev("_capx", 2), prev("_capx", 2))
    ppe = f.ppegt.combine_first(f.ppent)
    pppe = prev("ppegt").combine_first(prev("ppent"))
    f["invest"] = divide(ppe - pppe + f.invt - prev("invt"), pa)
    f["tang"] = divide(f.che + .715*f.rect + .547*f.invt + .535*f.ppent, a)
    f["currat"], f["quick"] = current, quick
    f["pchcurrat"], f["pchquick"] = (divide(current - prior_current, prior_current),
                                      divide(quick - prior_quick, prior_quick))
    f["salecash"], f["salerec"], f["saleinv"] = (divide(f.sale, f.che), divide(f.sale, f.rect), divide(f.sale, f.invt))
    prior_saleinv = divide(prev("sale"), prev("invt"))
    f["pchsaleinv"] = divide(f.saleinv - prior_saleinv, prior_saleinv)
    f["realestate"] = divide(f.fatb + f.fatl, ppe)
    f["divi"] = ((f.dvt > 0) & ((prev("dvt") == 0) | prev("dvt").isna())).astype(float)
    f["divo"] = ((f.dvt.fillna(0) == 0) & (prev("dvt") > 0)).astype(float)
    f["securedind"], f["secured"] = (f.dm.fillna(0).ne(0).astype(float), divide(f.dm, f.dltt))
    convertible = f.dcvt.combine_first(f.dcpstk - f.pstk.fillna(0))
    f["convind"] = (convertible.fillna(0).ne(0) | f.cshrc.fillna(0).ne(0)).astype(float)
    # Noncurrent net operating asset growth, with operating working capital removed.
    net_operating = f.rect + f.invt + f.ppent + f.aco + f.intan + f.ao - f.ap - f.lco - f.lo
    f["_net_operating"] = net_operating
    d_working = ((f.rect-prev("rect")) + (f.invt-prev("invt")) + (f.aco-prev("aco"))
                 - (f.ap-prev("ap")) - (f.lco-prev("lco")) - f.dp)
    f["grltnoa"] = divide(net_operating - prev("_net_operating") - d_working, avg_a)
    rd_intensity, old_rd_intensity = divide(f.xrd, a), divide(prev("xrd"), pa)
    f["rd"] = divide(rd_intensity-old_rd_intensity, old_rd_intensity).gt(.05).astype(float)
    # Original FF2015 OP uses BE; the 2018 library revision adds minority interest.
    f["operprof"] = divide(f._operating_profit, be)
    sic = pd.to_numeric(f.sich, errors="coerce")
    naics = f.naicsh.astype("string").str.replace(r"\.0$", "", regex=True)
    f["sin"] = (sic.between(2100, 2199) | sic.between(2080, 2085)
                  | naics.isin(["7132", "71312", "713210", "71329", "713290", "72112", "721120"])).astype(float)
    # Piotroski score; a missing required component leaves the score unavailable.
    roa, proa = divide(f.ni, a), divide(prev("ni"), pa)
    margin, pmargin = divide(f.sale-f.cogs, f.sale), divide(prev("sale")-prev("cogs"), prev("sale"))
    at_turn, pat_turn = divide(f.sale, a), divide(prev("sale"), pa)
    leverage, pleverage = divide(f.dltt, a), divide(prev("dltt"), pa)
    inputs = pd.concat([f.ni, f.oancf, roa, proa, current, prior_current, margin, pmargin,
                        at_turn, pat_turn, leverage, pleverage, f.scstkc], axis=1)
    score = ((f.ni > 0).astype(float) + (f.oancf > 0) + (roa > proa) + (f.oancf > f.ni)
             + (leverage < pleverage) + (current > prior_current) + (margin > pmargin)
             + (at_turn > pat_turn) + f.scstkc.eq(0))
    f["ps"] = score.where(inputs.notna().all(axis=1))
    rates = np.select([f.fyear <= 1978, f.fyear <= 1986, f.fyear == 1987,
                       f.fyear <= 1992, f.fyear <= 2017], [.48, .46, .4, .34, .35], default=.21)
    tax = (f.txfo + f.txfed).combine_first(f.txt - f.txdi)
    f["_tb"] = divide(tax / rates, f.ib).where(~((tax > 0) & (f.ib <= 0)), 1.)
    f["_ms_roa"] = divide(f.ni, avg_a)
    f["_ms_cfroa"] = divide(f.oancf.combine_first(f.ib+f.dp), avg_a)
    f["_ms_cfo_exceeds_ni"] = (f.oancf > f.ni).astype(float).where(f.oancf.notna() & f.ni.notna())
    for variable in ["xrd", "_capx", "xad"]:
        f[f"_ms_{variable.strip('_')}"] = divide(f[variable], avg_a)
    if not isinstance(fiscal_cpi.index, pd.PeriodIndex) or fiscal_cpi.index.freqstr != "M":
        raise ValueError("Fiscal CPI must be indexed by fiscal months, not full calendar years.")
    cpi = fiscal_cpi.reindex(pd.PeriodIndex(pd.to_datetime(f.datadate), freq="M")).to_numpy(dtype=float)
    needed = f.xsga.notna().to_numpy()
    if np.any(~np.isfinite(cpi[needed])) or np.any(cpi[needed] <= 0):
        raise ValueError("CPI must cover every annual statement year.")
    real_sga = f.xsga.to_numpy(dtype=float) / cpi
    capital, last_key, last_year, value = np.full(len(f), np.nan), None, None, np.nan
    segments = f._history_segment if "_history_segment" in f else pd.Series(0, index=f.index)
    history_keys = zip(f.gvkey, segments, f.curcd)
    for i, (key, year, spending) in enumerate(zip(history_keys, f.fyear, real_sga)):
        if key != last_key:
            value, last_year = np.nan, None
        if np.isfinite(spending):
            value = spending / .25 if not np.isfinite(value) else value * .85**(year-last_year) + spending
            capital[i] = value
            last_year = year
        last_key = key
    f["orgcap"] = divide(pd.Series(capital, index=f.index), avg_a)
    f["available_month"] = statement_available_month(f.datadate, "annual").astype(str)
    return f.replace([np.inf, -np.inf], np.nan)


def quarterly_features(statements):
    """Quarterly own-firm quantities; event-window and industry scores are attached later."""
    f = statements.sort_values(["gvkey", "datadate"]).reset_index(drop=True).copy()
    assert_unique(f, ["gvkey", "datadate"], "quarterly statement")
    f["available_month"] = statement_available_month(f.datadate, "quarterly", f.rdq).astype(str)
    prev = FiscalLags(f, quarterly=True)
    quarter = 4*f.fyearq + f.fqtr
    if quarter.isna().any():
        raise ValueError("Quarterly fiscal-year/quarter codes must be present.")
    f["_meq"] = (f.cshoq * f.prccq.abs()).where((f.cshoq > 0) & (f.prccq.abs() > 0))
    f["_beq"] = f.ceqq.combine_first(f.seqq - f.pstkq.fillna(0)).combine_first(f.atq-f.ltq-f.pstkq.fillna(0))
    f["cash"] = divide(f.cheq, f.atq)
    f["chtx"] = divide(f.txtq-prev("txtq", 4), prev("atq", 4))
    f["roaq"], f["roeq"] = divide(f.ibq, prev("atq")), divide(f.ibq, prev("_beq"))
    f["rsup"] = divide(f.saleq-prev("saleq", 4), f._meq)
    sales = f.saleq.where(f.saleq > 0, .01)
    f["_sacc"] = divide((f.actq-prev("actq"))-(f.cheq-prev("cheq"))
                         -(f.lctq-prev("lctq"))+(f.dlcq-prev("dlcq")), sales)
    f["_scf"] = divide(f.ibq, sales) - f._sacc
    f["_investment_q"] = divide(f.ppentq-prev("ppentq"), sales)
    past_investment = pd.concat([prev("_investment_q", k) for k in [1, 2, 3]], axis=1)
    f["cinvest"] = f._investment_q - past_investment.mean(axis=1)
    f.loc[past_investment.isna().any(axis=1), "cinvest"] = np.nan
    for source, output, window in [("_sacc", "stdacc", 16), ("_scf", "stdcf", 16),
                                   ("roaq", "roavol", 16), ("rsup", "_ms_sgrvol", 15)]:
        values = pd.concat([f[source]] + [prev(source, k) for k in range(1, window)], axis=1)
        f[output] = values.std(axis=1, ddof=1).where(values.notna().all(axis=1))
    increase, count = pd.Series(True, index=f.index), pd.Series(0., index=f.index)
    for k in range(8):
        now = f.ibq if k == 0 else prev("ibq", k)
        increase &= now.gt(prev("ibq", k+1))
        count += increase.astype(float)
    f["nincr"] = count.where(f.ibq.notna())
    f["available_month"] = statement_available_month(f.datadate, "quarterly", f.rdq).astype(str)
    return f.replace([np.inf, -np.inf], np.nan)
