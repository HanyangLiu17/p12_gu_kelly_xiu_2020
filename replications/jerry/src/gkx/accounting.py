"""Compustat signals at fiscal frequency. Industry comparisons occur after the as-of join.

Definitions: GKX Internet Appendix A.6 and Green, Hand & Zhang (2017).
All currency-valued Compustat inputs use USD millions. Zero denominators remain missing.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd


ANNUAL_FIELDS = tuple(
    """gvkey datadate fyear sich naicsh at lt act lct invt rect che dlc txp
 dp ib ni oancf csho prcc_f seq ceq pstk pstkrv pstkl txditc dltt revt sale cogs
 xsga xint emp capx ppent ppegt dvt ebit nopi aco intan ao ap lco lo dcvt dcpstk
 cshrc xrd xad scstkc fatb fatl dm txfo txfed txt txdi""".split()
)
QUARTERLY_FIELDS = tuple(
    """gvkey datadate rdq fyearq fqtr atq ltq cheq txtq ppentq saleq ibq
 seqq ceqq pstkq prccq cshoq actq lctq dlcq""".split()
)


def ratio(numerator, denominator):
    return numerator / denominator.where(denominator.ne(0))


def _annual_projection(day, history):
    """Project the next regular quarter labels from a previously eligible Q4."""
    if history is None:
        return pd.NaT, None, None, None
    eligible = history.loc[history.available.le(day) & history.expires.ge(day)]
    if eligible.empty:
        return pd.NaT, None, None, None
    anchor = eligible.iloc[-1]
    end, year = anchor.datadate, anchor.fyear
    months = (day.year - end.year) * 12 + day.month - end.month
    if months % 3 or pd.isna(year) or year % 1:
        return end, year, None, None
    steps = months // 3
    return end, year, int(year) + (steps + 3) // 4, (steps - 1) % 4 + 1


def _quarter_calendars(quarterly, annual):
    """Resolve overlapping fiscal calendars from previously eligible annual reports.

    The latest annual end must pass the project's six-month publication lag
    and 18-month expiry at the *quarter end*. A unique projected fiscal label
    selects one whole source row. An unresolved date stays as a missing filing.
    """
    keys = ["gvkey", "datadate"]
    q = quarterly.assign(
        datadate=pd.to_datetime(quarterly.datadate),
        rdq=pd.to_datetime(quarterly.rdq),
    ).reset_index(drop=True)
    repeated = q.duplicated(keys, keep=False)
    columns = keys + [
        "source_rows", "distinct_versions", "annual_end", "annual_fyear",
        "expected_fyearq", "expected_fqtr", "decision",
        "selected_fyearq", "selected_fqtr", "selected_rdq",
    ]
    if not repeated.any():
        return q, pd.DataFrame(columns=columns)

    duplicates = q.loc[repeated]
    if duplicates[keys].isna().any().any():
        raise ValueError("Repeated quarterly filing with a missing company or period end")
    calendars = {}
    if annual is not None and not annual.empty:
        a = annual.loc[annual.gvkey.isin(duplicates.gvkey), keys + ["fyear"]].copy()
        a["datadate"] = pd.to_datetime(a.datadate)
        a = a.dropna(subset=["datadate"]).drop_duplicates().sort_values("datadate")
        if a.duplicated(keys).any():
            raise ValueError("Conflicting annual fiscal labels for a calendar anchor")
        end = a.datadate.dt.to_period("M").dt.to_timestamp("M")
        a["available"] = end + pd.offsets.MonthEnd(6)
        a["expires"] = end + pd.offsets.MonthEnd(18)
        a["fyear"] = pd.to_numeric(a.fyear, errors="coerce")
        calendars = {firm: rows for firm, rows in a.groupby("gvkey", sort=False)}

    chosen, masked, audit_rows = [], [], []
    matched_indices = set()
    for (firm, day), group in duplicates.groupby(keys, sort=True):
        versions = group.drop_duplicates()
        selected = None
        annual_end, annual_year = pd.NaT, None
        expected_year = expected_quarter = None
        decision = "no_eligible_annual"
        if len(versions) == 1:
            selected = versions.iloc[0]
            decision = "exact_copy"
        else:
            projection = _annual_projection(day, calendars.get(firm))
            annual_end, annual_year, expected_year, expected_quarter = projection
            if pd.notna(annual_end):
                decision = "no_regular_projection"
            if expected_quarter is not None:
                year = pd.to_numeric(versions.fyearq, errors="coerce")
                quarter = pd.to_numeric(versions.fqtr, errors="coerce")
                wanted = year.eq(expected_year) & quarter.eq(expected_quarter)
                match = versions.loc[wanted]
                decision = "no_match" if match.empty else "multiple_matches"
                if len(match) == 1:
                    selected = match.iloc[0]
                    matched_indices.add(selected.name)
                    decision = "annual_calendar"
        if selected is None:
            masked.append((firm, day))
        else:
            chosen.append(selected.name)
        audit_rows.append((
            firm, day, len(group), len(versions), annual_end, annual_year,
            expected_year, expected_quarter, decision,
            None if selected is None else selected.fyearq,
            None if selected is None else selected.fqtr,
            pd.NaT if selected is None else selected.rdq,
        ))

    audit = pd.DataFrame(audit_rows, columns=columns)
    resolved = q.loc[chosen].copy()
    resolved["_calendar_overlap"] = resolved.index.isin(matched_indices)
    parts = [q.loc[~repeated].assign(_calendar_overlap=False), resolved]
    if masked:
        blank = pd.DataFrame(masked, columns=keys).reindex(columns=q.columns)
        blank["rdq"] = pd.NaT
        parts.append(blank.assign(_calendar_overlap=True))
    return pd.concat(parts, ignore_index=True), audit


def _history(frame, fields, quarterly=False):
    """Preserve fiscal gaps. A missing fiscal period cannot serve as a one-period lag."""
    f = frame.copy()
    f["datadate"] = pd.to_datetime(f["datadate"])
    f = f.sort_values(["gvkey", "datadate"]).reset_index(drop=True)
    if f.duplicated(["gvkey", "datadate"]).any():
        raise ValueError("Duplicate fiscal reports; select an unambiguous vintage first")
    for col in fields:
        if col not in ("gvkey", "datadate", "rdq"):
            f[col] = pd.to_numeric(f[col], errors="coerce")
    fiscal = f.fyearq * 4 + f.fqtr if quarterly else f.fyear
    firms = f.gvkey
    if quarterly and "_calendar_overlap" in f:
        month = f.datadate.dt.year * 12 + f.datadate.dt.month
        near_overlap = f["_calendar_overlap"] | f["_calendar_overlap"].groupby(
            firms, sort=False
        ).shift(fill_value=False)
        broken = (
            fiscal.groupby(firms, sort=False).diff().ne(1).fillna(True)
            | month.groupby(firms, sort=False).diff().ne(3).fillna(True)
        )
        end = f.datadate.dt.to_period("M").dt.to_timestamp("M")
        eligible = end + pd.offsets.MonthEnd(4)
        known = pd.concat([eligible, f.rdq], axis=1).max(axis=1)
        latest = known.groupby(firms, sort=False).cummax()
        prior_latest = latest.groupby(firms, sort=False).shift()
        seen_overlap = f["_calendar_overlap"].groupby(firms, sort=False).cummax()
        # Lags and rolling statistics cannot cross an unresolved fiscal period
        # or a calendar break. For affected histories, also prevent a late
        # publication from feeding a lag before the later row is available.
        restart = (near_overlap & broken) | (seen_overlap & prior_latest.gt(known))
        new_firm = firms.ne(firms.shift()).fillna(True)
        f["_history_segment"] = (new_firm | restart).cumsum()
        firms = f["_history_segment"]

    def lag(series, periods=1):
        previous = series.groupby(firms, sort=False).shift(periods)
        contiguous = fiscal - fiscal.groupby(firms, sort=False).shift(periods) == periods
        return previous.where(contiguous)

    return f, lag


def annual_features(annual, cpi):
    f, lag = _history(annual, ANNUAL_FIELDS)
    v = f[["gvkey", "datadate"]].copy()
    assets = f["at"]
    avg = (assets + lag(assets)) / 2

    def growth(x, periods=1):
        return ratio(x, lag(x, periods)) - 1

    me = (f.prcc_f.abs() * f.csho).where(lambda x: x > 0)
    pref = f.pstkrv.fillna(f.pstkl).fillna(f.pstk).fillna(0)
    equity = f.seq.fillna(f.ceq + f.pstk.fillna(0)).fillna(assets - f["lt"])
    book = equity + f.txditc.fillna(0) - pref
    v["be"] = book.where(book > 0)
    v["op"] = ratio(f.revt - f.cogs - f.xsga.fillna(0) - f.xint.fillna(0), v.be)
    v["inv"] = growth(assets)
    wc = f.act - f.che - f.lct + f.dlc.fillna(0) + f.txp.fillna(0)
    accrual = (f.ib - f.oancf).fillna(wc - lag(wc) - f.dp)
    v["acc"] = ratio(accrual, avg)
    v["absacc"] = v.acc.abs()
    v["age"] = f.groupby("gvkey", sort=False).cumcount()
    v["agr"] = -v.inv
    v["bm"] = ratio(v.be, f.get("dec_me", me).fillna(me))
    v["bm_ia"] = v.bm
    v["cashdebt"] = ratio(f.ib + f.dp, (f["lt"] + lag(f["lt"])) / 2)
    v["cashpr"] = ratio(me + f.dltt - assets, f.che)
    v["cfp"] = ratio(f.oancf.fillna(f.ib - accrual), me)
    v["cfp_ia"] = v.cfp
    ato = ratio(f.sale, avg)
    pm = ratio(f.ib, f.sale)
    v["chatoia"] = ato - lag(ato)
    v["chcsho"] = growth(f.csho)
    v["hire"] = growth(f.emp).fillna(0)
    v["chempia"] = v.hire
    v["chinv"] = ratio(f.invt - lag(f.invt), avg)
    v["chpmia"] = pm - lag(pm)
    dc = f.dcvt.fillna(f.dcpstk - f.pstk.fillna(0))
    v["convind"] = ((dc.fillna(0) != 0) | (f.cshrc.fillna(0) != 0)).astype(float)
    v["currat"] = ratio(f.act, f.lct)
    v["depr"] = ratio(f.dp, f.ppent)
    old_div = lag(f.dvt)
    for name, condition in [
        ("divi", (f.dvt > 0) & old_div.eq(0)),
        ("divo", f.dvt.eq(0) & (old_div > 0)),
    ]:
        v[name] = condition.astype(float).where(old_div.notna() & f.dvt.notna())
    v["dy"] = ratio(f.dvt, me)
    v["egr"] = growth(f.ceq)
    v["ep"] = ratio(f.ib, me)
    v["gma"] = ratio(f.revt - f.cogs, lag(assets))
    capx = f.capx.fillna(f.ppent - lag(f.ppent))
    v["grcapx"] = growth(capx, 2)
    operating = f.rect + f.invt + f.aco - f.ap - f.lco
    long_operating = operating + f.ppent + f.intan + f.ao - f.lo
    v["grltnoa"] = ratio(
        long_operating - lag(long_operating) - (operating - lag(operating) - f.dp), avg
    )
    v["_sale"] = f.sale.where(f.sale > 0)
    v["herf"] = np.nan  # Filled using latest available reports at each formation month.
    ppe = f.ppegt.fillna(f.ppent)
    v["invest"] = ratio(ppe - lag(ppe) + f.invt - lag(f.invt), lag(assets))
    v["lev"] = ratio(f["lt"], me)
    v["lgr"] = growth(f["lt"])
    v["mve_ia"] = me
    v["operprof"] = v.op
    levels = cpi.assign(period=pd.to_datetime(cpi.date).dt.to_period("M")).set_index("period").cpi
    deflator = f.datadate.dt.to_period("M").map(levels)
    investment = ratio(f.xsga, deflator)
    capital = np.full(len(f), np.nan)
    for rows in f.groupby("gvkey", sort=False).indices.values():
        stock, prev_year = np.nan, None
        for i in rows:
            value, year = investment.iat[i], f.fyear.iat[i]
            if pd.notna(value):
                stock = value / 0.25 if pd.isna(stock) else stock * 0.85 ** (year - prev_year) + value
                capital[i], prev_year = stock, year
    v["orgcap"] = ratio(pd.Series(capital), avg)
    v["pchcapx_ia"] = growth(capx)
    v["quick"] = ratio(f.act - f.invt, f.lct)
    v["saleinv"] = ratio(f.sale, f.invt)
    for name, field in [
        ("pchcurrat", "currat"),
        ("pchdepr", "depr"),
        ("pchquick", "quick"),
        ("pchsaleinv", "saleinv"),
    ]:
        v[name] = growth(v[field])
    v["sgr"] = growth(f.sale)
    v["pchgm_pchsale"] = growth(f.sale - f.cogs) - v.sgr
    for field in ("invt", "rect", "xsga"):
        v["pchsale_pch" + field] = v.sgr - growth(f[field])
    v["pctacc"] = ratio(accrual, f.ib.abs().replace(0, 0.01))
    roa, debt, margin, asset_turn = (
        ratio(f.ni, assets),
        ratio(f.dltt, assets),
        ratio(f.sale - f.cogs, f.sale),
        ratio(f.sale, assets),
    )
    score = [
        f.ni > 0,
        f.oancf > 0,
        roa > lag(roa),
        f.oancf > f.ni,
        debt < lag(debt),
        v.currat > lag(v.currat),
        margin > lag(margin),
        asset_turn > lag(asset_turn),
        f.scstkc.eq(0),
    ]
    v["ps"] = pd.concat(score, axis=1).sum(axis=1).where(lag(assets).notna())
    rd_growth = ratio(ratio(f.xrd, assets), ratio(lag(f.xrd), lag(assets, 2))) - 1
    v["rd"] = rd_growth.gt(0.05).astype(float).where(rd_growth.notna())
    v["rd_mve"] = ratio(f.xrd, me)
    v["rd_sale"] = ratio(f.xrd, f.sale)
    v["realestate"] = ratio(f.fatb + f.fatl, ppe)
    v["roic"] = ratio(f.ebit - f.nopi, f.ceq + f["lt"] - f.che)
    v["salecash"] = ratio(f.sale, f.che)
    v["salerec"] = ratio(f.sale, f.rect)
    v["secured"] = ratio(f.dm, f.dltt)
    v["securedind"] = f.dm.ne(0).astype(float).where(f.dm.notna())
    v["sin"] = (
        (
            f.sich.between(2100, 2199)
            | f.sich.between(2080, 2085)
            | f.naicsh.isin([7132, 71312, 713210, 71329, 713290, 72112, 721120])
        )
        .astype(float)
        .where(f.sich.notna() | f.naicsh.notna())
    )
    v["sp"] = ratio(f.sale, me)
    v["tang"] = ratio(f.che + 0.715 * f.rect + 0.547 * f.invt + 0.535 * f.ppent, assets)
    year = f.fyear
    rate = np.select(
        [year <= 1978, year <= 1986, year == 1987, year <= 1992, year <= 2017],
        [0.48, 0.46, 0.40, 0.34, 0.35],
        default=0.21,
    )
    current_tax = (f.txfo + f.txfed).fillna(f.txt - f.txdi)
    v["tb"] = ratio(current_tax / rate, f.ib)
    for key, series in {
        "roa": roa,
        "cfoa": ratio(f.oancf, assets),
        "rd": ratio(f.xrd, assets),
        "capx": ratio(capx, assets),
        "ad": ratio(f.xad, assets),
    }.items():
        v["_ms_" + key] = series
    v["_ms_cash"] = f.oancf.gt(f.ni).astype(float).where(f.oancf.notna() & f.ni.notna())
    return v.replace([np.inf, -np.inf], np.nan)


def quarterly_features(quarterly, annual=None, *, audit_path=None):
    quarterly, audit = _quarter_calendars(quarterly, annual)
    if audit_path is not None:
        audit.to_csv(audit_path, index=False)
    if not audit.empty:
        logging.getLogger(__name__).info(
            "FUNDQ_CALENDAR keys=%s decisions=%s",
            len(audit), audit.decision.value_counts().to_dict(),
        )
    f, lag = _history(quarterly, QUARTERLY_FIELDS, quarterly=True)
    v = f[["gvkey", "datadate", "rdq"]].copy()
    firms = f.get("_history_segment", f.gvkey)

    def volatility(series):
        result = series.groupby(firms, sort=False).transform(
            lambda x: x.rolling(16).std()
        )
        return result.where(lag(f.fqtr, 15).notna())

    v["cash"] = ratio(f.cheq, f.atq)
    v["chtx"] = ratio(f.txtq - lag(f.txtq, 4), lag(f.atq, 4))
    investment = ratio(f.ppentq - lag(f.ppentq), f.saleq.where(f.saleq > 0, 0.01))
    v["cinvest"] = investment - (lag(investment) + lag(investment, 2) + lag(investment, 3)) / 3
    rising = f.ibq > lag(f.ibq)
    spells = (~rising).groupby(firms).cumsum()
    streak = rising.groupby([firms, spells]).cumsum().clip(upper=8)
    v["nincr"] = streak.where(lag(f.ibq).notna())
    v["roaq"] = ratio(f.ibq, lag(f.atq))
    v["roavol"] = volatility(v.roaq)
    eq = f.seqq.fillna(f.ceqq + f.pstkq.fillna(0)).fillna(f.atq - f.ltq)
    v["roeq"] = ratio(f.ibq, lag(eq))
    v["rsup"] = ratio(f.saleq - lag(f.saleq, 4), f.prccq.abs() * f.cshoq)
    wc = f.actq - f.cheq - f.lctq + f.dlcq
    accrual = ratio(wc - lag(wc), f.saleq)
    v["stdacc"] = volatility(accrual)
    v["stdcf"] = volatility(ratio(f.ibq, f.saleq) - accrual)
    v["_ms_salesvol"] = volatility(ratio(f.saleq, lag(f.saleq, 4)) - 1)
    v["ms"] = np.nan  # Computed after joining eligible annual reports and industry peers.
    return v


def finish_peer_features(merged):
    """One firm vote per industry and formation month, even with multiple traded share classes."""
    f = merged.copy()
    keys = ["date", "gvkey"]
    names = ["bm_ia", "cfp_ia", "chatoia", "chempia", "chpmia", "mve_ia", "pchcapx_ia", "tb"]
    peers = f.loc[f.gvkey.notna()].drop_duplicates(keys).copy()
    by_ind = peers.groupby(["date", "sic2"], sort=False)
    for col in names:
        peers[col] = peers[col] - by_ind[col].transform("mean")
    shares = ratio(peers["_sale"], by_ind["_sale"].transform("sum"))
    peers["herf"] = shares.pow(2).groupby([peers.date, peers.sic2]).transform("sum", min_count=1)
    scores = [peers["_ms_cash"]]
    for col in ["_ms_roa", "_ms_cfoa", "_ms_rd", "_ms_capx", "_ms_ad", "roavol", "_ms_salesvol"]:
        med = by_ind[col].transform("median")
        high = col not in ("roavol", "_ms_salesvol")
        passed = peers[col].gt(med) if high else peers[col].lt(med)
        scores.append(passed.astype(float).where(peers[col].notna() & med.notna()))
    peers["ms"] = pd.concat(scores, axis=1).sum(axis=1, min_count=len(scores))
    computed = names + ["herf", "ms"]
    return f.drop(columns=computed, errors="ignore").merge(
        peers[keys + computed], on=keys, how="left", validate="many_to_one"
    )
