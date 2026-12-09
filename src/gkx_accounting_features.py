"""Compustat characteristics and point-in-time CCM link handling for GKX.

Feature names follow the paper's Table A.6. Definitions use the paper, the
papers cited in its Internet Appendix, and the data reference linked by its
authors at https://feng-cityuhk.github.io/EquityCharacteristicsSAS/.
"""

import numpy as np
import pandas as pd

_ANNUAL_FIELDS = """
    act at che dlc dltt dp dvt emp ib invt lct lt oancf ppent ppegt prcc_f csho ceq
    seq txditc pstkrv pstkl pstk cogs sale revt xsga xint xrd rect txp ebit nopi capx
    ap dm dc cshrc fatb fatl aco intan ao lco lo ni scstkc txfo txfed txt txdi xad
""".split()
_QUARTERLY_FIELDS = """
    atq cheq ibq ltq ceqq seqq pstkrq pstkq txtq saleq ppentq actq lctq dlcq prccq cshoq
    ear aeavol
""".split()
_ANNUAL_PEERS = {
    "bm_ia": "bm",
    "cfp_ia": "cfp",
    "chatoia": "_chato",
    "chempia": "hire",
    "chpmia": "_chpm",
    "mve_ia": "_fiscal_cap",
    "pchcapx_ia": "_pchcapx",
    "tb": "_tb",
}


def _ratio(a, b):
    return a / b.where(b.ne(0))


def _account_frame(frame, fields):
    out = frame.copy()
    out["gvkey"] = out.gvkey.astype("string")
    out["datadate"] = pd.to_datetime(out.datadate)
    if (
        out[["gvkey", "datadate"]].isna().any().any()
        or out.duplicated(["gvkey", "datadate"]).any()
    ):
        raise ValueError(
            "Compustat inputs must have unique, nonmissing gvkey–datadate keys"
        )
    out["rdq"] = pd.to_datetime(out["rdq"]) if "rdq" in out else pd.NaT
    for name in fields:
        out[name] = pd.to_numeric(out[name], errors="raise") if name in out else np.nan
    return out.sort_values(["gvkey", "datadate"], ignore_index=True)


def _available_date(frame, lag):
    scheduled = (frame.datadate.dt.to_period("M") + lag).dt.to_timestamp("M")
    return pd.concat([scheduled, frame.rdq], axis=1).max(axis=1)


def _history(data, months):
    positions = data.datadate.dt.year * 12 + data.datadate.dt.month
    availability = _available_date(data, 6 if months == 12 else 4)

    def previous(values, periods=1):
        distance = positions - positions.groupby(data.gvkey).shift(periods)
        previous_available = availability.groupby(data.gvkey).shift(periods)
        expected_window = distance.between(periods * months - 1, periods * months + 1)
        observable = previous_available.le(availability)
        return (
            values.groupby(data.gvkey)
            .shift(periods)
            .where(expected_window & observable)
        )

    return previous


def _growth(values, history, periods=1):
    return _ratio(values, history(values, periods)) - 1


def _organizational_capital(data, cpi, average_assets):
    if cpi is None:
        return pd.Series(np.nan, index=data.index)
    prices = cpi.copy()
    prices["date"] = pd.to_datetime(prices.date).dt.to_period("M")
    if prices.date.isna().any() or prices.date.duplicated().any():
        raise ValueError("CPI input must have one value per month")
    deflator = data.datadate.dt.to_period("M").map(prices.set_index("date").cpi)
    real_sga = _ratio(data.xsga, deflator.where(deflator.gt(0)) / 100)
    capital = pd.Series(np.nan, index=data.index)
    prior_fiscal = _history(data, 12)(data.datadate)
    for _, rows in data.groupby("gvkey", sort=False):
        previous_capital = np.nan
        for idx in rows.index:
            current_sga = real_sga.at[idx]
            if pd.isna(current_sga):
                previous_capital = np.nan
                continue
            if pd.isna(previous_capital) or pd.isna(prior_fiscal.at[idx]):
                previous_capital = current_sga / (0.1 + 0.15)
                continue
            previous_capital = 0.85 * previous_capital + current_sga
            capital.at[idx] = previous_capital
    return _ratio(capital, average_assets)


def annual_features(frame, *, cpi=None):
    """Compute annual characteristics using one firm and its own fiscal history."""
    a = _account_frame(frame, _ANNUAL_FIELDS)
    prev = _history(a, 12)
    fields = a[["gvkey", "datadate", "rdq"]].copy()
    avg_assets = (a["at"] + prev(a["at"])) / 2

    def change(values):
        return values - prev(values)

    preferred = a.pstkrv.fillna(a.pstkl).fillna(a.pstk)
    equity = a.seq.fillna(a.ceq + preferred.fillna(0)).fillna(a["at"] - a["lt"])
    be = equity + a.txditc.fillna(0) - preferred.fillna(0)
    be = be.where(be.gt(0))
    cap = a.prcc_f.abs() * a.csho
    cap = cap.where(cap.gt(0))
    fields["_fiscal_cap"] = cap
    fields["_book_equity"] = be
    fields["_sales"] = a.sale
    fields["bm"] = _ratio(be, cap)
    fallback_accrual = (
        change(a.act)
        - change(a.che)
        - (change(a.lct) - change(a.dlc.fillna(0)) - change(a.txp.fillna(0)))
        - a.dp
    )
    accrual = (a.ib - a.oancf).fillna(fallback_accrual)
    cashflow = a.oancf.fillna(a.ib - fallback_accrual)
    fields["acc"] = _ratio(accrual, avg_assets)
    fields["absacc"] = fields.acc.abs()
    fields["pctacc"] = _ratio(accrual, a.ib.abs().mask(a.ib.eq(0), 0.01))
    fields["age"] = (a.groupby("gvkey").cumcount() + 1).astype(float)
    has_prev = prev(a.datadate).notna()
    # The authors' public datashare reports negative asset growth. The local
    # Compustat comparison matches that sign on 97.6% of paired observations.
    fields["agr"] = -_growth(a["at"], prev)
    for name, values in (
        ("chcsho", a.csho),
        ("lgr", a["lt"]),
        ("egr", a.ceq),
        ("hire", a.emp),
        ("sgr", a.sale),
    ):
        fields[name] = _growth(values, prev)
    for name, num, den in (
        ("cashdebt", a.ib + a.dp, (a["lt"] + prev(a["lt"])) / 2),
        ("cashpr", cap + a.dltt - a["at"], a.che),
        ("cfp", cashflow, cap),
        ("depr", a.dp, a.ppent),
        ("dy", a.dvt, cap),
        ("ep", a.ib, cap),
        ("gma", a.revt.fillna(a.sale) - a.cogs, prev(a["at"])),
        ("chinv", change(a.invt), avg_assets),
        ("lev", a["lt"], cap),
        ("rd_mve", a.xrd, cap),
        ("rd_sale", a.xrd, a.sale),
        ("realestate", a.fatb + a.fatl, a.ppegt.fillna(a.ppent)),
        ("roic", a.ebit - a.nopi, a.ceq + a["lt"] - a.che),
        ("salecash", a.sale, a.che),
        ("saleinv", a.sale, a.invt),
        ("salerec", a.sale, a.rect),
        ("secured", a.dm, a.dltt),
        ("sp", a.sale, cap),
        ("tang", a.che + 0.715 * a.rect + 0.547 * a.invt + 0.535 * a.ppent, a["at"]),
    ):
        fields[name] = _ratio(num, den)
    fields["_chpm"] = change(_ratio(a.ib, a.sale))
    fields["_chato"] = change(_ratio(a.sale, avg_assets))
    ppent = a.ppegt.fillna(a.ppent)
    fields["invest"] = _ratio(change(ppent) + change(a.invt), prev(a["at"]))
    capx = a.capx.fillna(change(a.ppent))
    fields["_pchcapx"] = _growth(capx, prev)
    fields["grcapx"] = _growth(capx, prev, 2)
    operating_assets = (
        a.rect + a.invt + a.ppent + a.aco + a.intan + a.ao - a.ap - a.lco - a.lo
    )
    working_cap = a.rect + a.invt + a.aco - a.ap - a.lco
    fields["grltnoa"] = _ratio(
        change(operating_assets) - change(working_cap) + a.dp, avg_assets
    )
    current_assets = a.act.fillna(a.che + a.rect + a.invt)
    current_liabilities = a.lct.fillna(a.ap)
    fields["currat"] = _ratio(current_assets, current_liabilities)
    fields["quick"] = _ratio(current_assets - a.invt, current_liabilities)
    for current, name in (
        ("currat", "pchcurrat"),
        ("quick", "pchquick"),
        ("depr", "pchdepr"),
        ("saleinv", "pchsaleinv"),
    ):
        fields[name] = _growth(fields[current], prev)
    for values, name in (
        (a.invt, "pchsale_pchinvt"),
        (a.rect, "pchsale_pchrect"),
        (a.xsga, "pchsale_pchxsga"),
    ):
        fields[name] = fields.sgr - _growth(values, prev)
    fields["pchgm_pchsale"] = _growth(a.sale - a.cogs, prev) - fields.sgr
    # Binary and composite indicators follow Green–Hand–Zhang SAS conventions
    # (else-0 defaults within Compustat observations, missing on first record).
    last_dividend = prev(a.dvt)
    fields["divi"] = (
        (a.dvt.gt(0) & (last_dividend.isna() | last_dividend.eq(0)))
        .astype(float)
        .where(has_prev)
    )
    fields["divo"] = (
        ((a.dvt.isna() | a.dvt.eq(0)) & last_dividend.gt(0))
        .astype(float)
        .where(has_prev)
    )
    fields["convind"] = (
        (a.dc.notna() & a.dc.ne(0)) | (a.cshrc.notna() & a.cshrc.ne(0))
    ).astype(float)
    fields["securedind"] = (a.dm.notna() & a.dm.ne(0)).astype(float)
    sic = (
        pd.to_numeric(a["sic"], errors="coerce")
        if "sic" in a
        else pd.Series(np.nan, index=a.index)
    )
    naics = (
        a["naics"].astype("string")
        if "naics" in a
        else pd.Series(pd.NA, index=a.index, dtype="string")
    )
    fields["sin"] = (
        sic.between(2100, 2199)
        | sic.between(2080, 2085)
        | naics.str.match(r"^(?:7132|71312|72112)", na=False)
    ).astype(float)
    rd_intensity = _ratio(a.xrd, a["at"])
    fields["rd"] = _growth(rd_intensity, prev).gt(0.05).astype(float).where(has_prev)
    revenue = a.revt.fillna(a.sale)
    op_cost_known = a[["cogs", "xsga", "xint"]].notna().any(axis=1)
    op_num = revenue - a.cogs.fillna(0) - a.xsga.fillna(0) - a.xint.fillna(0)
    fields["operprof"] = _ratio(op_num, be).where(op_cost_known)
    fields["orgcap"] = _organizational_capital(a, cpi, avg_assets)

    roa = _ratio(a.ni, a["at"])
    debt = _ratio(a.dltt, a["at"])
    margin = _ratio(a.sale - a.cogs, a.sale)
    asset_turn = _ratio(a.sale, a["at"])
    fields["ps"] = (
        a.ni.gt(0).astype(float)
        + a.oancf.gt(0).astype(float)
        + roa.gt(prev(roa)).astype(float)
        + a.oancf.gt(a.ni).astype(float)
        + debt.lt(prev(debt)).astype(float)
        + fields.currat.gt(prev(fields.currat)).astype(float)
        + margin.gt(prev(margin)).astype(float)
        + asset_turn.gt(prev(asset_turn)).astype(float)
        + a.scstkc.eq(0).astype(float)
    ).where(has_prev)
    fields["_ms_roa"] = _ratio(a.ni, avg_assets)
    fields["_ms_cfroa"] = _ratio(a.oancf.fillna(a.ib + a.dp), avg_assets)
    fields["_ms_rnd"] = _ratio(a.xrd, avg_assets)
    fields["_ms_capex"] = _ratio(capx, avg_assets)
    fields["_ms_ad"] = _ratio(a.xad, avg_assets)
    fields["_ms_cash_over_earnings"] = a.oancf.gt(a.ni).astype(float).where(has_prev)
    fiscal_year = (
        pd.to_numeric(a["fyear"], errors="raise")
        if "fyear" in a
        else a.datadate.dt.year
    )
    tax_rate = np.select(
        [
            fiscal_year.le(1978),
            fiscal_year.le(1986),
            fiscal_year.eq(1987),
            fiscal_year.le(1992),
            fiscal_year.le(2017),
        ],
        [0.48, 0.46, 0.40, 0.34, 0.35],
        default=0.21,
    )
    current_tax = (a.txfo + a.txfed).fillna(a.txt - a.txdi)
    fields["_tb"] = _ratio(current_tax / tax_rate, a.ib).mask(
        current_tax.gt(0) & a.ib.le(0), 1
    )
    return fields


def _rolling_quarterly(values, data, quarters=16):
    previous = _history(data, 3)
    eligible = (
        pd.concat([previous(data.datadate, k) for k in range(1, quarters)], axis=1)
        .notna()
        .all(axis=1)
    )
    return (
        values.groupby(data.gvkey)
        .transform(lambda x: x.rolling(quarters, min_periods=quarters).std())
        .where(eligible)
    )


def quarterly_features(frame):
    """Compute quarterly characteristics before assigning publication dates."""
    q = _account_frame(frame, _QUARTERLY_FIELDS)
    prev = _history(q, 3)
    fields = q[["gvkey", "datadate", "rdq", "ear", "aeavol"]].copy()
    fields["cash"] = _ratio(q.cheq, q.atq)
    fields["chtx"] = _ratio(q.txtq - prev(q.txtq, 4), prev(q.atq, 4))
    sales = q.saleq.mask(q.saleq.le(0), 0.01)
    investment = _ratio(q.ppentq - prev(q.ppentq), sales)
    prior_investment = pd.concat([prev(investment, k) for k in (1, 2, 3)], axis=1).mean(
        axis=1
    )
    fields["cinvest"] = investment - prior_investment
    prior_equity = q.seqq.fillna(q.ceqq + q.pstkrq.fillna(q.pstkq).fillna(0)).fillna(
        q.atq - q.ltq
    )
    fields["roaq"] = _ratio(q.ibq, prev(q.atq))
    fields["roeq"] = _ratio(q.ibq, prev(prior_equity))
    quarterly_cap = q.prccq.abs() * q.cshoq
    fields["rsup"] = _ratio(q.saleq - prev(q.saleq, 4), quarterly_cap)
    earn_growth = q.ibq - prev(q.ibq)
    increases = pd.concat(
        [earn_growth, *(prev(earn_growth, k) for k in range(1, 8))], axis=1
    )
    fields["nincr"] = (
        increases.gt(0).cumprod(axis=1).sum(axis=1).where(earn_growth.notna())
    )
    working_capital = q.actq - q.cheq - q.lctq + q.dlcq.fillna(0)
    accrual = _ratio(working_capital - prev(working_capital), sales)
    cash_flow = _ratio(q.ibq, sales) - accrual
    fields["roavol"] = _rolling_quarterly(fields.roaq, q)
    fields["stdacc"] = _rolling_quarterly(accrual, q)
    fields["stdcf"] = _rolling_quarterly(cash_flow, q)
    fields["_ms_sgrvol"] = _rolling_quarterly(fields.rsup, q)
    return fields


def attach_accounts(panel, links, frequency, accounts):
    """Select the most recent eligible fiscal period on each active CCM link."""
    if accounts is None or accounts.empty:
        return panel
    lag = {"annual": 6, "quarterly": 4}[frequency]
    accounts = accounts.copy()
    accounts["available_date"] = _available_date(accounts, lag)
    # A late filing of an older period cannot supersede a newer report already public.
    accounts = accounts.sort_values(["available_date", "datadate"])
    latest_fiscal = accounts.groupby("gvkey").datadate.cummax()
    accounts = accounts.loc[accounts.datadate.eq(latest_fiscal)].drop_duplicates(
        ["gvkey", "available_date"], keep="last"
    )
    links = links.copy()
    if "linktype" in links:
        links = links.loc[links.linktype.isin(["LC", "LU"])]
    primary = (
        links["linkprim"] if "linkprim" in links else pd.Series("P", index=links.index)
    )
    links = links.loc[primary.isin(["P", "C"])].assign(
        link_priority=primary.map({"P": 0, "C": 1})
    )
    candidates = (
        panel[["permno", "date"]]
        .assign(position=np.arange(len(panel)))
        .merge(links, on="permno")
    )
    active = candidates.linkdt.le(candidates.date) & (
        candidates.linkenddt.isna() | candidates.linkenddt.ge(candidates.date)
    )
    candidates = candidates.loc[active & candidates.gvkey.notna()].sort_values("date")
    merge = pd.merge_asof(
        candidates,
        accounts,
        left_on="date",
        right_on="available_date",
        by="gvkey",
        direction="backward",
    )
    # Preserve link priority before ranking candidate report dates.
    merge = merge.sort_values(
        ["position", "link_priority", "datadate", "linkdt", "gvkey"],
        ascending=[True, True, False, False, True],
    )
    merge = merge.drop_duplicates("position").set_index("position").reindex(panel.index)
    retained = merge[accounts.columns.difference(["gvkey", "rdq"], sort=False)].rename(
        columns={
            "datadate": f"{frequency}_datadate",
            "available_date": f"{frequency}_available_date",
        }
    )
    if "event_end" in retained:
        future_event = retained.event_end.gt(panel.date)
        retained.loc[future_event, ["aeavol", "ear"]] = np.nan
        retained = retained.drop(columns="event_end")
    shared = panel.columns.intersection(retained.columns)
    retained.loc[:, shared] = panel[shared].combine_first(retained[shared])
    return panel.drop(columns=shared).join(retained)


def finish_peer_features(panel):
    """Calculate peer aggregates from observations known in each formation month."""
    result = panel.copy()
    industry = [result.date, result.sic2]
    for output, source in _ANNUAL_PEERS.items():
        if source in result:
            derived = result[source] - result[source].groupby(industry).transform(
                "mean"
            )
            result[output] = (
                result[output].fillna(derived) if output in result else derived
            )
    if "_sales" in result:
        sales = result._sales.where(result._sales.gt(0))
        industry_share = _ratio(sales, sales.groupby(industry).transform("sum"))
        concentration = (
            industry_share.pow(2).groupby(industry).transform("sum", min_count=1)
        )
        if "herf" not in result:
            result["herf"] = concentration.where(sales.notna())
    ms_hi = ["_ms_roa", "_ms_cfroa", "_ms_rnd", "_ms_capex", "_ms_ad"]
    ms_lo = ["roavol", "_ms_sgrvol"]
    if set(ms_hi + ms_lo + ["_ms_cash_over_earnings"]).issubset(result):
        hi_values = result[ms_hi]
        lo_values = result[ms_lo]
        hi_median = hi_values.groupby(industry).transform("median")
        lo_median = lo_values.groupby(industry).transform("median")
        score = (
            hi_values.gt(hi_median).astype(float).sum(axis=1)
            + lo_values.lt(lo_median).astype(float).sum(axis=1)
            + result["_ms_cash_over_earnings"].fillna(0.0)
        )
        if {"annual_datadate", "quarterly_datadate"}.issubset(result):
            score = score.where(
                result["annual_datadate"].notna() & result["quarterly_datadate"].notna()
            )
        result["ms"] = result["ms"].fillna(score) if "ms" in result else score
    return result
