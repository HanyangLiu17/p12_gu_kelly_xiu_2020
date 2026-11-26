"""Contract tests for the live-data transformations; all inputs below are invented."""

import numpy as np
import pandas as pd

from gkx.accounting import (
    ANNUAL_FIELDS,
    QUARTERLY_FIELDS,
    annual_features,
    quarterly_features,
    finish_peer_features,
)
from gkx.features import FREQUENCIES


def statements(fields, dates):
    records = []
    for firm in range(3):
        for i, date in enumerate(dates):
            row = dict.fromkeys(fields, 1.0)
            row.update(gvkey=str(firm), datadate=date)
            if "fyear" in fields:
                row.update(
                    fyear=date.year,
                    at=100 + 10 * i,
                    sale=10.0 + firm,
                    ib=5.0,
                    oancf=3.0,
                    csho=12.0,
                    prcc_f=4.0,
                    seq=15.0 + firm,
                    pstkrv=1.0,
                    txditc=0.0,
                    sich=2350,
                )
            else:
                row.update(
                    fyearq=date.year,
                    fqtr=date.quarter,
                    rdq=date + pd.Timedelta(days=60),
                    atq=30.0 + i,
                    ibq=2.0 + i,
                    saleq=5.0 + i,
                    prccq=4.0,
                    cshoq=12.0,
                )
            records.append(row)
    return pd.DataFrame(records)


def test_annual_accounting_and_missing_fiscal_year():
    data = statements(ANNUAL_FIELDS, pd.date_range("1998-12-31", periods=4, freq="YE"))
    cpi = pd.DataFrame({"date": data.datadate.unique(), "cpi": 110.0})
    values = annual_features(data, cpi)
    assert set(FREQUENCIES["annual"]) <= set(values.columns)
    firm = values.loc[values.gvkey.eq("0")].reset_index()
    assert np.isclose(firm.at[1, "acc"], (5 - 3) / 105)
    assert np.isclose(firm.at[1, "bm"], 14 / 48)
    assert np.isclose(firm.at[1, "agr"], -0.1)
    data = data.loc[data.datadate.dt.year.ne(1999)]
    after_gap = annual_features(data, cpi).query('gvkey=="0"').iloc[1]
    assert np.isnan(after_gap.chcsho) and np.isnan(after_gap.agr)


def test_peer_and_quarterly_signals_use_one_vote_per_firm():
    data = statements(ANNUAL_FIELDS, pd.date_range("1998-12-31", periods=5, freq="YE"))
    cpi = pd.DataFrame({"date": data.datadate.unique(), "cpi": 110.0})
    annual = annual_features(data, cpi).groupby("gvkey").tail(1)
    q = quarterly_features(
        statements(QUARTERLY_FIELDS, pd.date_range("1998-03-31", periods=20, freq="QE"))
    )
    assert set(FREQUENCIES["quarterly"]) - {"ear", "aeavol"} <= set(q.columns)
    assert np.isnan(q.loc[q.gvkey.eq("0")].iloc[8].roavol)
    assert q.loc[q.gvkey.eq("0")].iloc[-1].nincr == 8
    current = annual.merge(q.groupby("gvkey").tail(1), on="gvkey").assign(
        date=pd.Timestamp("2003-06-30"), sic2=23
    )
    current = pd.concat([current, current.iloc[[0]]], ignore_index=True)
    peers = finish_peer_features(current)
    assert len(peers) == 4
    assert np.isclose(peers.herf.iloc[0], (10**2 + 11**2 + 12**2) / 33**2)
    np.testing.assert_allclose(peers.bm_ia.iloc[:3], np.array([-1, 0, 1]) / 48, atol=1e-12)
