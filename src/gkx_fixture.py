"""Generate a deterministic local fixture with known predictability for integration tests."""

import numpy as np
import pandas as pd

from gkx_inputs import MACRO_COLUMNS


def make_fixture(characteristics):
    """Return monthly input data with two original and two updated OOS years."""
    rng = np.random.default_rng(32800)
    stocks = 64
    date = pd.date_range("2009-12-31", "2016-12-31", freq="ME")
    monthly = pd.DataFrame({"date": date, "rf": 0.002})
    for col in MACRO_COLUMNS:
        monthly[col] = rng.normal(0, 0.3, len(date))
    for col in ("mktrf", "smb", "hml", "rmw", "cma", "mom"):
        monthly[col] = rng.normal(0, 0.03, len(date))
    monthly["sp500_return"] = monthly.rf + monthly.mktrf
    monthly["recession"] = monthly.date.dt.year.eq(2015).astype(int)
    equity = np.exp(np.linspace(3, 8, stocks))
    stock_ids = np.arange(101, 101 + stocks)
    data = []
    next_ret = rng.normal(0, 0.045, size=stocks)
    for row in monthly.itertuples(index=False):
        x = rng.standard_normal((stocks, len(characteristics)))
        formation = pd.DataFrame(x, columns=list(characteristics))
        for sorter in ("sort_bm", "sort_inv", "sort_op", "sort_mom"):
            formation[sorter] = rng.normal(size=stocks)
        formation["permno"] = stock_ids
        formation["date"] = row.date
        formation["ret"] = next_ret
        formation["market_cap"] = equity * np.exp(rng.normal(0, 0.08, stocks))
        formation["exchcd"] = np.where(stock_ids % 3 == 0, 3, 1)
        formation["sp500"] = stock_ids > 145
        formation["sic2"] = stock_ids % 7 + 10
        formation["price"] = formation.market_cap / 10
        formation["shares"] = 10.0
        formation["volume"] = rng.uniform(0.1, 4, stocks)
        formation["prior_dec_market_cap"] = equity
        next_ret = (
            0.002
            + 0.035 * x[:, 0]
            + 0.008 * x[:, 1] * row.macro_dp
            + rng.normal(0, 0.04, stocks)
        )
        x[rng.random(x.shape) < 0.03] = np.nan
        formation[list(characteristics)] = x
        data.append(formation)
    return pd.concat(data, ignore_index=True), monthly
