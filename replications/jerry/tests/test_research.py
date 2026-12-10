"""Small, deterministic regressions for timing, portfolio arithmetic and exhibits."""

import json
import struct

import numpy as np
import pandas as pd
import pytest

from gkx.data import prepare_data
from gkx.features import CHARS, MACROS, align_accounts, make_design, rank_and_count
from gkx.figures import write_figures
from gkx.market_features import MARKET_CHARS, market_features
from gkx.portfolios import MODELS, decile_returns
from gkx.tables import comparison, predictive_r2, write_tables
from gkx.training import Design, split


def test_debug_snapshot_parquet_roundtrip(tmp_path):
    snapshot = prepare_data(tmp_path, debug=True)
    manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    panel = pd.read_parquet(snapshot / "panel.parquet", columns=["permno", "date"])
    months = pd.read_parquet(snapshot / "monthly.parquet", columns=["date"])
    coverage = pd.read_parquet(snapshot / "coverage.parquet", columns=["date", "stocks"])

    assert len(panel) == manifest["stock_months"] == coverage.stocks.sum() > 0
    assert not panel.duplicated(["permno", "date"]).any()
    assert len(months) > 0 and months.date.is_unique


def test_coverage_precedes_imputation_and_future_labels_do_not_filter_universe():
    raw = pd.DataFrame(1.0, index=range(4), columns=list(CHARS))
    raw["permno"] = [0, 1, 2, 3]
    raw["date"] = pd.Timestamp("2020-12-31")
    raw["sic2"] = [20, 20, 30, 30]
    raw["excess_return"] = [0.01, 0.02, 0.03, np.nan]
    raw["mom1m"] = [1, 3, np.nan, 2]
    raw[list(MACROS)] = 2.0
    panel, counts = rank_and_count(raw)
    assert len(CHARS) == 94 and len(MACROS) == 8
    assert counts.loc[0, ["stocks", "n_labels", "mom1m"]].to_list() == [4, 3, 3]
    assert panel.mom1m.to_list() == [-1, 1, 0, 0]
    assert pd.isna(panel.excess_return.iloc[-1])
    design = make_design(panel, industries=[20, 30])
    assert design.shape == (4, 94 * 9 + 2)
    assert design["mom1m__macro_dp"].tolist() == [-2, 2, 0, 0]
    assert (design[["sic2_20", "sic2_30"]].sum(axis=1) == 1).all()


def test_fiscal_date_announcement_and_security_link_are_all_required():
    dates = pd.to_datetime(["2020-04-30", "2020-07-31", "2020-08-31", "2020-09-30"])
    panel = pd.DataFrame({"permno": 7, "date": dates})
    links = pd.DataFrame(
        {
            "permno": [7],
            "gvkey": ["a"],
            "linkprim": ["P"],
            "linkdt": [pd.Timestamp("2019-01-01")],
            "linkenddt": [dates[2]],
        }
    )
    filings = pd.DataFrame(
        {
            "gvkey": ["a"],
            "datadate": [pd.Timestamp("2020-03-31")],
            "rdq": [pd.Timestamp("2020-08-02")],
            "signal": [8.0],
        }
    )
    aligned = align_accounts(panel, filings, links, ["signal"], months=4)
    np.testing.assert_allclose(aligned.signal, [np.nan, np.nan, 8, np.nan], equal_nan=True)


def test_split_uses_realization_year_and_ablates_all_interactions():
    dates = pd.to_datetime(["1974-12-31", "1975-01-31", "1986-12-31", "1987-01-31"])
    frame = pd.DataFrame(
        {
            "permno": 7,
            "target_date": dates,
            "date": dates - pd.offsets.MonthEnd(1),
            "excess_return": 0.01,
        }
    )
    train, validate, test = split(frame, year=1987, validation_years=12, start=1957)
    assert train.target_date.dt.year.tolist() == [1974]
    assert validate.target_date.dt.year.tolist() == [1975, 1986]
    assert test.date.iloc[0] == pd.Timestamp("1986-12-31")
    with pytest.raises(ValueError, match="month"):
        split(frame.assign(target_date=frame.date), 1987, 12, 1957)
    design = Design(("bm", "mom1m"), ("macro_dp", "macro_bm"), (12, 23))
    groups = {(kind, name): cols.tolist() for kind, name, cols in design.groups()}
    assert groups["stock", "bm"] == [0, 2, 4]
    assert groups["stock", "ind"] == [6, 7]
    assert groups["macro", "macro_dp"] == [2, 3]


def test_market_characteristics_have_calendar_lags_and_no_future_week():
    days = pd.bdate_range("2016-01-01", "2019-12-31")
    dates = pd.date_range("2016-01-31", "2019-12-31", freq="ME")
    market = pd.DataFrame(
        {"date": days, "mkt_ret": np.random.default_rng(41).normal(0, 0.01, len(days))}
    )
    daily, stocks = [], []
    for stock, monthly_return in [(7, 0.01), (8, 0.02)]:
        daily.append(
            pd.DataFrame(
                {
                    "permno": stock,
                    "date": days,
                    "ret": market.mkt_ret,
                    "price": 20.0,
                    "volume": 5000.0,
                    "shares": 100.0,
                    "bid": 19.0,
                    "ask": 21.0,
                }
            )
        )
        stocks.append(
            pd.DataFrame(
                {
                    "permno": stock,
                    "date": dates,
                    "ret": monthly_return,
                    "price": 20.0,
                    "volume": 10000.0,
                    "shares": 100.0,
                    "market_cap": 2e6,
                    "sic2": 31,
                }
            )
        )
    monthly = pd.concat(stocks, ignore_index=True)
    # Remove a month for one stock. Row-based shifts would compress the gap.
    monthly = monthly.loc[~(monthly.permno.eq(8) & monthly.date.eq("2019-04-30"))]
    daily = pd.concat(daily, ignore_index=True)
    signals = market_features(monthly, daily, market).set_index(["permno", "date"])
    assert tuple(signals.columns) == MARKET_CHARS
    july = signals.loc[(7, pd.Timestamp("2019-07-31"))]
    assert july.beta == pytest.approx(1) and july.baspread == pytest.approx(0.10)
    assert july.mom6m == pytest.approx(1.01**5 - 1)
    assert np.isnan(signals.loc[(8, pd.Timestamp("2019-07-31")), "mom6m"])
    cutoff = pd.Timestamp("2019-08-31")
    early = market_features(
        monthly[monthly.date <= cutoff], daily[daily.date <= cutoff], market[market.date <= cutoff]
    )
    pd.testing.assert_frame_equal(
        early.set_index(["permno", "date"]).sort_index(),
        signals.loc[(slice(None), slice(None, cutoff)), :].sort_index(),
    )


def test_dm_positive_means_column_wins_and_turnover_includes_exits():
    months = pd.date_range("2000-01-31", periods=14, freq="ME")
    forecasts = pd.DataFrame(
        {"date": months, "permno": 17, "excess_return": np.linspace(0.01, 0.06, len(months))}
    )
    errors = pd.concat(
        [
            forecasts.assign(model="OLS", prediction=0.0),
            forecasts.assign(model="OLS-3", prediction=forecasts.excess_return),
        ]
    )
    assert predictive_r2(forecasts.excess_return, np.zeros(len(months))) == 0.0
    assert predictive_r2(forecasts.excess_return, forecasts.excess_return) == 100.0
    assert comparison(errors).loc["OLS", "OLS-3"] > 0
    month = pd.DataFrame(
        {
            "permno": range(10),
            "prediction": np.arange(10) / 100,
            "model": "OLS-3",
            "ret": 0.0,
            "excess_return": 0.0,
            "market_cap": 1.0,
        }
    )
    first = month.assign(date=months[0])
    second = month.assign(date=months[1], permno=month.permno.replace({0: 100, 9: 109}))
    legs, turnover = decile_returns(pd.concat([first, second]))
    assert set(turnover.turnover) == {4.0}  # Two unit legs each fully replaced.
    assert set(legs.decile) == set(range(1, 12))
    first.loc[first.permno.eq(0), ["ret", "excess_return"]] = np.nan
    legs, turnover = decile_returns(pd.concat([first, second]))
    vw = legs.loc[legs.date.eq(months[0]) & legs.weighting.eq("VW")].set_index("decile")
    assert vw.loc[10, "realized"] == 0
    assert vw.loc[[1, 11], "realized"].isna().all() and vw.loc[1, "predicted"] == 0
    assert turnover.turnover.isna().all()


def test_nine_exhibits_match_the_supplied_crop_sizes_and_grids(tmp_path):
    rng = np.random.default_rng(512)
    dates = pd.date_range("2000-06-30", periods=12, freq="ME")
    n = 40
    panel = pd.DataFrame({"date": np.repeat(dates, n), "permno": np.tile(np.arange(n), len(dates))})
    panel["target_date"] = panel.date + pd.offsets.MonthEnd(1)
    panel["market_cap"] = 100.0 + panel.permno
    panel["sp500"] = panel.permno % 2 == 0
    panel["exchcd"] = 1
    for field in ("sort_bm", "sort_op", "sort_inv", "sort_mom"):
        panel[field] = rng.uniform(0.01, 1.0, len(panel))
    actual = rng.normal(0.008, 0.03, len(panel))
    pred = pd.concat(
        [
            panel[["target_date", "permno", "market_cap"]]
            .rename(columns={"target_date": "date"})
            .assign(
                ret=actual + 0.001,
                excess_return=actual,
                prediction=rng.normal(0, 0.01, len(panel)),
                model=m,
            )
            for m in MODELS
        ],
        ignore_index=True,
    )
    monthly = pd.DataFrame(
        {"date": dates + pd.offsets.MonthEnd(1), "sp500_return": 0.01, "rf": 0.001, "recession": 0}
    )
    for factor in ("mktrf", "smb", "hml", "rmw", "cma", "mom"):
        monthly[factor] = rng.normal(0, 0.01, len(monthly))
    importance = pd.DataFrame(
        [
            (2001, m, kind, v, rng.uniform())
            for m in MODELS[2:]
            for kind, variables in [("stock", (*CHARS, "ind")), ("macro", MACROS)]
            for v in variables
        ],
        columns=["year", "model", "kind", "variable", "delta_r2"],
    )
    legs, turnover = decile_returns(pred)
    tables = write_tables(tmp_path, pred, importance, panel, monthly, legs, turnover)
    assert {k: t.shape for k, t in tables.items()} == {
        1: (3, 13),
        3: (12, 12),
        4: (8, 11),
        5: (30, 12),
        7: (132, 4),
        8: (16, 12),
    }
    np.testing.assert_allclose(tables[4].sum(axis=0), 100.0)
    write_figures(tmp_path, importance, legs, monthly)
    sizes = {
        "table_01": (1314, 818),
        "table_03": (1330, 786),
        "table_04": (1280, 990),
        "table_05": (1164, 1440),
        "table_07": (914, 1540),
        "table_08": (918, 804),
        "figure_04": (982, 1270),
        "figure_05": (976, 1288),
        "figure_09": (958, 560),
    }
    for name, size in sizes.items():
        assert struct.unpack(">II", (tmp_path / f"{name}.png").read_bytes()[16:24]) == size
        assert (tmp_path / f"{name}.pdf").read_bytes().startswith(b"%PDF-")
    heat = pd.read_csv(tmp_path / "figure_05.csv")
    assert heat.pivot(index="variable", columns="model", values="color_strength").shape == (95, 11)
