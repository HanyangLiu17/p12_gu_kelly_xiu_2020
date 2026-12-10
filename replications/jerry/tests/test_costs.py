"""Trading-cost regressions with hand-computed portfolios and frozen scenarios."""

import numpy as np
import pandas as pd
import pytest

from gkx.costs import monthly_costs, parse_cost_grid, summarize_costs
from gkx.portfolios import decile_returns
from gkx.validation import require_passes


def sample():
    dates = pd.date_range("2016-11-30", periods=4, freq="ME")
    rows, trades = [], []
    for weight in ("EW", "VW"):
        for model in ("NN1", "NN3"):
            for i, date in enumerate(dates):
                rows.append((date, model, weight, 11, [0.03, -0.01, 0.025, 0.015][i]))
                if i:
                    trades.append((date, model, weight, 1.5))
    return (
        pd.DataFrame(rows, columns=["date", "model", "weighting", "decile", "realized"]),
        pd.DataFrame(trades, columns=["date", "model", "weighting", "turnover"]),
    )


def test_fee_units_zero_cost_common_calendar_and_period_boundary():
    legs, trades = sample()
    missing = trades.model.eq("NN3") & trades.weighting.eq("EW") & trades.date.eq("2017-01-31")
    result = monthly_costs(legs, trades.loc[~missing], (0, 5, 10, 25, 50))
    no_cost = result[result.cost_bps.eq(0)]
    np.testing.assert_allclose(no_cost.net, no_cost.gross)
    ten = result[result.cost_bps.eq(10) & result.comparable]
    assert set(ten.date.dt.strftime("%Y-%m")) == {"2016-12", "2017-02"}
    np.testing.assert_allclose(ten.fee, 0.0015)
    assert result.fee.dropna().ge(0).all()
    keys = ["date", "model", "weighting"]
    changes = result.sort_values("cost_bps").groupby(keys).net.diff().dropna()
    assert changes.le(1e-12).all()
    summary, paths = summarize_costs(result)
    assert (summary.months_used == 1).all()
    assert set(summary.period) == {"Original", "Update"}
    positive = summary.query("period == 'Update' and cost_bps == 10")
    np.testing.assert_allclose(positive.mean_net, 0.0135)
    np.testing.assert_allclose(positive.break_even_bps, 100.0)
    np.testing.assert_allclose(
        paths[paths.cost_bps.eq(10) & paths.period.eq("Update")].wealth, 1.0135
    )


def test_drift_counts_buys_and_sells_on_both_legs():
    dates = pd.date_range("2020-01-31", periods=2, freq="ME")
    rows = []
    for i, date in enumerate(dates):
        for j in range(10):
            rows.append((date, j, "NN3", j if i == 0 else 9 - j, 1.0, 0.1 if j == 9 else 0.0))
    frames = pd.DataFrame(
        rows, columns=["date", "permno", "model", "prediction", "market_cap", "ret"]
    )
    frames["excess_return"] = frames.ret
    legs, trades = decile_returns(frames)
    # Month 1 long +1 earns 10%; short -1 earns 0. Rotating both legs trades 2 + 1 + 1/1.1.
    np.testing.assert_allclose(trades.turnover, 3 + 1 / 1.1)
    assert len(trades) == 2
    spread = legs.loc[legs.decile.eq(11) & legs.date.eq(dates[0])]
    np.testing.assert_allclose(spread.realized, 0.1)


def test_rejected_scenarios_and_failed_empirical_audit(tmp_path):
    assert parse_cost_grid("10,5,0,5") == (0.0, 5.0, 10.0)
    for grid in ("3,9", "0", "0,-1", "0,inf", "0,nan"):
        with pytest.raises(ValueError):
            parse_cost_grid(grid)
    path = tmp_path / "validation.csv"
    pd.DataFrame(
        {"check": ["historical target", "schema"], "status": ["not applicable", "pass"]}
    ).to_csv(path, index=False)
    require_passes(path)
    pd.DataFrame({"check": ["gross control"], "status": ["outside tolerance"]}).to_csv(
        path, index=False
    )
    with pytest.raises(ValueError, match="gross control"):
        require_passes(path)
