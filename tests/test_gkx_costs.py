"""Offline unit tests for the GKX transaction-cost extension."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gkx_costs import (
    monthly_net_returns,
    parse_cost_grid,
    summarize_transaction_costs,
    write_cost_exhibits,
)


def _sample_portfolios():
    dates = pd.date_range("2000-01-31", periods=6, freq="ME")
    deciles = []
    turnover = []
    for model, gross, full_turn in (("OLS-3", 0.010, 1.0), ("NN4", 0.025, 2.5)):
        for weighting in ("VW", "EW"):
            for i, dt in enumerate(dates):
                ret = gross + (0.004 if i % 2 == 0 else -0.002)
                deciles.append(
                    {
                        "target_date": dt,
                        "model": model,
                        "weighting": weighting,
                        "decile": "H-L",
                        "excess_return": ret,
                    }
                )
                turnover.append(
                    {
                        "target_date": dt,
                        "model": model,
                        "weighting": weighting,
                        "turnover": 0.5 * full_turn,
                        "full_turnover": full_turn,
                    }
                )
    return pd.DataFrame(deciles), pd.DataFrame(turnover)


def test_parse_cost_grid_requires_zero_control():
    assert parse_cost_grid([50, 0, 10, 5, 25, 10]) == (0.0, 5.0, 10.0, 25.0, 50.0)
    with pytest.raises(ValueError, match="including 0"):
        parse_cost_grid([5, 10, 25])


def test_zero_cost_recovers_gross_and_costs_reduce_net_monotonically(tmp_path):
    deciles, turnover = _sample_portfolios()
    monthly = monthly_net_returns(deciles, turnover, cost_grid=(0, 5, 10, 25, 50))
    zero = monthly.loc[monthly["cost_bps"].eq(0.0)]
    np.testing.assert_allclose(zero["net_return"], zero["gross_return"])

    summary = summarize_transaction_costs(monthly)
    for (_, _), grp in summary.groupby(["weighting", "model"]):
        ordered = grp.sort_values("cost_bps")
        assert ordered["net_mean_pct"].is_monotonic_decreasing
        assert ordered["net_sharpe"].is_monotonic_decreasing
        assert ordered["break_even_bps"].iloc[0] == pytest.approx(
            10_000.0 * (ordered["gross_mean_pct"].iloc[0] / 100.0) / (ordered["full_turnover_pct"].iloc[0] / 100.0)
        )

    outputs = write_cost_exhibits(deciles, turnover, tmp_path, label="Synthetic")
    assert outputs["table_costs"].is_file()
    assert outputs["cost_sensitivity"].is_file()
    assert outputs["figure_costs"].read_bytes().startswith(b"\x89PNG")
