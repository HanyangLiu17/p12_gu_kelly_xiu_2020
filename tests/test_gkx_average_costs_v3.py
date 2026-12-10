"""The final aggregate results use verified full turnover, not a guessed unit."""

import numpy as np
import pandas as pd
import pytest

from gkx_average_costs import estimate


def _table():
    return pd.DataFrame(
        {
            "model": ["NN4", "ENet"],
            "weighting": ["VW", "VW"],
            "mean_ret_pct": [2.0, -0.2],
            "turnover_pct": [120.0, 150.0],
            "months": [360, 360],
            "turnover_months": [359, 359],
            "full_turnover_pct": [240.0, 300.0],
        }
    )


def test_final_aggregate_full_turnover_and_break_even():
    result = estimate(_table(), "one-way")
    assert len(result) == 10
    nn = result[result.model.eq("NN4") & result.cost_bps.eq(25)].iloc[0]
    assert nn.total_traded_pct == 240
    assert nn.est_cost_drag_pp == pytest.approx(0.6)
    assert nn.est_mean_net_pct == pytest.approx(1.4)
    assert nn.break_even_bps == pytest.approx(10000 * 2 / 240)
    assert result.loc[result.model.eq("ENet+H"), "break_even_bps"].isna().all()
    np.testing.assert_allclose(
        result.loc[result.cost_bps.eq(0), "est_mean_net_pct"],
        result.loc[result.cost_bps.eq(0), "mean_gross_pct"],
    )


@pytest.mark.parametrize("units,delta", [("buys-plus-sells", 0.0), ("one-way", 0.001)])
def test_final_aggregate_rejects_disagreeing_conversion(units, delta):
    table = _table()
    table["full_turnover_pct"] += delta
    with pytest.raises(ValueError, match="full_turnover_pct disagrees"):
        estimate(table, units)


def test_legacy_aggregate_supported_without_full_field():
    table = _table().drop(columns="full_turnover_pct")
    one = estimate(table, "one-way")
    full = estimate(
        table.assign(turnover_pct=2 * table.turnover_pct), "buys-plus-sells"
    )
    np.testing.assert_allclose(one.est_mean_net_pct, full.est_mean_net_pct)
