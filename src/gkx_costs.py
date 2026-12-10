"""Unified fixed-trade transaction-cost stress test on GKX long-short portfolios.

Every strategy uses the common observed monthly return and full two-way trade
calendar. Returns, traded capital and risk measures are decimal fractions;
scenario fees and break-even thresholds are basis points per traded dollar.
The same engine supplies legacy replication exhibits and the full extension.
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from gkx_exhibits import MODEL_ORDER

matplotlib.use("Agg")
from matplotlib import pyplot as plt

DEFAULT_COST_GRID = (0.0, 5.0, 10.0, 25.0, 50.0)
COST_PLOT_MODELS = MODEL_ORDER[1:]
DISPLAY_LABELS = {"ENet": "ENet+H", "GLM": "GLM+H", "GBRT": "GBRT+H"}


def parse_cost_grid(cost_grid=DEFAULT_COST_GRID):
    """Validate distinct nonnegative cost levels in bps, including the 0 bps control."""
    values = tuple(sorted({float(x) for x in cost_grid}))
    if (
        len(values) < 2
        or values[0] != 0.0
        or not np.isfinite(values).all()
        or any(v < 0 for v in values)
    ):
        raise ValueError(
            "Provide at least two finite nonnegative cost levels in bps including 0"
        )
    return values


GROUPS = ["period", "weighting", "model", "cost_bps"]
BASE_KEYS = ["period", "target_date", "model", "weighting"]
MODEL_FAMILIES = {
    "OLS-3": "Simple linear benchmark",
    "ENet": "Regularized / dimension reduction",
    "PCR": "Regularized / dimension reduction",
    "PLS": "Regularized / dimension reduction",
    "GLM": "Nonlinear additive",
    "RF": "Tree",
    "GBRT": "Tree",
    **{f"NN{i}": "Neural network" for i in range(1, 6)},
}


def common_baseline(baseline):
    """Validate the monthly key grid and derive one strict common calendar.

    Missing numeric observations remain missing. Every month/model/weight
    combination must have an explicit row; an omitted month is a data error,
    rather than a reason to shorten or bridge the investment path.
    """
    required = set(BASE_KEYS) | {"gross_return", "traded_fraction"}
    absent = required - set(baseline)
    if absent or baseline.empty:
        raise ValueError(f"Expected nonempty cost baseline; missing {sorted(absent)}")
    data = baseline.copy()
    data["target_date"] = pd.to_datetime(data.target_date, errors="raise")
    if data[BASE_KEYS].isna().any(axis=None) or data.duplicated(BASE_KEYS).any():
        raise ValueError("Duplicate or missing monthly cost keys")
    if (
        not data.target_date.dt.is_month_end.all()
        or not data.target_date.eq(data.target_date.dt.normalize()).all()
    ):
        raise ValueError("Expected month-end return dates")
    for field in ("gross_return", "traded_fraction"):
        data[field] = pd.to_numeric(data[field], errors="raise")
        if np.isinf(data[field]).any():
            raise ValueError(f"Infinite {field}")
    if data.traded_fraction.dropna().lt(0).any():
        raise ValueError("Traded fraction must be nonnegative")
    if "flat_signal" not in data:
        data["flat_signal"] = pd.NA
    if not data.flat_signal.dropna().isin([True, False]).all():
        raise ValueError("Invalid flat-signal flag")
    data["flat_signal"] = data.flat_signal.astype("boolean")
    # The same methods and weightings must be evaluated throughout each period.
    expected_models = tuple(data.model.unique())
    expected_weights = tuple(data.weighting.unique())
    for period, part in data.groupby("period", sort=False):
        calendar = pd.period_range(
            part.target_date.min(), part.target_date.max(), freq="M"
        ).to_timestamp("M")
        keys = ["target_date", "model", "weighting"]
        expected = pd.MultiIndex.from_product(
            [calendar, expected_models, expected_weights], names=keys
        )
        actual = pd.MultiIndex.from_frame(part[keys])
        if len(actual) != len(expected) or len(expected.difference(actual)):
            raise ValueError(f"{period}: incomplete model/weighting/month cost grid")
    data["paired"] = data.gross_return.notna() & data.traded_fraction.notna()
    data["comparable"] = data.groupby(["period", "target_date"]).paired.transform("all")
    return data.sort_values(BASE_KEYS, ignore_index=True)


def apply_costs(monthly, cost_grid=DEFAULT_COST_GRID):
    """Calculate all scenarios, retaining missing observations and full gross returns."""
    monthly = common_baseline(monthly)
    result = monthly.merge(
        pd.DataFrame({"cost_bps": parse_cost_grid(cost_grid)}), how="cross"
    )
    result["cost_drag"] = result.traded_fraction * result.cost_bps / 10_000
    # A genuine zero-fee experiment recovers the original gross series even
    # when the first rebalance is unobserved. Comparisons still use common months.
    result.loc[result.cost_bps.eq(0), "cost_drag"] = 0.0
    result["net_return"] = result.gross_return - result.cost_drag
    return result.sort_values(GROUPS + ["target_date"], ignore_index=True)


def _path(returns, comparable):
    """Compound from the first common month, never bridging an internal gap.

    Wealth is a unit-capital excess-return illustration. An internal gap or a
    nonpositive wealth factor invalidates the whole-window cumulative return and
    drawdown. The observed continuous prefix remains available for plotting.
    """
    wealth = pd.Series(np.nan, index=returns.index, dtype=float)
    drawdown = wealth.copy()
    positions = np.flatnonzero(comparable.to_numpy())
    if not len(positions):
        return wealth, drawdown, "no_common_months", np.nan, np.nan, np.nan
    first, last = positions[0], positions[-1]
    value, peak, status = 1.0, 1.0, "complete_common_window"
    for i in range(first, last + 1):
        if not comparable.iloc[i]:
            status = "internal_gap"
            break
        factor = 1 + returns.iloc[i]
        if not np.isfinite(factor) or factor <= 0:
            status = "nonpositive_wealth"
            break
        value *= factor
        if not np.isfinite(value) or value <= 0:
            status = "invalid_wealth"
            break
        peak = max(peak, value)
        wealth.iloc[i] = value
        drawdown.iloc[i] = 1 - value / peak
    if status != "complete_common_window":
        return wealth, drawdown, status, np.nan, np.nan, np.nan
    maximum = float(drawdown.max())
    # GKX Table 8 reports a peak-to-trough cumulative log-return difference.
    log_wealth = np.log(wealth.iloc[first : last + 1].to_numpy())
    log_peak = np.maximum.accumulate(np.r_[0.0, log_wealth])[1:]
    log_drawdown = float(np.max(log_peak - log_wealth))
    return wealth, drawdown, status, value - 1, maximum, log_drawdown


def summarize_costs(monthly):
    """Evaluate every model on the same observed months within each period."""
    rows, paths = [], []
    for key, part in monthly.groupby(GROUPS, sort=False):
        part = part.sort_values("target_date")
        valid = part.loc[part.comparable]
        gross, net, traded = valid.gross_return, valid.net_return, valid.traded_fraction
        mean_gross, mean_net, mean_trade = gross.mean(), net.mean(), traded.mean()
        vol = net.std(ddof=1)
        gross_vol = gross.std(ddof=1)
        sharpe = (
            np.sqrt(12) * mean_net / vol if net.nunique() > 1 and vol > 0 else np.nan
        )
        gross_sharpe = (
            np.sqrt(12) * mean_gross / gross_vol
            if gross.nunique() > 1 and gross_vol > 0
            else np.nan
        )
        breakeven = (
            10_000 * mean_gross / mean_trade
            if mean_trade > 0 and mean_gross >= 0
            else np.nan
        )
        wealth, dd, path_status, cumulative, max_dd, log_dd = _path(
            part.net_return, part.comparable
        )
        first, last = valid.target_date.min(), valid.target_date.max()
        window_months = len(pd.period_range(first, last, freq="M")) if len(valid) else 0
        rows.append(
            dict(zip(GROUPS, key, strict=True))
            | {
                "expected_months": len(part),
                "gross_months": int(part.gross_return.count()),
                "turnover_months": int(part.traded_fraction.count()),
                "paired_months": int(part.paired.sum()),
                "common_months": len(valid),
                "first_common_month": first,
                "last_common_month": last,
                "internal_missing_months": window_months - len(valid),
                "mean_traded_fraction": mean_trade,
                "mean_gross": mean_gross,
                "mean_cost_drag": valid.cost_drag.mean(),
                "mean_net": mean_net,
                "annualized_mean_net": 12 * mean_net,
                "annualized_volatility_net": np.sqrt(12) * vol,
                "gross_sharpe": gross_sharpe,
                "net_sharpe": sharpe,
                "break_even_bps": breakeven,
                "cumulative_net": cumulative,
                "max_drawdown": max_dd,
                "max_log_drawdown": log_dd,
                "path_status": path_status,
            }
        )
        paths.append(
            part[[*GROUPS, "target_date", "comparable"]].assign(
                wealth=wealth, drawdown=dd
            )
        )
    summary = pd.DataFrame(rows)
    # Sally's aggregate-cost identity: the matched monthly arithmetic means
    # must agree with a direct fee deduction on the average full turnover.
    expected_drag = summary.mean_traded_fraction * summary.cost_bps / 10_000
    if not np.allclose(
        summary.mean_cost_drag, expected_drag, rtol=0, atol=1e-12, equal_nan=True
    ) or not np.allclose(
        summary.mean_net,
        summary.mean_gross - expected_drag,
        rtol=0,
        atol=1e-12,
        equal_nan=True,
    ):
        raise ValueError(
            "The average cost identity does not reconcile to monthly results"
        )
    rank_by = ["period", "weighting", "cost_bps"]
    summary["net_return_rank"] = summary.groupby(rank_by).mean_net.rank(
        ascending=False, method="min"
    )
    summary["net_sharpe_rank"] = summary.groupby(rank_by).net_sharpe.rank(
        ascending=False, method="min"
    )
    return summary, pd.concat(paths, ignore_index=True)


def turnover_performance(summary):
    """Describe model-family turnover and gross performance on common months."""
    baseline = summary.loc[
        summary.cost_bps.eq(0),
        [
            "period",
            "weighting",
            "model",
            "common_months",
            "mean_traded_fraction",
            "mean_gross",
            "gross_sharpe",
        ],
    ].copy()
    baseline["family"] = baseline.model.map(MODEL_FAMILIES).fillna("Other")
    baseline["hidden_layers"] = baseline.model.map(
        {f"NN{i}": i for i in range(1, 6)}
    ).astype("Int64")
    rows = []
    for (period, weighting), data in baseline.groupby(
        ["period", "weighting"], sort=False
    ):
        trade, gross = data.mean_traded_fraction, data.mean_gross
        rows.append(
            {
                "period": period,
                "weighting": weighting,
                "models": len(data),
                "pearson_turnover_mean_return": (
                    trade.corr(gross)
                    if trade.nunique() > 1 and gross.nunique() > 1
                    else np.nan
                ),
                "spearman_turnover_mean_return": (
                    trade.rank().corr(gross.rank())
                    if trade.nunique() > 1 and gross.nunique() > 1
                    else np.nan
                ),
            }
        )
    return baseline, pd.DataFrame(rows)


def flat_signal_diagnostic(monthly):
    """Flag when forecast rankings carry no cross-sectional information.

    Preserve the original strategy and evaluation months. This is descriptive
    only; dropping such months would change the investment experiment.
    """
    rows = []
    for (period, weighting, model), part in monthly.groupby(GROUPS[:3], sort=False):
        known = part.flat_signal.notna()
        flat = part.flat_signal.eq(True).fillna(False)
        rows.append(
            {
                "period": period,
                "model": model,
                "weighting": weighting,
                "flag_known_months": int(known.sum()),
                "flat_signal_months": int(flat.sum()) if known.all() else np.nan,
                "common_flat_signal_months": (
                    int((flat & part.comparable).sum()) if known.all() else np.nan
                ),
                "common_months": int(part.comparable.sum()),
            }
        )
    return pd.DataFrame(rows)


BENCHMARK = "OLS-3"
RELATIVE_TOL = 1e-12
HAC_LAGS = 3


def relative_break_even(gross_premium, extra_turnover):
    """Classify the nonnegative-fee crossing of two mean net-return lines.

    "advantage_erodes": positive gross premium is exhausted as fees rise.
    "advantage_emerges": lower trading makes an initially inferior model
    catch up at higher fees. A breakpoint of zero means parity at zero fee.
    "always_ahead", "always_behind", and "equal" indicate no finite crossing
    on nonnegative fees. These are algebraic comparisons, not evidence that
    either strategy earns a positive absolute return.
    """
    if not np.isfinite([gross_premium, extra_turnover]).all():
        return np.nan, "unknown"
    g = 0.0 if abs(gross_premium) <= RELATIVE_TOL else gross_premium
    q = 0.0 if abs(extra_turnover) <= RELATIVE_TOL else extra_turnover
    if q > 0 and g >= 0:
        return 10_000 * g / q, "advantage_erodes"
    if q < 0 and g <= 0:
        return 10_000 * g / q, "advantage_emerges"
    if g > 0 or (g == 0 and q < 0):
        return np.nan, "always_ahead"
    if g < 0 or (g == 0 and q > 0):
        return np.nan, "always_behind"
    return np.nan, "equal"


def _paired_hac(values, dates):
    """Intercept-only Bartlett HAC standard error on consecutive monthly gaps.

    Use a fixed 3-month lag and asymptotic normal 95% interval, as a
    descriptive paired comparison (not adjusted for several model tests).
    Require enough observations for this bandwidth and a contiguous window;
    otherwise the estimated standard error is unavailable.
    """
    n = len(values)
    if n <= HAC_LAGS + 1 or n != len(
        pd.period_range(dates.min(), dates.max(), freq="M")
    ):
        return np.nan, np.nan, np.nan
    if not np.isfinite(values).all() or np.ptp(values) <= RELATIVE_TOL:
        return np.nan, np.nan, np.nan
    centered = np.asarray(values, dtype=float) - np.mean(values)
    long_run = np.dot(centered, centered)
    for lag in range(1, HAC_LAGS + 1):
        weight = 1 - lag / (HAC_LAGS + 1)
        long_run += 2 * weight * np.dot(centered[lag:], centered[:-lag])
    # Same Bartlett HAC covariance as fitting an intercept with
    # statsmodels OLS(cov_type="HAC", cov_kwds={"maxlags": 3}): no df correction.
    se = np.sqrt(max(0.0, long_run)) / n
    mean = float(np.mean(values))
    return se, mean - 1.959963984540054 * se, mean + 1.959963984540054 * se


def benchmark_comparison(monthly, benchmark=BENCHMARK):
    """Compare each model with OLS-3 on exactly matched monthly observations."""
    columns = [
        *GROUPS,
        "common_months",
        "gross_premium",
        "extra_turnover",
        "extra_cost_drag",
        "net_premium",
        "relative_break_even_bps",
        "relative_status",
        "hac_lags",
        "hac_se",
        "ci_lower",
        "ci_upper",
    ]
    rows = []
    for (period, weighting, fee), scenarios in monthly.groupby(
        ["period", "weighting", "cost_bps"], sort=False
    ):
        reference = scenarios.loc[scenarios.model.eq(benchmark) & scenarios.comparable]
        if not scenarios.model.eq(benchmark).any():
            continue
        reference = reference.set_index("target_date").sort_index()
        for model, part in scenarios.groupby("model", sort=False):
            selected = part.loc[part.comparable].set_index("target_date").sort_index()
            if not selected.index.equals(reference.index):
                raise ValueError("Benchmark and model comparison calendars differ")
            gross = selected.gross_return - reference.gross_return
            trade = selected.traded_fraction - reference.traded_fraction
            cost = selected.cost_drag - reference.cost_drag
            net = selected.net_return - reference.net_return
            if len(selected) and not np.allclose(net, gross - cost, rtol=0, atol=1e-12):
                raise ValueError("Benchmark premium is inconsistent with cost identity")
            crossing, status = relative_break_even(gross.mean(), trade.mean())
            if model == benchmark:
                crossing, status = np.nan, "benchmark"
                se, lo, hi = (np.nan, np.nan, np.nan)
            else:
                se, lo, hi = _paired_hac(net.to_numpy(), selected.index)
            rows.append(
                dict(
                    period=period,
                    weighting=weighting,
                    model=model,
                    cost_bps=fee,
                    common_months=len(selected),
                    gross_premium=gross.mean(),
                    extra_turnover=trade.mean(),
                    extra_cost_drag=cost.mean(),
                    net_premium=net.mean(),
                    relative_break_even_bps=crossing,
                    relative_status=status,
                    hac_lags=HAC_LAGS,
                    hac_se=se,
                    ci_lower=lo,
                    ci_upper=hi,
                )
            )
    return pd.DataFrame(rows, columns=columns)


def period_decomposition(summary):
    """Separate the net-return change into gross change and cost savings.

    Results describe observed period differences at the same weighting and fee,
    not the causal contribution of economic regimes. Positive cost savings
    means less cost drag in the update.
    """
    keys = ["weighting", "model", "cost_bps"]
    values = ["common_months", "mean_gross", "mean_cost_drag", "mean_net"]
    original = summary.loc[summary.period.eq("original"), keys + values].copy()
    update = summary.loc[summary.period.eq("update"), keys + values].copy()
    original = original.rename(columns={v: f"original_{v}" for v in values})
    update = update.rename(columns={v: f"update_{v}" for v in values})
    joined = original.merge(update, on=keys, validate="one_to_one")
    joined = joined.rename(
        columns={
            "original_common_months": "original_months",
            "update_common_months": "update_months",
        }
    )
    joined["gross_change"] = joined.update_mean_gross - joined.original_mean_gross
    joined["cost_savings"] = (
        joined.original_mean_cost_drag - joined.update_mean_cost_drag
    )
    joined["net_change"] = joined.update_mean_net - joined.original_mean_net
    if not np.allclose(
        joined.net_change,
        joined.gross_change + joined.cost_savings,
        rtol=0,
        atol=1e-12,
        equal_nan=True,
    ):
        raise ValueError("Period change decomposition failed")
    return joined


def flat_signal_performance(monthly):
    """Describe matched-month outcomes split by known flat/nonflat signals.

    This does not alter the portfolio rule or claim that flatness causes
    turnover. Unknown flags, e.g. old/synthetic handoffs, are not interpreted
    as evidence of informative signals.
    """
    common = monthly.loc[monthly.comparable & monthly.flat_signal.notna()]
    return (
        common.groupby([*GROUPS, "flat_signal"], sort=False, observed=True)
        .agg(
            months=("gross_return", "size"),
            mean_traded_fraction=("traded_fraction", "mean"),
            mean_gross=("gross_return", "mean"),
            mean_net=("net_return", "mean"),
            mean_cost_drag=("cost_drag", "mean"),
        )
        .reset_index()
    )


def flat_signal_robustness(monthly, summary, benchmark):
    """Test the main comparison on a fixed subset with fully known nonflat signals.

    Select models once across both periods and both weightings, but keep the
    *original* common return/turnover calendar. Conditional estimates for
    affected models instead retain their observed trades on selected months,
    including the actual preceding holdings. They are not new trading rules,
    and their differing calendars should not be used to rank those models.
    """
    # One forecast flag per model/month, independent of portfolio weighting.
    # Unknown observations must not qualify a model as never-flat. A model
    # with observed flat signals is affected even if other flags are missing.
    flags = monthly.loc[
        monthly.cost_bps.eq(0), [*BASE_KEYS, "flat_signal", "comparable"]
    ]
    flags = (
        flags.groupby(["period", "target_date", "model"], sort=False)
        .agg(
            observations=("flat_signal", "size"),
            known=("flat_signal", "count"),
            unique_known=("flat_signal", "nunique"),
            any_flat=("flat_signal", "any"),
            comparable=("comparable", "all"),
        )
        .reset_index()
    )
    if flags.unique_known.gt(1).any():
        raise ValueError("Flat-signal flag disagrees across weightings")
    flags["flag"] = pd.array(flags.any_flat, dtype="boolean")
    flags.loc[~flags.any_flat & flags.known.ne(flags.observations), "flag"] = pd.NA
    flags["fully_known"] = flags.known.eq(flags.observations)

    # Shift calendar dates by exactly one month, rather than shifting rows on
    # the comparable calendar. In particular, a true December observation may
    # be needed for the January update even if their period labels differ.
    previous = flags[["model", "target_date", "flag"]].copy()
    if previous.duplicated(["model", "target_date"]).any():
        raise ValueError("Overlapping forecast dates across evaluation periods")
    previous["target_date"] += pd.offsets.MonthEnd(1)
    flags = flags.merge(
        previous.rename(columns={"flag": "prior_flag"}),
        on=["model", "target_date"],
        how="left",
        validate="one_to_one",
    )
    flags["nonflat"] = flags.flag.eq(False).fillna(False)
    flags["nonflat_with_nonflat_prior"] = flags.nonflat & flags.prior_flag.eq(
        False
    ).fillna(False)
    model_status = []
    for model, part in flags.groupby("model", sort=True):
        affected = bool(part.any_flat.any())
        model_status.append(
            {
                "model": model,
                "flag_status": (
                    "flat_observed"
                    if affected
                    else "never_flat" if part.fully_known.all() else "unknown"
                ),
                "n_months": len(part),
                "known_months": int(part.fully_known.sum()),
                "flat_months": int(part.any_flat.sum()),
            }
        )
    status = pd.DataFrame(model_status)
    never_flat = set(status.loc[status.flag_status.eq("never_flat"), "model"])
    affected = set(status.loc[status.flag_status.eq("flat_observed"), "model"])

    # Calendar attrition is diagnostic, not the preferred robustness sample.
    # Do not remove dates from observations of the fixed never-flat subset.
    eligible = flags.loc[flags.comparable]
    dates = (
        eligible.groupby(["period", "target_date"], sort=False)
        .agg(
            known_all=("fully_known", "all"),
            any_flat=("any_flat", "any"),
            all_nonflat=("nonflat", "all"),
            all_nonflat_with_nonflat_prior=("nonflat_with_nonflat_prior", "all"),
        )
        .reset_index()
    )
    calendar = (
        dates.groupby("period", sort=False)
        .agg(
            common_months=("target_date", "size"),
            known_all_flags_months=("known_all", "sum"),
            any_flat_months=("any_flat", "sum"),
            all_nonflat_months=("all_nonflat", "sum"),
            all_nonflat_with_nonflat_prior_months=(
                "all_nonflat_with_nonflat_prior",
                "sum",
            ),
        )
        .reset_index()
    )
    # Explicit zero counts for periods without any comparable observations.
    calendar = (
        pd.DataFrame({"period": flags.period.unique()})
        .merge(calendar, how="left", on="period", validate="one_to_one")
        .fillna(0)
    )
    for col in calendar.columns.drop("period"):
        calendar[col] = calendar[col].astype(int)
    retained = (
        dates.loc[dates.all_nonflat]
        .groupby("period", sort=False)
        .agg(
            first_all_nonflat_month=("target_date", "min"),
            last_all_nonflat_month=("target_date", "max"),
        )
        .reset_index()
    )
    calendar = calendar.merge(retained, on="period", validate="one_to_one", how="left")

    overview = []
    scopes = {"all_models": set(status.model), "never_flat": never_flat}
    for scope, models in scopes.items():
        if not models:
            continue
        selected = summary.loc[summary.model.isin(models)]
        changes = period_decomposition(selected)
        ordered = [m for m in MODEL_ORDER if m in models]
        ordered += sorted(models.difference(ordered))
        for (period, weighting, fee), part in selected.groupby(
            ["period", "weighting", "cost_bps"], sort=False
        ):
            if part.common_months.nunique() != 1 or len(part) != len(models):
                raise ValueError("Robustness subset must preserve the common calendar")
            trade, gross = part.mean_traded_fraction, part.mean_gross
            nn_order = [f"NN{i}" for i in range(1, 6)]
            nn = part.set_index("model").mean_traded_fraction.reindex(nn_order).dropna()
            monotonic = (
                nn.is_monotonic_increasing or nn.is_monotonic_decreasing
                if len(nn) > 1
                else pd.NA
            )
            nn4 = part.loc[part.model.eq("NN4")]
            comparison = benchmark.loc[
                benchmark.period.eq(period)
                & benchmark.weighting.eq(weighting)
                & benchmark.cost_bps.eq(fee)
                & benchmark.model.eq("NN4")
            ]
            pair = changes.loc[
                changes.weighting.eq(weighting) & changes.cost_bps.eq(fee)
            ]
            nn4_change = pair.loc[pair.model.eq("NN4")]
            row = {
                "scope": scope,
                "period": period,
                "weighting": weighting,
                "cost_bps": fee,
                "models": len(models),
                "model_names": ",".join(ordered),
                "common_months": int(part.common_months.iloc[0]),
                "positive_gross_models": (
                    int(gross.gt(0).sum()) if gross.notna().all() else np.nan
                ),
                "positive_net_models": (
                    int(part.mean_net.gt(0).sum())
                    if part.mean_net.notna().all()
                    else np.nan
                ),
                "pearson_turnover_mean_return": (
                    trade.corr(gross)
                    if trade.nunique() > 1 and gross.nunique() > 1
                    else np.nan
                ),
                "spearman_turnover_mean_return": (
                    trade.rank().corr(gross.rank())
                    if trade.nunique() > 1 and gross.nunique() > 1
                    else np.nan
                ),
                "nn_turnover_monotonic": monotonic,
                "nn4_mean_gross": nn4.mean_gross.iloc[0] if len(nn4) else np.nan,
                "nn4_mean_net": nn4.mean_net.iloc[0] if len(nn4) else np.nan,
                "nn4_mean_traded_fraction": (
                    nn4.mean_traded_fraction.iloc[0] if len(nn4) else np.nan
                ),
                "nn4_net_premium": (
                    comparison.net_premium.iloc[0]
                    if len(nn4) and BENCHMARK in models and len(comparison)
                    else np.nan
                ),
                "models_net_declined": (
                    int(pair.net_change.lt(0).sum())
                    if period == "update"
                    and len(pair) == len(models)
                    and pair.net_change.notna().all()
                    else np.nan
                ),
            }
            for field in ("gross_change", "cost_savings", "net_change"):
                row["nn4_" + field] = (
                    nn4_change[field].iloc[0]
                    if period == "update" and len(nn4_change)
                    else np.nan
                )
            overview.append(row)

    # Compare each affected model with the original OLS-3 return on EXACTLY
    # the same months. Conditioning does not simulate sitting out flat months.
    conditional_columns = [
        *GROUPS,
        "condition",
        "months",
        "mean_traded_fraction",
        "mean_gross",
        "mean_net",
        "benchmark_mean_net",
        "net_premium",
        "net_sharpe",
    ]
    conditional = []
    actual = monthly.loc[monthly.comparable].merge(
        flags[
            ["period", "target_date", "model", "nonflat", "nonflat_with_nonflat_prior"]
        ],
        on=["period", "target_date", "model"],
        how="left",
        validate="many_to_one",
    )
    ref_keys = ["period", "weighting", "cost_bps", "target_date"]
    reference = actual.loc[actual.model.eq(BENCHMARK), ref_keys + ["net_return"]]
    actual = actual.loc[actual.model.isin(affected)].merge(
        reference.rename(columns={"net_return": "benchmark_net"}),
        on=ref_keys,
        how="left",
        validate="many_to_one",
    )
    for key, part in actual.groupby(GROUPS, sort=False):
        for condition in ("all", "nonflat", "nonflat_with_nonflat_prior"):
            chosen = part if condition == "all" else part.loc[part[condition]]
            net = chosen.net_return
            vol = net.std(ddof=1)
            ref = chosen.benchmark_net
            conditional.append(
                dict(zip(GROUPS, key, strict=True))
                | {
                    "condition": condition,
                    "months": len(chosen),
                    "mean_traded_fraction": chosen.traded_fraction.mean(),
                    "mean_gross": chosen.gross_return.mean(),
                    "mean_net": net.mean(),
                    "benchmark_mean_net": ref.mean() if ref.notna().all() else np.nan,
                    "net_premium": (net - ref).mean() if ref.notna().all() else np.nan,
                    "net_sharpe": (
                        np.sqrt(12) * net.mean() / vol
                        if net.nunique() > 1 and vol > 0
                        else np.nan
                    ),
                }
            )
    return {
        "robustness_model_status": status,
        "robustness_summary": pd.DataFrame(overview),
        "robustness_conditional": pd.DataFrame(
            conditional, columns=conditional_columns
        ),
        "robustness_calendar": calendar,
    }


def analyze_costs(baseline, cost_grid=DEFAULT_COST_GRID):
    """Apply one common-calendar engine and return every research dataframe."""
    monthly = apply_costs(baseline, cost_grid=cost_grid)
    summary, paths = summarize_costs(monthly)
    performance, association = turnover_performance(summary)
    zero = monthly.loc[monthly.cost_bps.eq(0)]
    benchmark = benchmark_comparison(monthly)
    return {
        "cost_monthly": monthly,
        "cost_summary": summary,
        "cost_paths": paths,
        "turnover_performance": performance,
        "turnover_return_association": association,
        "flat_signal_diagnostic": flat_signal_diagnostic(zero),
        "benchmark_comparison": benchmark,
        "period_decomposition": period_decomposition(summary),
        "flat_signal_performance": flat_signal_performance(monthly),
        **flat_signal_robustness(monthly, summary, benchmark),
    }


def monthly_net_returns(deciles, turnover, cost_grid=DEFAULT_COST_GRID):
    """Compatibility adapter for one period's existing replication exports.

    The historical assembly still invokes this interface. No second math
    engine, independent sample selection or per-model fallback is used.
    """
    columns = ["target_date", "model", "weighting"]
    fields = columns + ["excess_return"]
    if "flat_signal" in deciles:
        fields.append("flat_signal")
    spread = deciles.loc[deciles.decile.eq("H-L"), fields].rename(
        columns={"excess_return": "gross_return"}
    )
    if spread.empty:
        raise ValueError(
            "No H-L decile returns available for transaction-cost analysis"
        )
    turn = turnover.copy()
    if "full_turnover" in turn:
        turn["traded_fraction"] = pd.to_numeric(turn.full_turnover, errors="raise")
        if "turnover" in turn and not np.allclose(
            turn.traded_fraction,
            2 * pd.to_numeric(turn.turnover, errors="raise"),
            rtol=0,
            atol=1e-12,
            equal_nan=True,
        ):
            raise ValueError("full_turnover disagrees with two times one-way turnover")
    elif "turnover" in turn:
        turn["traded_fraction"] = 2 * pd.to_numeric(turn.turnover, errors="raise")
    else:
        raise ValueError("Turnover table must contain 'full_turnover' or 'turnover'")
    spread["target_date"] = pd.to_datetime(spread.target_date)
    turn["target_date"] = pd.to_datetime(turn.target_date)
    aligned = spread.merge(
        turn[columns + ["traded_fraction"]],
        on=columns,
        how="left",
        validate="one_to_one",
    ).assign(period="replication")
    return apply_costs(aligned, cost_grid=cost_grid)


def summarize_transaction_costs(monthly):
    """Map the unified decimal summary to the historical Table-Costs schema.

    Previously published compatibility tables encoded unavailable nonnegative
    profit thresholds as 0 when mean gross return was already negative. The
    official new research summary instead uses NaN (no profitable region).
    Only the legacy adapter preserves that older representation.
    """
    s, _ = summarize_costs(monthly)
    if s.period.nunique() != 1:
        raise ValueError("Legacy table-costs adapter expects one evaluation period")
    result = pd.DataFrame(
        {
            "weighting": s.weighting,
            "model": s.model,
            "cost_bps": s.cost_bps,
            "months": s.common_months,
            "full_turnover_pct": 100 * s.mean_traded_fraction,
            "gross_mean_pct": 100 * s.mean_gross,
            "net_mean_pct": 100 * s.mean_net,
            "gross_sharpe": s.gross_sharpe,
            "net_sharpe": s.net_sharpe,
            "max_drawdown_pct": 100 * s.max_drawdown,
            "cumulative_net_return": s.cumulative_net,
            "break_even_bps": s.break_even_bps.where(~s.mean_gross.lt(0), 0.0),
            "sharpe_rank": s.net_sharpe_rank,
        }
    )
    # Preserve the ordering of the preexisting replication table.
    weights = {"VW": 0, "EW": 1}
    model_order = {m: i for i, m in enumerate(MODEL_ORDER)}
    return (
        result.assign(
            _w=result.weighting.map(weights), _m=result.model.map(model_order)
        )
        .sort_values(["_w", "_m", "model", "cost_bps"])
        .drop(columns=["_w", "_m"])
        .reset_index(drop=True)
    )


def write_cost_exhibits(
    deciles, turnover, outdir, label=None, *, cost_grid=DEFAULT_COST_GRID
):
    """Write transaction-cost CSV summaries and a two-panel economic impact figure."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    monthly = monthly_net_returns(deciles, turnover, cost_grid=cost_grid)
    summary = summarize_transaction_costs(monthly)

    table_path = outdir / "table_costs.csv"
    sens_path = outdir / "cost_sensitivity.csv"
    figure_path = outdir / "figure_costs.png"

    summary.to_csv(table_path, index=False)
    summary[
        [
            "weighting",
            "model",
            "cost_bps",
            "full_turnover_pct",
            "net_mean_pct",
            "net_sharpe",
            "break_even_bps",
            "sharpe_rank",
        ]
    ].to_csv(sens_path, index=False)

    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(11.5, 4.4), layout="constrained"
    )
    vw = summary.loc[summary["weighting"].eq("VW")]
    shown = [m for m in COST_PLOT_MODELS if m in set(vw["model"])]
    if not shown:
        shown = list(vw["model"].unique())
    palette = plt.get_cmap("tab20").colors
    for idx, model in enumerate(shown):
        sub = vw.loc[vw["model"].eq(model)].sort_values("cost_bps")
        ax_left.plot(
            sub["cost_bps"],
            sub["net_sharpe"],
            marker="o",
            linewidth=1.7,
            color=palette[idx % len(palette)],
            label=DISPLAY_LABELS.get(model, model),
        )
    ax_left.axhline(0.0, color="#424242", linewidth=0.8, linestyle="--")
    ax_left.set(
        title="VW Net Annualized Sharpe vs. Trading Cost",
        xlabel="One-way proportional cost (bps per dollar traded)",
        ylabel="Net annualized Sharpe ratio",
    )
    ax_left.grid(alpha=0.25)
    ax_left.legend(fontsize=7.5, ncol=2, loc="best")

    zero = summary.loc[summary["cost_bps"].eq(0.0)]
    models = [m for m in MODEL_ORDER[1:] if m in set(zero["model"])]
    positions = np.arange(len(models))
    width = 0.38
    vw_be = (
        zero.loc[zero["weighting"].eq("VW")]
        .set_index("model")["break_even_bps"]
        .reindex(models)
        .to_numpy(dtype=float)
    )
    ew_be = (
        zero.loc[zero["weighting"].eq("EW")]
        .set_index("model")["break_even_bps"]
        .reindex(models)
        .to_numpy(dtype=float)
    )
    ax_right.bar(
        positions - width / 2, np.nan_to_num(vw_be), width, label="VW", color="#17658a"
    )
    ax_right.bar(
        positions + width / 2, np.nan_to_num(ew_be), width, label="EW", color="#e07a5f"
    )
    ax_right.set_xticks(
        positions, [DISPLAY_LABELS.get(m, m) for m in models], rotation=45, ha="right"
    )
    ax_right.set(
        title="Break-Even Cost by Model (bps per dollar traded)",
        ylabel="Break-even cost (bps)",
    )
    ax_right.grid(axis="y", alpha=0.25)
    ax_right.legend(fontsize=8)

    heading = "Extension: Transaction-Cost Sensitivity of ML Long-Short Portfolios"
    if label:
        heading = f"{heading} | {label}"
    fig.suptitle(heading)
    fig.savefig(figure_path, dpi=160)
    plt.close(fig)
    return {
        "table_costs": table_path,
        "cost_sensitivity": sens_path,
        "figure_costs": figure_path,
    }
