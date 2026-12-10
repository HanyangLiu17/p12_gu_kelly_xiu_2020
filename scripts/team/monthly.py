"""Compare H-L portfolios only on mutually observed months and explicit turnover units."""

from zipfile import ZipFile

import numpy as np
import pandas as pd


def compare(handoff, tables, destination):
    with ZipFile(handoff) as iv, ZipFile(tables) as je:
        prefix = next(n for n in iv.namelist() if n.endswith("run_summary.json"))[
            : -len("run_summary.json")
        ]
        jr = (
            pd.read_csv(je.open("audit/decile_returns.csv.gz"), compression="gzip")
            .query("decile == 11")[["date", "model", "weighting", "realized"]]
            .rename(columns={"date": "target_date", "realized": "jerry_return"})
        )
        jt = pd.read_csv(je.open("audit/turnover.csv.gz"), compression="gzip").rename(
            columns={"date": "target_date", "turnover": "jerry_full_turnover"}
        )
        keys = ["target_date", "model", "weighting"]
        native = jr.merge(jt, on=keys, how="left", validate="one_to_one")
        result = []
        for period in ("original", "update"):
            ir = (
                pd.read_csv(iv.open(prefix + period + "/portfolio_monthly.csv"))
                .query('decile == "H-L"')[keys + ["excess_return"]]
                .rename(columns={"excess_return": "ivonne_return"})
            )
            it = pd.read_csv(iv.open(prefix + period + "/turnover_monthly.csv"))[
                keys + ["full_turnover"]
            ].rename(columns={"full_turnover": "ivonne_full_turnover"})
            allrows = ir.merge(it, on=keys, how="left", validate="one_to_one").merge(
                native, on=keys, how="left", validate="one_to_one"
            )
            for (model, weight), frame in allrows.groupby(["model", "weighting"]):
                r = frame.dropna(subset=["jerry_return", "ivonne_return"])
                t = frame.dropna(subset=["jerry_full_turnover", "ivonne_full_turnover"])
                result.append(
                    dict(
                        period=period,
                        model=model,
                        weighting=weight,
                        calendar_months=len(frame),
                        common_return_months=len(r),
                        common_turnover_months=len(t),
                        jerry_mean_return_pct=100 * r.jerry_return.mean(),
                        ivonne_mean_return_pct=100 * r.ivonne_return.mean(),
                        return_correlation=r.jerry_return.corr(r.ivonne_return)
                        if len(r) > 1
                        else np.nan,
                        jerry_mean_full_turnover_pct=100 * t.jerry_full_turnover.mean(),
                        ivonne_mean_full_turnover_pct=100
                        * t.ivonne_full_turnover.mean(),
                    )
                )
        pd.DataFrame(result).to_csv(
            destination / "strategy_common_months.csv", index=False
        )
