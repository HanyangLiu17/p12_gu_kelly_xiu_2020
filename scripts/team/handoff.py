"""Reconcile Ivonne's audited monthly handoff with the committed historical publication."""

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MODELS = (
    "OLS",
    "OLS-3",
    "PLS",
    "PCR",
    "ENet",
    "GLM",
    "RF",
    "GBRT",
    "NN1",
    "NN2",
    "NN3",
    "NN4",
    "NN5",
)
TABLES = (1, 3, 4, 5, 7, 8)


def audit(handoff, publication):
    published = json.loads((publication / "run_summary.json").read_bytes())
    # Check this historical archive against its audited build even after a code update.
    pin = publication / "transaction_cost_inputs"
    audited = (
        json.loads((pin / "handoff_audit.json").read_bytes())
        if (pin / "handoff_audit.json").is_file()
        else {}
    )
    with Path(handoff).open("rb") as stream:
        is_pinned = hashlib.file_digest(stream, "sha256").hexdigest() == audited.get(
            "archive_sha256"
        )
    records = []
    with ZipFile(handoff) as archive:
        names = archive.namelist()
        manifests = [n for n in names if Path(n).name == "run_summary.json"]
        if len(manifests) != 1 or len(names) != len(set(names)):
            raise ValueError("Expected one run summary and unique archive names")
        prefix = manifests[0][: -len("run_summary.json")]
        expected = audited.get("input_sha256", {})
        # ZIP timestamps or compression can change while all nine native inputs stay identical.
        if not is_pinned and expected:
            files = {name for name in names if not name.endswith("/")}
            is_pinned = files == {prefix + name for name in expected} and all(
                hashlib.sha256(archive.read(prefix + name)).hexdigest() == digest
                for name, digest in expected.items()
            )
        exhibit_periods = published["periods"]
        if is_pinned:
            sys.path.insert(0, str(ROOT / "src"))
            from gkx_cost_inputs import load_cost_baseline

            _, baseline = load_cost_baseline(pin, publication=publication)
            exhibit_periods = baseline["periods"]
        actual = json.loads(archive.read(manifests[0]))
        for field in ("sample", "profile", "committed_end_return", "periods"):
            if actual[field] != (
                exhibit_periods if field == "periods" else published[field]
            ):
                raise ValueError(f"Handoff and publication differ on {field}")
        for field, filename in {
            "model_sha256": "src/gkx_models.py",
            "training_sha256": "src/gkx_training.py",
            "cuda_splines_sha256": "src/gkx_cuda_splines.py",
            "uv_lock_sha256": "uv.lock",
        }.items():
            if (
                audited["pinned_code_sha256"][filename]
                if is_pinned
                else hashlib.sha256((ROOT / filename).read_bytes()).hexdigest()
            ) != actual["forecast_inputs"][field]:
                raise ValueError(f"Training input hash differs for {filename}")
        for period in ("original", "update"):
            spec = actual["periods"][period]
            dates = pd.period_range(
                spec["first_return"], spec["last_return"], freq="M"
            ).to_timestamp("M")

            def read(name):
                return archive.read(f"{prefix}{period}/{name}.csv")

            # Git may normalize text to CRLF on Windows. Preserve exact content
            # comparison after normalizing only line endings.
            if read("table_08").replace(b"\r\n", b"\n") != (
                publication / period / "table_08.csv"
            ).read_bytes().replace(b"\r\n", b"\n"):
                raise ValueError(f"{period} Table 8 differs from the published file")
            counts, portfolios, turnover, risk = (
                pd.read_csv(io.BytesIO(read(k)))
                for k in (
                    "forecast_counts",
                    "portfolio_monthly",
                    "turnover_monthly",
                    "table_08",
                )
            )
            for frame, keys, models, months in (
                (counts, ["model"], MODELS, dates),
                (portfolios, ["model", "weighting", "decile"], MODELS[1:], dates),
                (
                    turnover,
                    ["model", "weighting"],
                    MODELS[1:],
                    dates[1:] if period == "original" else dates,
                ),
            ):
                frame["target_date"] = pd.to_datetime(frame.target_date, errors="raise")
                levels = [months, models]
                if "weighting" in keys:
                    levels.append(("VW", "EW"))
                if "decile" in keys:
                    levels.append([str(i) for i in range(1, 11)] + ["H-L"])
                actual_keys = pd.MultiIndex.from_frame(frame[["target_date", *keys]])
                expected = pd.MultiIndex.from_product(levels)
                if (
                    not actual_keys.is_unique
                    or len(actual_keys) != len(expected)
                    or len(expected.difference(actual_keys))
                ):
                    raise ValueError(
                        f"{period} missing, duplicate or extra monthly keys: {keys}"
                    )
            ncols = counts[
                [
                    "forecast_rows",
                    "finite_forecasts",
                    "realized_returns",
                    "eligible",
                    "realized",
                ]
            ]
            if (
                ncols.isna().any().any()
                or (ncols < 0).any().any()
                or not (counts.finite_forecasts == counts.forecast_rows).all()
                or not (counts.realized_returns <= counts.finite_forecasts).all()
            ):
                raise ValueError(f"{period} invalid forecast or outcome counts")
            np.testing.assert_allclose(
                turnover.full_turnover,
                2 * turnover.turnover,
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
            )
            if (turnover[["turnover", "full_turnover"]] < 0).any().any():
                raise ValueError("Negative traded fraction")
            keys = ["model", "weighting"]
            legs = portfolios[portfolios.decile == "H-L"].groupby(keys)
            trades = turnover.groupby(keys)
            check = pd.concat(
                [
                    100 * legs.excess_return.mean(),
                    100 * trades.turnover.mean(),
                    100 * trades.full_turnover.mean(),
                    legs.excess_return.count(),
                    trades.turnover.count(),
                ],
                axis=1,
            )
            check.columns = [
                "mean_ret_pct",
                "turnover_pct",
                "full_turnover_pct",
                "months",
                "turnover_months",
            ]
            risk = risk.set_index(keys, verify_integrity=True).sort_index()
            if not check.index.equals(risk.index):
                raise ValueError(f"{period} Table 8 strategy keys differ")
            np.testing.assert_allclose(
                check, risk[check.columns], rtol=1e-10, atol=1e-10
            )
            table1 = (
                pd.read_csv(publication / period / "table_01.csv")
                .query("universe == 'all'")
                .set_index("model", verify_integrity=True)
            )
            realized = (
                counts.groupby("model").realized_returns.sum().reindex(table1.index)
            )
            np.testing.assert_array_equal(realized, table1.stock_months)
            np.testing.assert_allclose(
                table1.r2_oos_pct,
                [published["periods"][period]["r2_oos_pct"][m] for m in table1.index],
                atol=1e-10,
            )
            validation = (
                pd.read_csv(publication / period / "validation.csv")
                .status.value_counts()
                .to_dict()
            )
            if validation != published["periods"][period]["validation"]:
                raise ValueError(f"{period} validation counts differ")
            records.append(
                dict(
                    period=period,
                    first=spec["first_return"],
                    last=spec["last_return"],
                    months=len(dates),
                    forecast_model_months=len(counts),
                    realized_stock_months_per_model=int(realized.min()),
                    portfolio_rows=len(portfolios),
                    turnover_rows=len(turnover),
                    table8_strategies=len(check),
                    **validation,
                )
            )
    return pd.DataFrame(records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("handoff", type=Path)
    p.add_argument("--publication", type=Path, default=ROOT / "publication/p12")
    args = p.parse_args()
    print(audit(args.handoff, args.publication).to_string(index=False))
