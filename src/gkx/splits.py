"""Annual expanding training and rolling validation windows, dated by target return."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AnnualSplit:
    """Inclusive month boundaries; dates identify the return being predicted."""

    test_year: int
    train_start: str
    train_end: str
    validation_start: str
    validation_end: str
    test_start: str
    test_end: str

    def masks(self, target_month):
        """Return train/validation/test masks without row-wise random splitting."""
        months = pd.PeriodIndex(target_month, freq="M")
        if months.hasnans:
            raise ValueError("Missing target months are not permitted.")
        masks = []
        for start, end in (
            (self.train_start, self.train_end),
            (self.validation_start, self.validation_end),
            (self.test_start, self.test_end),
        ):
            masks.append(np.asarray((months >= start) & (months <= end)))
        if np.any(sum(mask.astype(int) for mask in masks) > 1):
            raise ValueError("Sample windows overlap.")
        return tuple(masks)


def annual_split(test_year, end_month=None):
    """Construct the paper's initial 1957-74 / 1975-86 / 1987 split and successors."""
    if test_year < 1987:
        raise ValueError("The original out-of-sample evaluation starts in 1987.")
    test_end = pd.Period(f"{test_year}-12", freq="M")
    if end_month is not None:
        test_end = min(test_end, pd.Period(end_month, freq="M"))
    if test_end.year != test_year:
        raise ValueError("End month precedes the requested test year.")
    return AnnualSplit(
        test_year=test_year,
        train_start="1957-03",
        train_end=f"{test_year - 13}-12",
        validation_start=f"{test_year - 12}-01",
        validation_end=f"{test_year - 1}-12",
        test_start=f"{test_year}-01",
        test_end=str(test_end),
    )


def split_manifest(end_month="2016-12"):
    """Describe every test year explicitly, including a potentially partial final year."""
    last = pd.Period(end_month, freq="M")
    if pd.isna(last) or last < pd.Period("1987-01", freq="M"):
        raise ValueError("End month must include the start of the out-of-sample evaluation.")
    return pd.DataFrame(
        [asdict(annual_split(year, last)) for year in range(1987, last.year + 1)]
    )


def validate_information_timing(frame):
    """Reject contemporaneous/future predictors and non-monthly target alignment."""
    asof = pd.PeriodIndex(frame["asof_month"], freq="M")
    target = pd.PeriodIndex(frame["target_month"], freq="M")
    if asof.hasnans or target.hasnans:
        raise ValueError("Information and target dates must be nonmissing.")
    if not np.all(asof + 1 == target):
        raise ValueError("Each target must be exactly one month after the information month.")
