"""Freeze the industry vocabulary using the original initial training dates."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .characteristic_schema import CHARACTERISTICS, MACROS
from .splits import annual_split


def initial_industry_codebook(frames, expected_count=74):
    """Use formation stocks before conditioning on future label availability.

    Unknown SIC2 zero is not an industry. Later unseen industry codes do not
    create new columns: their industry vectors remain zero. This is the user's
    approved replication convention, not a claim of recovering the authors' map.
    """
    split = annual_split(1987)
    codes, rows, unknown = set(), 0, 0
    for frame in frames:
        months = pd.PeriodIndex(frame.target_month, freq="M")
        selected = frame.loc[(months >= split.train_start) & (months <= split.train_end)]
        industry = pd.to_numeric(selected.sic2, errors="raise")
        nonzero = industry.notna() & industry.mod(1).eq(0) & industry.between(1, 99)
        codes.update(int(value) for value in industry.loc[nonzero].unique())
        rows += len(selected)
        unknown += int((~nonzero).sum())
    if len(codes) != expected_count:
        raise ValueError(f"Initial training industry count is {len(codes)}, expected {expected_count}; review before fitting. Codes={sorted(codes)}")
    return {"codes": sorted(codes), "industry_count": len(codes),
            "feature_count": len(CHARACTERISTICS)*(len(MACROS)+1)+len(codes),
            "train_start": split.train_start, "train_end": split.train_end,
            "training_formation_rows": rows, "training_unknown_industry_rows": unknown,
            "label_availability_used_to_choose_codes": False,
            "unknown_or_later_unseen_encoding": "all-zero industry vector",
            "authors_exact_industry_crosswalk_verified": False}


class DesignMatrix:
    """920-column design exposed in row batches; no implicit full expansion.

    Order: 94 characteristics, eight consecutive 94-column macro-interaction
    blocks, then fixed industry dummies. Source arrays are selected by explicit
    column names, so labels and realized risk-free returns cannot enter features.
    Supports random minibatches and efficient individual columns for splines.
    """
    def __init__(self, characteristics, macros, sic2, industries):
        self.characteristics = np.asarray(characteristics, dtype="float32")
        self.macros = np.asarray(macros, dtype="float32")
        self.sic2 = np.asarray(sic2, dtype=float)
        self.industries = tuple(int(value) for value in industries)
        if (len(set(self.industries)) != len(self.industries)
                or any(code < 1 or code > 99 for code in self.industries)):
            raise ValueError("Industry vocabulary must contain distinct nonzero SIC2 codes.")
        n = len(self.sic2)
        if self.characteristics.shape != (n, 94) or self.macros.shape != (n, 8):
            raise ValueError("Expected 94 characteristics and eight same-row macros.")
        if not np.isfinite(self.characteristics).all() or not np.isfinite(self.macros).all():
            raise ValueError("Nonfinite prepared model inputs.")
        self.shape, self.ndim, self.dtype = (n, 94*9+len(self.industries)), 2, np.dtype("float32")

    @classmethod
    def from_panel(cls, frame, codebook):
        return cls(frame[list(CHARACTERISTICS)].to_numpy(dtype="float32"),
                   frame[[f"macro_{name}" for name in MACROS]].to_numpy(dtype="float32"),
                   pd.to_numeric(frame.sic2).to_numpy(dtype=float, na_value=np.nan), codebook["codes"])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        if isinstance(key, tuple):
            rows, columns = key
            if isinstance(columns, (int, np.integer)):
                j = int(columns) % self.shape[1] if -self.shape[1] <= columns < 0 else int(columns)
                if not 0 <= j < self.shape[1]:
                    raise IndexError("Feature column outside design.")
                if j < 94:
                    return self.characteristics[rows, j]
                if j < 94*9:
                    return self.characteristics[rows, j % 94]*self.macros[rows, j//94-1]
                return np.asarray(self.sic2[rows] == self.industries[j-94*9], dtype="float32")
            return self[rows][..., columns]
        chars, macro, industry = self.characteristics[key], self.macros[key], self.sic2[key]
        single = chars.ndim == 1
        if single:
            chars, macro, industry = chars[None, :], macro[None, :], np.asarray([industry])
        interactions = (macro[:, :, None]*chars[:, None, :]).reshape(len(chars), 8*94)
        dummies = (industry[:, None] == np.asarray(self.industries)[None, :]).astype("float32")
        result = np.concatenate([chars, interactions, dummies], axis=1)
        return result[0] if single else result

    @property
    def feature_names(self):
        return [*CHARACTERISTICS, *[f"{name}__{macro}" for macro in MACROS for name in CHARACTERISTICS],
                *[f"sic2_{code:02d}" for code in self.industries]]
