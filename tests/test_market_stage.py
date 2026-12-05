"""Small whole-stage test: 20 fields, calendar history, and safe resume."""

from pathlib import Path
import sys
import unittest
import uuid

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gkx.characteristic_schema import MONTHLY
from gkx.market_stage import build_market


class FixtureStore:
    def receipt(self, name, year):
        return {"path": f"fixture/{name}/{year}", "query_sha256": "fixture-only", "rows": 1, "file_bytes": 1}

    def read(self, name, first=None, last=None, columns=None):
        if name == "names":
            return pd.DataFrame({"permno": [1, 2, 3], "namedt": ["1950-01-01"]*3,
                                 "nameendt": ["1960-12-31"]*3, "exchcd": [1, 3, 4],
                                 "shrcd": [10, 12, 10], "siccd": [3500]*3})
        if name == "delist":
            return pd.DataFrame(columns=["permno", "dlstdt", "dlret", "dlstcd"])
        if name == "monthly":
            dates = pd.date_range(f"{first}-01-31", f"{last}-12-31", freq="ME")
        elif name == "daily":
            dates = pd.bdate_range(f"{first}-01-01", f"{last}-12-31")
        else:
            raise AssertionError(name)
        f = pd.DataFrame({"permno": np.repeat([1, 2, 3], len(dates)), "date": list(dates)*3})
        f["prc"], f["shrout"], f["vol"] = 10., 1., 100.
        f["ret"] = .01 if name == "monthly" else .001*np.sin(f.index.to_numpy()/5)
        f["bidlo"], f["askhi"] = 9., 11.
        return f if columns is None else f[columns]


class MarketStageTests(unittest.TestCase):
    def test_all_market_fields_and_history_survive_resuming_a_completed_stage(self):
        directory = ROOT / "_output/verification" / ("market_stage_"+uuid.uuid4().hex)
        cache = build_market(FixtureStore(), directory, 1957, 1957, lambda _: None)
        data = cache.read("characteristics/1957")
        self.assertEqual(len(data), 24)
        self.assertEqual(set(data.permno), {1, 2})
        self.assertTrue(MONTHLY.issubset(data.columns))
        self.assertAlmostEqual(data.mom12m.iloc[0], 1.01**11-1)
        self.assertAlmostEqual(data.mom36m.iloc[0], 1.01**24-1)
        self.assertTrue(data.retvol.notna().all())
        before = cache.completed("characteristics/1957")
        again = build_market(FixtureStore(), directory, 1957, 1957, lambda _: None)
        self.assertEqual(before, again.completed("characteristics/1957"))
