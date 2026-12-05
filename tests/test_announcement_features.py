"""The announcement feature is unavailable until its final event trading day."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gkx.announcement_features import announcement_features


class AnnouncementTests(unittest.TestCase):
    def test_volume_baseline_and_event_known_date(self):
        dates = pd.bdate_range("1986-10-01", periods=50)
        daily = pd.DataFrame({"permno": [1]*50, "date": dates, "vol": [100.]*50, "ret": [0.]*50})
        daily.loc[34:36, "vol"] = 200.
        daily.loc[34:36, "ret"] = [.1, -.02, .03]
        quarter = pd.DataFrame({"gvkey": ["a"], "datadate": ["1986-06-30"], "rdq": [dates[35]]})
        links = pd.DataFrame({"gvkey": ["a"], "lpermno": [1], "linktype": ["LC"],
                              "linkprim": ["P"], "linkdt": ["1980-01-01"], "linkenddt": [None]})
        r = announcement_features(quarter, links, daily, dates).iloc[0]
        self.assertAlmostEqual(r.aeavol, 1.)
        self.assertAlmostEqual(r.ear, .11)
        self.assertEqual(r.event_known, dates[36])
        missing_future = daily.loc[daily.date <= dates[35]]
        r2 = announcement_features(quarter, links, missing_future, dates).iloc[0]
        self.assertTrue(np.isnan(r2.ear))
        self.assertTrue(np.isnan(r2.aeavol))


if __name__ == "__main__":
    unittest.main()
