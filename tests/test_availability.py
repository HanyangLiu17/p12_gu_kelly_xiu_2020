"""Historical firm links and delayed filings must not change an earlier forecast."""

from pathlib import Path
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gkx.availability import attach_statements, effective_links, industry_adjustments


class AvailabilityTests(unittest.TestCase):
    def links(self):
        return pd.DataFrame({"lpermno": [1, 1], "gvkey": ["a", "b"],
                              "linkdt": ["1980-01-01", "1987-06-01"],
                              "linkenddt": ["1987-05-31", None],
                              "linktype": ["LC", "LC"], "linkprim": ["P", "P"]})

    def test_effective_company_changes_only_after_the_link_date(self):
        panel = pd.DataFrame({"permno": [1, 1, 2], "asof_month": ["1987-05", "1987-06", "1987-06"]})
        result = effective_links(panel, self.links())
        self.assertEqual(result.gvkey.iloc[0], "a")
        self.assertEqual(result.gvkey.iloc[1], "b")
        self.assertTrue(pd.isna(result.gvkey.iloc[2]))
        conflicting = pd.concat([self.links(), self.links().iloc[[1]].assign(gvkey="c")], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            effective_links(panel, conflicting)

    def test_late_old_filing_never_replaces_a_newer_public_fiscal_period(self):
        panel = pd.DataFrame({"permno": [1, 1, 1, 2],
                              "asof_month": ["1987-06", "1987-07", "1987-08", "1987-08"]})
        mapped = panel.assign(gvkey=["b", "b", "b", None])
        reports = pd.DataFrame({"gvkey": ["b", "b"], "datadate": ["1986-12-31", "1987-03-31"],
                                "available_month": ["1987-08", "1987-07"], "signal": [999., 2.]})
        result = attach_statements(panel, mapped, reports, ["signal"], "quarterly", 12)
        self.assertTrue(pd.isna(result.signal.iloc[0]))
        self.assertEqual(result.signal.iloc[1], 2.)
        self.assertEqual(result.signal.iloc[2], 2.)
        self.assertTrue(pd.isna(result.signal.iloc[3]))

    def test_stale_report_is_unavailable_instead_of_forward_filled_forever(self):
        panel = pd.DataFrame({"permno": [1, 1], "asof_month": ["1988-06", "1988-07"]})
        mapped = panel.assign(gvkey="b")
        reports = pd.DataFrame({"gvkey": ["b"], "datadate": ["1986-12-31"],
                                "available_month": ["1987-06"], "signal": [1.]})
        result = attach_statements(panel, mapped, reports, ["signal"], "annual", 18)
        self.assertEqual(result.signal.iloc[0], 1.)
        self.assertTrue(pd.isna(result.signal.iloc[1]))

    def test_industry_peers_count_each_company_once_across_share_classes(self):
        import numpy as np
        values = [1., 1., 3., np.nan]
        panel = pd.DataFrame({"permno": [1, 2, 3, 4], "gvkey": ["a", "a", "b", None],
                              "asof_month": ["1987-01"]*4, "sic2": [35]*4,
                              "market_equity": [100., 50., 80., 20.], "sale": [100., 100., 100., np.nan],
                              "bm": values, "cfp": values, "_chato": values, "hire": values,
                              "_chpm": values, "_pchcapx": values, "_market_equity_fiscal": values,
                              "_tb": values, "_ms_roa": values, "_ms_cfroa": values,
                              "_ms_xrd": values, "_ms_capx": values, "_ms_xad": values,
                              "roavol": values, "_ms_sgrvol": values,
                              "_ms_cfo_exceeds_ni": [1., 1., 1., np.nan]})
        result = industry_adjustments(panel)
        self.assertAlmostEqual(result.bm_ia.iloc[0], -1.)
        self.assertAlmostEqual(result.bm_ia.iloc[2], 1.)
        self.assertAlmostEqual(result.herf.iloc[0], .5)
        self.assertEqual(result.ms.iloc[0], 3.)
        self.assertEqual(result.ms.iloc[2], 6.)
        self.assertTrue(pd.isna(result.ms.iloc[3]))


if __name__ == "__main__":
    unittest.main()
