"""Count actual eligible US observations, not unmatched foreign-company filings."""

import importlib.util
from pathlib import Path
import sys
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gkx.accounting_cleaning import normalize_statements

spec = importlib.util.spec_from_file_location("prepare_accounting", ROOT / "scripts/prepare_accounting.py")
preparation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preparation)


class FixtureStore:
    def read(self, name, *args):
        if name == "names":
            return pd.DataFrame({"permno": [1, 2, 99], "namedt": ["1950-01-01"]*3,
                                 "nameendt": ["1960-12-31"]*3, "exchcd": [1, 3, 1],
                                 "shrcd": [10, 12, 10], "siccd": [2000, 6500, 9900]})
        if name == "monthly":
            return pd.DataFrame({"permno": [1, 2], "date": ["1957-12-31"]*2,
                                 "prc": [5., 10.], "shrout": [10., 30.], "ret": [.1, .2]})
        if name == "delist":
            return pd.DataFrame(columns=["permno", "dlstdt", "dlret", "dlstcd"])
        if name == "links":
            return pd.DataFrame({"lpermno": [1, 2], "gvkey": ["A", "B"], "linktype": ["LC"]*2,
                                 "linkprim": ["P"]*2, "linkdt": ["1950-01-01"]*2,
                                 "linkenddt": ["1960-12-31"]*2})
        raise AssertionError(name)


class EffectiveUniverseTests(unittest.TestCase):
    def test_unmatched_cad_firm_and_name_interval_do_not_inflate_effective_coverage(self):
        annual = pd.DataFrame({"gvkey": ["A", "B", "CANADA"], "datadate": ["1956-12-31"]*3,
                               "fyear": [1956]*3, "curcd": ["USD", "CAD", "CAD"]})
        quarter = pd.DataFrame({"gvkey": ["A", "B", "CANADA"], "datadate": ["1957-06-30"]*3,
                                "fyearq": [1957]*3, "fqtr": [2]*3,
                                "curcdq": ["USD", "CAD", "CAD"], "rdq": [None]*3})
        a, _ = normalize_statements(annual, "annual")
        q, _ = normalize_statements(quarter, "quarterly", a)
        report = preparation.effective_universe_audit(FixtureStore(), a, q, 1957, 1957)
        self.assertEqual(report["totals"]["annual"]["currency_stock_months"], {"USD": 1, "CAD": 1})
        self.assertEqual(report["totals"]["annual"]["non_usd_mapped_firms"], 1)
        self.assertEqual(report["sic2_stock_month_counts"]["initial_training"], {"20": 1, "65": 1})
        self.assertEqual(report["yearly"][0]["eligible_stock_months"], 2)


if __name__ == "__main__":
    unittest.main()
