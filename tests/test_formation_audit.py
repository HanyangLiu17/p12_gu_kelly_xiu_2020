"""Known exits differ from old but still-listed quotes at formation month end."""

from pathlib import Path
import sys
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gkx.formation_audit import audit_month_end_status


class FormationAuditTests(unittest.TestCase):
    def test_old_quote_alone_is_accepted_but_known_exit_or_closed_interval_is_flagged(self):
        frame = pd.DataFrame({"permno": [1, 2, 3], "asof_month": ["1987-01"]*3,
                              "date": ["1987-01-15"]*3, "nameendt": ["1988-12-31", "1988-12-31", "1987-01-15"],
                              "dlstdt": [None, "1987-01-15", None], "dlstcd": [None, 500, None]})
        dates = pd.Series(pd.to_datetime(["1987-01-30"]), index=["1987-01"])
        summary, flagged = audit_month_end_status(frame, dates)
        self.assertEqual(summary["needs_review_stock_months"], 2)
        self.assertEqual(set(flagged.permno), {2, 3})
        self.assertEqual(summary["quote_date_precedes_month_end_market_date"], 3)
