"""Read only complete raw parts matching the current original-source query."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from .raw_extract import completed_receipt, query_spec
from .wrds_sources import SOURCES


class RawStore:
    def __init__(self, root):
        self.root = Path(root)

    def years(self, name):
        if name not in SOURCES or SOURCES[name].date_column is None:
            raise ValueError("years() requires a dated source.")
        result = []
        for directory in (self.root / name).glob("year=*"):
            try:
                year = int(directory.name.split("=", 1)[1])
            except ValueError:
                continue
            if self.receipt(name, year, required=False) is not None:
                result.append(year)
        return sorted(result)

    def receipt(self, name, year=None, required=True):
        source = SOURCES[name]
        directory = self.root / name / (f"year={year}" if source.date_column else "snapshot")
        fingerprint = query_spec(source, year)[2]
        receipt = completed_receipt(directory, fingerprint)
        if receipt is None:
            if required:
                raise FileNotFoundError(f"No complete current-query part: {name}/{directory.name}.")
            return None
        metadata = pq.ParquetFile(directory / receipt["file"]).schema_arrow
        if metadata.names != list(source.columns):
            raise ValueError(f"Source schema differs from its manifest: {directory}.")
        return {**receipt, "path": str(directory / receipt["file"])}

    def read(self, name, first_year=None, last_year=None, columns=None):
        if SOURCES[name].date_column:
            available = self.years(name)
            if not available:
                raise FileNotFoundError(f"No complete source years: {name}.")
            first_year = min(available) if first_year is None else first_year
            last_year = max(available) if last_year is None else last_year
            years = range(first_year, last_year + 1)
        else:
            years = [None]
        frames = []
        for year in years:
            receipt = self.receipt(name, year)
            # ParquetFile avoids accidental Hive partition-column type merging.
            frames.append(pq.ParquetFile(receipt["path"]).read(columns=columns).to_pandas())
        if not frames:
            raise ValueError("Requested source interval is empty.")
        return pd.concat(frames, ignore_index=True)

    def inventory(self, first_year, last_year):
        inventory, failures = {}, []
        for name, source in SOURCES.items():
            first = min(self.years(name), default=first_year) if name == "annual" else first_year
            years = range(first, last_year + 1) if source.date_column else [None]
            receipts = []
            for year in years:
                receipt = self.receipt(name, year, required=False)
                if receipt is None:
                    failures.append({"source": name, "year": year})
                else:
                    receipts.append(receipt)
            inventory[name] = {"rows": sum(r["rows"] for r in receipts),
                               "bytes": sum(r["file_bytes"] for r in receipts),
                               "complete_parts": len(receipts), "expected_parts": len(years),
                               "first_year": first if source.date_column else None,
                               "last_year": last_year if source.date_column else None}
        return {"all_sources_complete": not failures, "missing_parts": failures, "sources": inventory}
