"""Shared, immutable supervised design for the 13 annual forecasting models.

Expand the 920 columns once for the full labeled history, then use contiguous
date slices for train/validation. This avoids writing a separate huge design
for every model and year. Test forecasts still use all formation stocks.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import uuid

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .artifacts import ArtifactStore, file_sha256, signature
from .characteristic_schema import CHARACTERISTICS, MACROS
from .industry_design import DesignMatrix


class PanelSnapshot:
    def __init__(self, report_path):
        self.report_path = Path(report_path)
        self.report = json.loads(self.report_path.read_text(encoding="utf-8"))
        if (self.report.get("source_origin") != "original_wrds_rebuild"
                or not self.report.get("panel_complete") or not self.report.get("ready_for_model_fitting")):
            raise ValueError("Require a completed, structurally checked original-WRDS panel.")
        self.codebook = self.report["industry_codebook"]
        if self.codebook["industry_count"] != 74 or self.codebook["feature_count"] != 920:
            raise ValueError("Formal input design requires the reviewed 74-industry vocabulary.")
        if (self.report["first_target_month"] != "1957-03"
                or self.report["last_target_month"] < "1987-01"):
            raise ValueError("The panel must contain the initial training/validation history.")
        self.cache = ArtifactStore(Path(self.report["directory"]).parent, self.report["identity"])
        if self.cache.key != self.report["identity_sha256"]:
            raise ValueError("Panel identity differs from its completion report.")

    def shards(self, columns=None):
        for item in sorted(self.report["yearly"], key=lambda record: record["year"]):
            yield self.cache.read(f"panel/{item['year']}", columns=columns)

    def test_frame(self, year):
        columns = ["permno", "asof_month", "target_month", "sic2", "y_true", "market_equity_lag",
                   *CHARACTERISTICS, *[f"macro_{name}" for name in MACROS]]
        frames = [self.cache.read(f"panel/{item['year']}", columns=columns) for item in self.report["yearly"]
                  if item["year"] in [year-1, year]]
        result = pd.concat(frames, ignore_index=True)
        result = result.loc[result.target_month.between(f"{year}-01", f"{year}-12")]
        return result.sort_values(["target_month", "permno"]).reset_index(drop=True)


def _create_npy(path, shape):
    """Exclusive creation and file growth; no existing file is truncated."""
    with Path(path).open("xb") as stream:
        np.lib.format.write_array_header_2_0(stream, {"shape": shape, "fortran_order": False,
                                                    "descr": np.dtype("float32").str})
        end = stream.tell()+int(np.prod(shape))*4
        if end > stream.tell():
            stream.seek(end-1)
            stream.write(b"\0")
    return np.load(path, mmap_mode="r+")


def build_supervised_inputs(panel, root, progress=print):
    identity = {"stage": "shared_supervised_920_design", "version": 1,
                "panel_identity": panel.cache.key,
                "labeled_stock_months": int(panel.report["labeled_stock_months"]),
                "industry_codebook": panel.codebook,
                "code": {name: file_sha256(Path(__file__).with_name(name)) for name in
                         ["training_inputs.py", "industry_design.py", "characteristic_schema.py"]}}
    key = signature(identity)
    directory = Path(root) / key[:24]
    directory.mkdir(parents=True, exist_ok=True)
    completed = []
    for path in directory.glob("complete_*.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if record.get("complete") and record.get("identity_sha256") == key:
            for name, sha in record["files_sha256"].items():
                if Path(name).name != name or file_sha256(directory/name) != sha:
                    raise ValueError(f"Shared training artifact changed: {directory/name}")
            completed.append(path)
    if len(completed) > 1:
        raise ValueError("Multiple complete shared training designs require review.")
    if completed:
        progress(f"Verified existing shared supervised design: {completed[0]}")
        return completed[0]
    n = int(panel.report["labeled_stock_months"])
    if n < 2:
        raise ValueError("No usable supervised history.")
    byte_count = n*920*4
    if shutil.disk_usage(directory).free < byte_count*1.15:
        raise OSError(f"Need at least {byte_count*1.15/2**30:.1f} GiB available for shared input creation.")
    token = uuid.uuid4().hex
    matrix_path, index_path = directory/f"design_{token}.npy", directory/f"index_{token}.parquet"
    matrix = _create_npy(matrix_path, (n, 920))
    columns = ["permno", "asof_month", "target_month", "sic2", "y_true", "market_equity_lag",
               *CHARACTERISTICS, *[f"macro_{name}" for name in MACROS]]
    offset, previous_last, writer = 0, None, None
    with index_path.open("xb") as stream:
        try:
            for frame in panel.shards(columns=columns):
                labeled = frame.loc[frame.y_true.notna()].sort_values(["target_month", "permno"]).reset_index(drop=True)
                if labeled.empty:
                    continue
                if not np.isfinite(labeled.y_true.to_numpy(dtype=float)).all():
                    raise ValueError("Infinite labels cannot enter supervised training.")
                first = (labeled.target_month.iloc[0], int(labeled.permno.iloc[0]))
                if previous_last is not None and first <= previous_last:
                    raise ValueError("Supervised shards overlap or are out of chronological order.")
                previous_last = (labeled.target_month.iloc[-1], int(labeled.permno.iloc[-1]))
                design = DesignMatrix.from_panel(labeled, panel.codebook)
                for lo in range(0, len(labeled), 8192):
                    hi = min(lo+8192, len(labeled))
                    matrix[offset+lo:offset+hi] = design[lo:hi]
                metadata = labeled[["permno", "asof_month", "target_month", "y_true", "market_equity_lag"]]
                table = pa.Table.from_pandas(metadata, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(stream, table.schema, compression="zstd")
                writer.write_table(table)
                offset += len(labeled)
                matrix.flush()
                progress(f"Expanded supervised inputs through {labeled.target_month.iloc[-1]}: {offset:,}/{n:,} rows")
        finally:
            if writer is not None:
                writer.close()
    if offset != n:
        raise ValueError(f"Supervised row count differs from panel report: {offset} versus {n}.")
    matrix.flush()
    record = {"complete": True, "created_utc": datetime.now(timezone.utc).isoformat(), "identity": identity,
              "identity_sha256": key, "shape": [n, 920], "dtype": "float32", "directory": str(directory),
              "panel_report_sha256_at_creation": file_sha256(panel.report_path),
              "matrix_file": matrix_path.name, "index_file": index_path.name,
              "files_sha256": {path.name: file_sha256(path) for path in [matrix_path, index_path]},
              "test_universe": "all formation stocks; missing labels were removed only from this supervised cache"}
    path = directory/f"complete_{token}.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2)
    return path


def date_slice(sorted_months, first_month, last_month):
    months = np.asarray(sorted_months, dtype=str)
    if months.ndim != 1 or np.any(months[1:] < months[:-1]) or first_month > last_month:
        raise ValueError("Require sorted months and an ordered date interval.")
    return slice(int(months.searchsorted(first_month, side="left")),
                 int(months.searchsorted(last_month, side="right")))
