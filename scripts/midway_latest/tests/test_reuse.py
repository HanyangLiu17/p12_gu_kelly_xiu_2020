"""A new latest vintage may reuse old fits only up to the first ordered panel difference."""

import os
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if os.getenv("GKX_REPO"):
    sys.path.insert(0, str(Path(os.environ["GKX_REPO"]) / "src"))
import common, engine
from gkx.pipeline import _model_sources


def test_verified_old_prefix_only(tmp_path, monkeypatch):
    old = tmp_path / "legacy"
    new = tmp_path / "new"
    new.mkdir()
    monkeypatch.setattr(common, "RUN", new)
    monkeypatch.setattr(engine, "RUN", new)
    monkeypatch.setattr(engine, "BASE", tmp_path)
    monkeypatch.setattr(engine, "roots", lambda: [old, new])
    common.save(new / "run.json", {"profile": "midway"})
    common.save(new / "coverage.json", {"train_end": "1988-12"})
    oldsnap = old / "_data/real/snap"
    newsnap = new / "_data/real/snap"
    oldsnap.mkdir(parents=True)
    newsnap.mkdir(parents=True)
    dates = pd.to_datetime(["1957-03-31", "1987-01-31", "1988-01-31"])
    f = pd.DataFrame(
        {"target_date": dates, "permno": [1, 1, 1], "signal": [1.0, 2.0, 3.0]}
    )
    f.to_parquet(oldsnap / "panel.parquet", index=False)
    g = f.copy()
    g.loc[2, "signal"] = 7.0
    g.to_parquet(newsnap / "panel.parquet", index=False)

    def meta(path):
        return {
            "config": {"start": "1957-03"},
            "sha256": {"panel.parquet": common.digest(path / "panel.parquet")},
        }

    oldmeta = meta(oldsnap)
    newmeta = meta(newsnap)
    common.save(oldsnap / "manifest.json", oldmeta)
    olds = _model_sources(oldmeta, common.NAMES, engine.args(root=old), {})
    news = _model_sources(newmeta, common.NAMES, engine.args(root=new), {})
    monkeypatch.setattr(engine, "context", lambda: (newsnap, None, None, news))
    for y in (1987, 1988):
        path, sig = olds["RF"]
        folder = path / "years" / str(y)
        sub = folder / "RF"
        sub.mkdir(parents=True)
        common.save(
            folder / "complete.json", {"year": y, "models": ["RF"], "signature": sig}
        )
        common.save(sub / "fit.json", {"year": y, "model": "RF"})
        (sub / "checkpoint.pkl").write_bytes(b"test")
        (sub / "importance.csv").write_text("data\n")
        pd.DataFrame(
            {
                "date": [f"{y}-01-31"],
                "permno": [1],
                "model": ["RF"],
                "prediction": [0.1],
            }
        ).to_csv(sub / "predictions.csv", index=False)
    engine.import_compatible()
    assert (news["RF"][0] / "years/1987/complete.json").is_file()
    assert not (news["RF"][0] / "years/1988/complete.json").is_file()
    audit = common.read(new / "reuse.json")
    assert audit[-1]["first_different_year"] == 1988


def test_preparation_resume_without_rebuilding_previous_year(tmp_path, monkeypatch):
    import types
    import prepare_resume

    monkeypatch.setattr(prepare_resume, "RUN", tmp_path)
    common.save(
        tmp_path / "_data/transfers/inventory.json", {"annual": {}, "index": {}}
    )
    common.save(tmp_path / "code/source.json", {"files": {"data.py": "this-fixture"}})
    # The real upstream generator is also exercised by its own regression suite.
    mod = types.ModuleType("toy_data")
    mod.__dict__.update({"pd": pd, "seen": [], "MACROS": [], "CHARS": []})
    script = tmp_path / "toy_data.py"
    script.write_text("""def _real_batches(cache, inputs, first, last, monthly, *, audit_path=None):
    for year in range(first.year, last.year + 1):
        seen.append(year)
        keys = ["d"]
        raw = pd.DataFrame({"d": [year]})
        yield raw[[*keys, *MACROS, *CHARS]]
""")
    exec(compile(script.read_text(), str(script), "exec"), mod.__dict__)

    class Cache:
        files = {}
        directory = tmp_path

    cfg = {"public_sha256": {}, "train_end": "2000-12", "index": "toy"}
    prepare_resume.install(mod, cfg)
    params = [Cache(), None, pd.Period("1999-01", "M"), pd.Period("2000-12", "M"), None]
    stream = mod._real_batches(*params)
    first = next(stream)
    stream.close()
    assert first.d.tolist() == [1999] and mod.seen == [1999]
    resumed = list(mod._real_batches(*params))
    assert mod.seen == [1999, 2000] and [f.d.iloc[0] for f in resumed] == [1999, 2000]
