"""Index only the tables actually produced by each independent study."""

import html
import json
import re

from handoff import TABLES

TITLES = {
    1: "Stock forecast accuracy",
    3: "Forecast comparison tests",
    4: "Macro predictor importance",
    5: "Portfolio forecast accuracy",
    7: "Prediction-sorted portfolios",
    8: "Portfolio risk and turnover",
}


def write_catalogue(root):
    sections = [
        "[project]",
        'name = "GKX replication comparison"',
        'description = "Independent FINM 32800 replication and update"',
        'maintainer = "FINM 32800 P12"',
        'contributors = ["Ivonne Li", "Jiarui Feng"]',
        'os_compatibility = ["Windows", "Linux", "macOS"]',
        'requires_chartbook = ">=0.4.0"',
    ]
    contents = []

    def register(path, name, source):
        relative = path.relative_to(root).as_posix()
        key = re.sub(r"[^a-zA-Z0-9_]", "_", relative.removesuffix(".csv"))
        sections.extend(
            [
                "",
                f"[dataframes.{key}]",
                "name = " + json.dumps(name),
                "path = " + json.dumps(relative),
                "sources = " + json.dumps([source]),
                "docs = " + json.dumps(name),
            ]
        )
        return f'<a href="{html.escape(relative, quote=True)}">{html.escape(name)}</a>'

    for owner in ("ivonne", "jerry"):
        for folder in sorted((root / owner).iterdir()):
            if not folder.is_dir():
                continue
            links = []
            for n in TABLES:
                path = folder / f"table_{n:02}.csv"
                if path.is_file():
                    links.append(
                        register(
                            path,
                            f"Table {n}. {TITLES[n]}",
                            f"{owner.title()} {folder.name}",
                        )
                    )
            if links:
                contents.append(
                    f"<h2>{owner.title()} · {html.escape(folder.name)}</h2><ul>"
                    + "".join("<li>" + link + "</li>" for link in links)
                    + "</ul>"
                )
    compare = sorted((root / "comparison").glob("*.csv"))
    if compare:
        links = [
            register(path, path.stem.replace("_", " "), "Independent study outputs")
            for path in compare
        ]
        contents.append(
            "<h2>Comparison</h2><ul>"
            + "".join("<li>" + link + "</li>" for link in links)
            + "</ul>"
        )
    (root / "README.md").write_text(
        "# GKX replication comparison\n\n"
        "Ivonne's and Jerry's directories contain independently generated study tables. "
        "Cross-implementation comparisons retain the original stock universes and period coverage. "
        "The manifest records the source and profile for each study.\n",
        encoding="utf-8",
    )
    (root / "chartbook.toml").write_text("\n".join(sections) + "\n", encoding="utf-8")
    (root / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>GKX replication comparison</title>'
        "<main><h1>GKX replication comparison</h1>"
        + "".join(contents)
        + "</main></html>",
        encoding="utf-8",
    )
