"""Register each delivered exhibit with its generating study and underlying table."""

import base64
import html
import json
import re
import shutil
from pathlib import Path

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
        'contributors = ["Ivonne Li", "Jiarui Feng", "Hanyang Liu", "Sally Cheng"]',
        'os_compatibility = ["Windows", "Linux", "macOS"]',
        'requires_chartbook = ">=0.4.0"',
    ]
    sections.extend(
        [
            "",
            "[notebooks.data_tour]",
            'name = "From forecasts to the research exhibits"',
            'path = "data_tour.ipynb"',
        ]
    )
    shutil.copyfile(
        Path(__file__).with_name("data_tour.ipynb"), root / "data_tour.ipynb"
    )
    contents = ['<p><a href="data_tour.ipynb">Data tour notebook</a></p>']
    data_ids = {}

    def register(path, name, source):
        relative = path.relative_to(root).as_posix()
        key = re.sub(r"[^a-zA-Z0-9_]", "_", relative.removesuffix(".csv"))
        if path not in data_ids:
            data_ids[path] = key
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

    def chart(path, table, title, source):
        rel = path.relative_to(root).as_posix()
        if not table.is_file():
            return f'<a href="{html.escape(rel)}">{html.escape(title)}</a>'
        register(table, table.stem.replace("_", " "), source)
        view = path.with_suffix(".html")
        image = base64.b64encode(path.read_bytes()).decode("ascii")
        view.write_text(
            f'<!DOCTYPE html><meta charset="utf-8"><title>{html.escape(title)}</title>'
            f'<img style="max-width:100%" alt="{html.escape(title)}" src="data:image/png;base64,{image}">'
        )
        key = re.sub(r"[^a-zA-Z0-9_]", "_", rel.removesuffix(".png"))
        sections.extend(
            [
                "",
                f"[charts.{key}]",
                "name = " + json.dumps(title),
                "path = " + json.dumps(view.relative_to(root).as_posix()),
                "dataframe = " + json.dumps(data_ids[table]),
                "docs = " + json.dumps(title),
            ]
        )
        return f'<a href="{html.escape(rel)}">{html.escape(title)}</a>'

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
            for number, title in [
                (4, "Characteristic importance"),
                (5, "Importance ranks"),
                (9, "Cumulative returns"),
            ]:
                stem = f"figure_{number:02}"
                path = folder / (stem + ".png")
                table = folder / (
                    stem
                    + ("_data.csv" if owner == "ivonne" and number != 9 else ".csv")
                )
                if path.is_file():
                    links.append(
                        chart(path, table, f"Figure {number}. {title}", owner.title())
                    )
            if links:
                contents.append(
                    f"<h2>{owner.title()} · {html.escape(folder.name)}</h2><ul>"
                    + "".join("<li>" + link + "</li>" for link in links)
                    + "</ul>"
                )
    costs = root / "transaction_costs"
    if costs.is_dir():
        from gkx_cost_report import CHARTS

        source = "Hanyang Liu and Sally Cheng, Ivonne portfolio handoff"
        links = [
            register(p, p.stem.replace("_", " "), source)
            for p in sorted(costs.glob("*.csv"))
        ]
        for stem, (frame, title) in CHARTS.items():
            path = costs / (stem + ".png")
            if path.is_file():
                links.append(chart(path, costs / (frame + ".csv"), title, source))
        contents.append(
            "<h2>Transaction costs</h2><ul>"
            + "".join("<li>" + v + "</li>" for v in links)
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


def execute_tour(path):
    """Execute the project-owned notebook in an isolated IPython process and retain rich tables."""
    import nbformat
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output

    notebook = nbformat.read(path, as_version=4)
    shell = InteractiveShell.instance()
    count = 0
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        with capture_output() as output:
            run = shell.run_cell(cell.source, store_history=False)
        run.raise_error()
        count += 1
        cell.execution_count = count
        cell.outputs = [
            nbformat.v4.new_output("stream", name=name, text=value)
            for name, value in (("stdout", output.stdout), ("stderr", output.stderr))
            if value
        ]
        for display in output.outputs:
            cell.outputs.append(
                nbformat.v4.new_output(
                    "display_data", data=display.data, metadata=display.metadata
                )
            )
    nbformat.validate(notebook)
    nbformat.write(notebook, path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Execute the fixed team data tour from its result directory."
    )
    parser.add_argument("notebook", type=Path)
    execute_tour(parser.parse_args().notebook)
