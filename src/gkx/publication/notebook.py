"""Create the executed data-tour notebook from the run's aggregate tables."""

import inspect
import io
import json
from contextlib import redirect_stdout

import pandas as pd


def show_coverage(folder):
    coverage = pd.read_csv(folder / "table_coverage.csv")
    print(coverage.to_string(index=False, float_format=lambda value: f"{value:.3f}"))


def show_accuracy(folder):
    scores = pd.read_csv(folder / "model_summary.csv").set_index("model")
    computed = 100 * (1 - scores.sse / scores.zero_sse.where(scores.zero_sse > 0))
    print(
        computed.sort_values(ascending=False).round(3).rename("OOS R-squared (%)").to_string()
    )


def show_portfolio(folder):
    paths = pd.read_csv(folder / "figure_09.csv")
    nn = paths[paths.model.eq("NN4")]
    cols = ["date", "series", "monthly_excess_return", "cumulative_log_return"]
    print(nn.loc[nn.date.eq(nn.date.max()), cols].to_string(index=False))


def _data_tour(outdir, status, subtitle):
    """Run each data tour calculation and embed its executable Python source and stdout."""
    steps = [
        ("01", "Measure feature coverage before median imputation", show_coverage),
        (
            "02",
            "Recompute pooled test-sample accuracy from the two sums of squares",
            show_accuracy,
        ),
        (
            "03",
            "Trace one month's returns to the NN4 curves in Figure 9",
            show_portfolio,
        ),
    ]
    cells = [
        {
            "cell_type": "markdown",
            "id": "intro",
            "metadata": {},
            "source": f"# Cleaned data and forecast evaluation\n\n**{status}**. {subtitle}. "
            "Run this notebook from the exhibits directory alongside its CSV files.",
        }
    ]
    setup = "from pathlib import Path\nimport pandas as pd\nfolder = Path('.')\n\n"
    for count, (key, instruction, calculation) in enumerate(steps, 1):
        source = (
            (setup if count == 1 else "")
            + inspect.getsource(calculation)
            + f"\n{calculation.__name__}(folder)"
        )
        cells.append(
            {
                "cell_type": "markdown",
                "id": "notes-" + key,
                "metadata": {},
                "source": "## " + instruction,
            }
        )
        stream = io.StringIO()
        with redirect_stdout(stream):
            calculation(outdir)
        cells.append(
            {
                "cell_type": "code",
                "id": "code-" + key,
                "metadata": {},
                "source": source,
                "execution_count": count,
                "outputs": [
                    {
                        "output_type": "stream",
                        "name": "stdout",
                        "text": stream.getvalue(),
                    }
                ],
            }
        )
    meta = {
        "kernelspec": {
            "name": "python3",
            "display_name": "Python 3",
            "language": "python",
        },
        "language_info": {"name": "python"},
    }
    notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": meta, "cells": cells}
    (outdir / "data_tour.ipynb").write_text(json.dumps(notebook, indent=1), encoding="utf-8")
