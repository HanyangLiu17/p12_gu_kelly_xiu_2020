"""Typeset Table1/3/4/5/7/8.png from the supplied exhibit templates.

Coordinates are in pixels of the original crop. Numbers and plotted bars
come exclusively from the input DataFrames. PDF output remains vector.
"""

from statistics import NormalDist

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np

from ..portfolios import MODELS, ROBUST


SIZES = {1: (1314, 818), 3: (1330, 786), 4: (1280, 990), 5: (1164, 1440), 7: (914, 1540), 8: (918, 804)}
TITLES = {
    1: r"Monthly out-of-sample stock-level prediction performance (percentage $R^2_{\mathrm{oos}}$)",
    3: "Comparison of monthly out-of-sample prediction using Diebold-Mariano tests",
    4: "Variable importance for macroeconomic predictors",
    5: r"Monthly portfolio-level out-of-sample predictive $R^2$",
    7: "Performance of the machine learning portfolios",
    8: "Drawdowns, turnover, and risk-adjusted performance of machine learning portfolios",
}
COLORS = [
    "#e6e510",
    "#ffcd25",
    "#ffb64b",
    "#abc264",
    "#42b987",
    "#00ac9b",
    "#00aec6",
    "#009ddd",
    "#0076bd",
    "#3459a5",
    "#413492",
]


def model_label(model, split=False):
    return model + (("\n" if split else "") + "+H" if model in ROBUST else "")


def number(value, blank="—"):
    return f"{value:.2f}".replace("-", "−") if np.isfinite(value) else blank


class Page:
    def __init__(self, number_):
        self.width, self.height = SIZES[number_]
        # Agg truncates a fractional pixel; 804/100*100 can round to 803.999...
        inches = np.nextafter(np.array([self.width, self.height]) / 100, np.inf)
        self.fig = Figure(figsize=inches, dpi=100)
        FigureCanvasAgg(self.fig)
        self.canvas = self.fig.add_axes([0, 0, 1, 1], xlim=(0, self.width), ylim=(self.height, 0))
        self.canvas.set_axis_off()

    def text(self, x, y, label, px, *, left=False, bold=False, italic=False):
        self.canvas.text(
            x,
            y,
            str(label),
            va="center",
            ha="left" if left else "center",
            fontsize=px * 0.72,
            fontweight="bold" if bold else "normal",
            fontstyle="italic" if italic else "normal",
            linespacing=1.03,
        )

    def line(self, x1, x2, y, px=1.5):
        self.canvas.plot([x1, x2], [y, y], color="black", lw=px * 0.72, solid_capstyle="butt")

    def title(self, n, left, y, gap, size):
        self.text(left, y, f"Table {n}", size, left=True, bold=True)
        self.text(left, y + gap, TITLES[n], size, left=True, bold=True)

    def note(self, rows, left, first, step, size):
        for i, row in enumerate(rows):
            self.text(left, first + i * step, row, size, left=True)

    def numbers(self, xs, y, values, size, cell_width=70):
        for x, value in zip(xs, values):
            s = number(value)
            fitted = min(size, 2.1 * cell_width / max(len(s) - 0.5, 1))
            self.text(x, y, s, fitted)

    def headers(self, xs, y, models, size, split=True):
        for x, model in zip(xs, models):
            label = model_label(model, split)
            if split and "\n" not in label:
                label += "\n "
            self.text(x, y, label, size)

    def bars(self, box, data, groups, labels, colors, limits, angle, legend, ylabel=""):
        x, y, w, h = box
        ax = self.fig.add_axes(
            [x / self.width, 1 - (y + h) / self.height, w / self.width, h / self.height]
        )
        pos = np.arange(len(groups))
        width = 0.82 / len(labels) if len(labels) > 3 else 0.22
        for j, label in enumerate(labels):
            ax.bar(
                pos + (j - (len(labels) - 1) / 2) * width,
                data[:, j],
                width,
                color=colors[j],
                linewidth=0,
                label=label,
            )
        ax.set_xticks(
            pos, groups, rotation=angle, ha="left" if angle else "center", rotation_mode="anchor"
        )
        ax.set_xlim(-1, len(groups) if angle else len(groups) - 0.2)
        ax.grid(True, color="#dedee3", lw=0.65)
        ax.set_axisbelow(True)
        ax.axhline(0, color="#555555", lw=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color("#555555")
        finite = data[np.isfinite(data)]
        low, high = limits
        if len(finite) and (finite.min() < low or finite.max() > high):
            low, high = min(0, finite.min()), max(0, finite.max())
            pad = 0.06 * (high - low)
            low, high = low - pad, high + pad
            ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.set_ylim(low, high)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="both", direction="in", length=6, width=0.65, colors="#3e3e3e")
        ax.legend(
            loc=legend,
            ncols=1,
            frameon=True,
            fancybox=False,
            framealpha=1,
            facecolor="white",
            edgecolor="none",
            fontsize=13,
            handlelength=1.25,
            handletextpad=0.18,
            labelspacing=0.14,
            borderaxespad=0.45 if angle else 1.0,
        )


def _table1(p, f):
    p.title(1, 49, 51, 32, 28)
    xs = [237, 325, 407, 482, 560, 639, 712, 793, 875, 948, 1021, 1094, 1166]
    p.line(49, 1201, 121, 2.1)
    p.headers(xs, 160, MODELS, 23)
    p.line(49, 1201, 197)
    for row, (label, values) in enumerate(f.iterrows()):
        y = 220 + 32 * row
        p.text(49, y, label, 23, left=True)
        p.numbers(xs, y, values, 23)
    p.line(49, 1201, 301, 2.1)
    p.bars(
        (129, 323, 1048, 400),
        f.iloc[:, 1:].T.to_numpy(),
        [model_label(m) for m in MODELS[1:]],
        ["All", "Top", "Bottom"],
        [COLORS[-1], COLORS[5], COLORS[0]],
        (-0.2, 0.8),
        -45,
        "upper left",
        r"$R^2_{oos}$",
    )


def _table3(p, f):
    p.title(3, 42, 53, 32, 28)
    xs = [214, 307, 401, 498, 598, 692, 782, 880, 974, 1058, 1147, 1242]
    p.line(42, 1282, 122, 3)
    p.headers(xs, 164, MODELS[1:], 28)
    p.line(42, 1282, 206, 2)
    for i, (m, values) in enumerate(f.iterrows()):
        y = 232 + 32 * i
        p.text(42, y, model_label(m), 28, left=True)
        for j in range(i, len(xs)):
            v = values.iloc[j]
            starred = v > NormalDist().inv_cdf(1 - 0.05 / 12)
            p.text(
                xs[j], y, number(v) + ("*" if starred else ""), 28, bold=v > NormalDist().inv_cdf(0.95)
            )
    p.line(42, 1282, 609, 3)
    p.note(
        [
            "The entries compare monthly stock-level forecast losses for the thirteen models. Positive values favor the",
            "column model. The test uses monthly cross-sectional loss differences and a Newey–West standard error.",
            "Bold values meet the one-sided 5% cutoff for an individual comparison. An asterisk identifies a result",
            "that also meets the 5% Bonferroni cutoff across twelve comparisons.",
        ],
        42,
        636,
        32,
        26,
    )


def _table4(p, f):
    p.title(4, 17, 31, 32, 28)
    xs = [128, 213, 339, 462, 552, 660, 770, 859, 949, 1038, 1126]
    p.line(22, 1162, 102, 2)
    p.headers(xs, 122, MODELS[2:], 23, False)
    p.line(22, 1162, 142)
    for i, (label, values) in enumerate(f.iterrows()):
        y = 162 + 26.5 * i
        p.text(22, y, label, 23, left=True)
        p.numbers(xs, y, values, 23)
    p.line(22, 1162, 364, 2)
    p.bars(
        (71, 386, 1098, 459),
        f.to_numpy() / 100,
        f.index,
        [model_label(m) for m in MODELS[2:]],
        COLORS,
        (0, 0.6),
        0,
        "upper right",
    )
    p.note(
        [
            "Importance is averaged over annual training samples for each of the eight macroeconomic variables.",
            "The table shows percentage shares within each model. The lower panel displays the same shares",
            "on a scale from zero to one.",
        ],
        17,
        898,
        32,
        27,
    )


def _table5(p, f):
    p.title(5, 20, 32, 29, 25)
    xs = [264, 349, 426, 503, 579, 659, 740, 820, 895, 969, 1044, 1116]
    p.headers(xs, 120, MODELS[1:], 25)
    p.line(20, 1136, 157, 2)
    p.text(20, 180, "A. Common factor portfolios", 25, left=True, italic=True)
    p.text(20, 408, "B. Subcomponents of factor portfolios", 25, left=True, italic=True)
    for i, (label, values) in enumerate(f.iterrows()):
        y = 209 + 28.7 * i if i < 6 else 437 + ((i - 6) // 6) * 200.7 + ((i - 6) % 6) * 28.7
        p.text(20, y, label.split("/")[-1], 25, left=True)
        p.numbers(xs, y, values, 25)
    p.line(20, 1136, 1208, 3)
    p.note(
        [
            "Each entry is the monthly out-of-sample predictive R², in percent, of a portfolio forecast constructed",
            "from individual stock predictions. Portfolio returns and forecasts use the same formation-date weights.",
            "OLS-3 uses size, book-to-market and momentum. The remaining columns cover dimension reduction,",
            "regularized regressions, tree models and five neural networks. The suffix +H denotes Huber loss.",
            "Panel A contains the S&P 500 and five factor portfolios. Panel B reports the corresponding stock",
            "groups sorted independently on size and book-to-market, investment, profitability or momentum.",
            "The benchmark is the expanding mean of portfolio returns observed before the forecast month.",
        ],
        20,
        1239,
        28.5,
        24,
    )


def _table7(p, f):
    p.title(7, 19, 28, 23, 20)
    xs = [133, 207, 276, 347, 415, 486, 553, 610, 674, 744, 805, 866]
    for block in range(4):
        top = 84 + 340.3 * block
        models = MODELS[1 + 3 * block : 4 + 3 * block]
        p.headers([237, 510, 769], top, models, 20, False)
        p.line(19, 886, top + 19)
        for x, label in zip(xs, ["Pred", "Avg", "SD", "SR"] * 3):
            p.text(x, top + 37, label, 20)
        p.line(19, 886, top + 55)
        sub = [f.loc[m] for m in models]
        for i, label in enumerate(sub[0].index):
            y = top + 73 + 22.65 * i + (6 if i == 10 else 0)
            p.text(19, y, label, 20, left=True)
            p.numbers(xs, y, np.concatenate([m.iloc[i].values for m in sub]), 20, 56)
        p.line(19, 886, top + 323, 2 if block == 3 else 1.3)
    p.note(
        [
            "Stocks are sorted monthly by their predicted returns into ten value-weighted portfolios. Pred and Avg",
            "are the time-series means of predicted and realized monthly excess returns. SD denotes the monthly",
            "standard deviation. These three statistics are in percentage points. SR is the annualized Sharpe ratio.",
            "H-L denotes the difference between the high-prediction and low-prediction portfolios.",
        ],
        19,
        1448,
        22,
        19,
    )


def _table8(p, f):
    p.title(8, 20, 35, 24, 20)
    xs = [189, 250, 312, 373, 434, 494, 555, 617, 678, 740, 801, 863]
    p.headers(xs, 104, MODELS[1:], 20)
    p.line(20, 888, 134)
    specs = [("VW", 0, 3, 152), ("EW", 0, 3, 263), ("VW", 3, 8, 375), ("EW", 3, 8, 535)]
    for weighting, start, end, y in specs:
        name = "value weighted" if weighting == "VW" else "equally weighted"
        heading = "Drawdowns and turnover" if start == 0 else "Risk-adjusted performance"
        p.text(20, y, f"{heading} ({name})", 20, left=True)
        sub = f.loc[weighting].iloc[start:end]
        for i, (label, values) in enumerate(sub.iterrows(), 1):
            p.text(20, y + 22.2 * i, label, 20, left=True)
            p.numbers(xs, y + 22.2 * i, values, 20, 55)
    p.line(20, 888, 667, 2)
    p.note(
        [
            "The first two panels give maximum log drawdown, largest monthly loss and mean turnover of the",
            "high-minus-low strategies, in percent. The last two panels give the average monthly spread and its",
            "regression on the five Fama–French factors plus momentum. Alpha and R² are reported in percent.",
            "The final row is the annualized information ratio calculated from the monthly regression residuals.",
        ],
        20,
        685,
        22.4,
        19,
    )


def render_table(n, frame, stem):
    with mpl.rc_context(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
            "font.size": 14,
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "savefig.bbox": None,
        }
    ):
        page = Page(n)
        {1: _table1, 3: _table3, 4: _table4, 5: _table5, 7: _table7, 8: _table8}[n](page, frame)
        for suffix in (".png", ".pdf"):
            page.fig.savefig(stem.with_suffix(suffix), dpi=100, facecolor="white")
        page.fig.clear()
    # LaTeX may be compiled from a different working directory. Include this
    # fragment with the tables directory on the report's graphicspath.
    stem.with_suffix(".tex").write_text(
        r"\includegraphics[width=\linewidth,height=.90\textheight,keepaspectratio]{"
        + stem.name
        + ".pdf}\n",
        encoding="utf-8",
    )
