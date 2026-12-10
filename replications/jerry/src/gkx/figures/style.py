"""Paper figure labels, colours, captions and export settings."""




MODELS = ("PLS", "PCR", "ENet", "GLM", "RF", "GBRT", "NN1", "NN2", "NN3", "NN4", "NN5")


LABELS = {"OLS-3": "OLS-3+H", "ENet": "ENet+H", "GLM": "GLM+H", "GBRT": "GBRT+H"}


BAR_MODELS = ("PLS", "PCR", "ENet", "GLM", "RF", "GBRT", "NN2", "NN3")


PATH_COLORS = {
    "OLS-3": "#00bdbd",
    "PLS": "#008000",
    "PCR": "#0000ff",
    "ENet": "#bd00bd",
    "GLM": "#b4b700",
    "RF": "#bf5019",
    "GBRT": "#eba500",
    "NN4": "#ff0000",
}


STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "axes.linewidth": 0.6,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
}


def _caption(fig, x, top, step, number, title, lines):
    fig.text(x, top, f"Figure {number}", va="top", weight="bold", fontsize=14)
    fig.text(x, top - step, title, va="top", weight="bold", fontsize=14)
    fig.text(
        x, top - 2 * step, "\n".join(lines), va="top", linespacing=1.18, fontsize=14.2
    )


def _save(fig, outdir, name):
    fig.savefig(outdir / f"{name}.pdf", dpi=200)
    fig.savefig(outdir / f"{name}.png", dpi=100)
    fig.clear()
