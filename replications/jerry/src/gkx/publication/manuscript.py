"""Assemble the manuscript PDF and populate its LaTeX template."""

import io
import textwrap
from pathlib import Path

from matplotlib.figure import Figure
from pypdf import PdfReader, PdfWriter


def _tex(text):
    escaped = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_"}
    return "".join(escaped.get(ch, ch) for ch in text)


def _report(outdir, status, subtitle, notes, exhibits):
    """Generate equivalent covers for the editable TeX report and ready-to-read PDF."""
    page = Figure(figsize=(8.5, 11))
    page.text(0.09, 0.91, "FINM 32800   /   PROJECT 12", size=11, weight="bold")
    page.text(
        0.09,
        0.81,
        "Empirical Asset Pricing\nvia Machine Learning",
        size=27,
        family="serif",
    )
    page.text(0.09, 0.73, status, size=14, weight="bold", color="#175077")
    page.text(0.09, 0.69, subtitle, size=11)
    y = 0.62
    for note in notes:
        lines = textwrap.wrap(note, width=83)
        page.text(0.09, y, "\n".join(lines), va="top", size=10.5, linespacing=1.35)
        y -= 0.033 * len(lines) + 0.036
    cover = io.BytesIO()
    page.savefig(cover, format="pdf")
    page.clear()
    cover.seek(0)
    pdf = PdfWriter()
    pdf.append(PdfReader(cover), outline_item="Run details")
    for stem, (label, _) in exhibits.items():
        pdf.append(str(outdir / f"{stem}.pdf"), outline_item=label)
    pdf.add_metadata({"/Title": f"FINM 32800 P12 - {status}", "/Subject": subtitle})
    pdf.write(outdir / "report.pdf")
    pdf.close()

    template = (Path(__file__).resolve().parents[3] / "reports/replication.tex").read_text(
        encoding="utf-8"
    )
    cover_text = [
        r"{\Large\bfseries " + _tex(status) + r"}\par",
        _tex(subtitle) + r"\par\medskip",
        *[_tex(n) + r"\par\medskip" for n in notes],
    ]
    pages = [
        r"\clearpage\noindent\includegraphics[width=\textwidth,height=.83\textheight,keepaspectratio]{"
        + stem
        + ".pdf}"
        + r"\par\medskip\noindent\textbf{"
        + _tex(name)
        + "}. "
        + _tex(caption)
        for stem, (name, caption) in exhibits.items()
    ]
    tex = template.replace("%%GKX_COVER%%", "\n".join(cover_text))
    (outdir / "report.tex").write_text(
        tex.replace("%%GKX_EXHIBITS%%", "\n".join(pages)), encoding="utf-8"
    )
