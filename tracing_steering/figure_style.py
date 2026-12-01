# Shared matplotlib style for the static figures of this directory.
#
# The figures are drawn at the paper's single-column text width (6.5 in) or a fraction of it, in
# STIX (the LaTeX-compatible face bundled with matplotlib, for text and math alike), at 8.5-9.5 pt.
# Text is embedded as TrueType so it stays selectable in the PDF.
#
# The JSON sources keep the error bands of the original interactive figures (a few thousandths
# wide for the probes and the variance decomposition). The figures leave them out;
# PAPER_BANDS=1 draws them.

import os
import re

import matplotlib as mpl

TEXT_WIDTH_IN = 6.5
GRID = "#e6e5df"
AXIS = "#8c8b84"
INK = "#111111"
MUTED = "#52514e"

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "figures")

BANDS = os.environ.get("PAPER_BANDS") == "1"


def use():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "STIX Two Text", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9, "axes.labelsize": 9.5, "axes.titlesize": 10,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "xtick.color": AXIS, "ytick.color": AXIS,
        "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "axes.labelcolor": INK, "text.color": INK,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False, "legend.handlelength": 2.4, "legend.borderaxespad": 0.4,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 220, "figure.dpi": 110,
    })


def band(trace):
    """A Plotly fill='toself' band (one bound forward, the other back) -> x, lo, hi."""
    x, y = trace["x"], trace["y"]
    n = len(x) // 2
    a, b = y[:n], y[n:][::-1]
    lo = [min(u, v) for u, v in zip(a, b)]
    hi = [max(u, v) for u, v in zip(a, b)]
    return x[:n], lo, hi


def rgba(s):
    """'rgba(42,120,214,0.14)' -> (r, g, b, a) in [0, 1]."""
    m = re.match(r"rgba?\(([^)]+)\)", s)
    parts = [float(v) for v in m.group(1).split(",")]
    r, g, b = [v / 255 for v in parts[:3]]
    a = parts[3] if len(parts) > 3 else 1.0
    return (r, g, b, a)


def save(fig, stem, dpi=300):
    """figures/<stem>.pdf and figures/<stem>.png (the PNG at `dpi`, as embedded in the post)."""
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, f"{stem}.pdf"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(os.path.join(OUT, f"{stem}.png"), bbox_inches="tight", pad_inches=0.03, dpi=dpi)
    print(f"wrote tracing_steering/figures/{stem}.pdf and .png")
