"""Colour scheme and Matplotlib style shared by the notes, the site and figures.

The scheme is based on Figma's "Sapphire ash morning" website colour scheme.
Its colours are pale, which suits page backgrounds and accents. Lines and
markers in figures need more colour than that to be told apart, including by
readers with colour vision deficiencies, so the series colours are deeper
versions of the same hues.

The Sphinx configuration (``docs/conf.py``) builds the site's theme from these
constants, so the site and the figures always match.
"""

from __future__ import annotations

import matplotlib as mpl

# -- The original scheme --------------------------------------------------------
# Used for the site's accents. Too pale for lines and markers in figures.
SCHEME_SAPPHIRE = "#35627a"
SCHEME_PINK = "#e5aea9"
SCHEME_TERRACOTTA = "#b46258"
SCHEME_LAVENDER = "#a6a9d0"
SCHEME_WHITE = "#f5f5f5"
SCHEME_ASH = "#8e9a98"

# -- Series colours for figures --------------------------------------------------
# Use them in this order. Checked to stay distinct under common colour vision
# deficiencies, on a white background and on the site's dark background.
SAPPHIRE = "#0e729c"
TERRACOTTA = "#b46258"
LAVENDER = "#878ad1"
SAGE = "#23a194"
SERIES = (SAPPHIRE, TERRACOTTA, LAVENDER, SAGE)

# -- Inks for text, axes and grid lines ------------------------------------------
INK = "#1a2931"
MUTED = "#566768"
GRID = "#e1e5e8"

# -- Light tints, for backgrounds and shaded regions -----------------------------
SAPPHIRE_TINT = "#e6f1f8"
TERRACOTTA_TINT = "#ffece9"
LAVENDER_TINT = "#eff1ff"
SAGE_TINT = "#e5f8f5"
PINK_TINT = "#ffe7e4"


def apply_style() -> None:
    """Set Matplotlib's defaults to the notes' figure style.

    Sets text, axis labels and titles to ``INK``, the axes' edges, ticks and
    tick labels to ``MUTED``, and grid lines to ``GRID``. Sets the colour cycle to
    ``SERIES``, so that lines and markers plotted without a colour use the
    series colours in order. Figures, saved figures and axes keep a white
    background, so they read the same on the site's light and dark themes.

    It also sets the layout: a resolution of 110 dpi, 10.5 pt text, bold
    11 pt titles, no top or right spines, a grid on every axes with 0.6 pt
    lines, 2 pt plotted lines and legends without a frame.

    Call it once, in a notebook's first figure cell. It changes global
    state (``matplotlib.rcParams``) for the rest of the session. Only the
    settings above are changed, and calling it again has no further effect.
    """
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.facecolor": "white",
            "font.size": 10.5,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.edgecolor": MUTED,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.prop_cycle": mpl.cycler(color=list(SERIES)),
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "lines.linewidth": 2,
            "legend.frameon": False,
        }
    )
