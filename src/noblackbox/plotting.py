"""Colour scheme and Matplotlib style shared by the notes, the site and figures.

The scheme leads with rose, on warm grey neutrals with a pink undertone. The
site uses a deep rose for links and headings and a pale blush for backgrounds.
Figures need colours that can be told apart, including by readers with colour
vision deficiencies, so the series colours set rose beside three muted
companions: cornflower blue, ochre and pine green.

The Sphinx configuration (``docs/conf.py``) builds the site's theme from these
constants, so the site and the figures always match.
"""

from __future__ import annotations

import matplotlib as mpl

# -- Site accents -----------------------------------------------------------------
# For the site's links, headings and backgrounds, not for figures.
ROSE_DEEP = "#9d3d62"  # links and headings; 6.4:1 contrast on white
ROSE_SOFT = "#eba3bb"  # links in dark mode; 9.2:1 contrast on the dark background
BLUSH = "#fbf3f5"  # sidebar background
CODE_BACKGROUND = "#f7f2f3"

# -- Series colours for figures --------------------------------------------------
# Use them in this order. Checked to stay distinct under common colour vision
# deficiencies, on a white background and on the site's dark background. Rose
# and pine are close for red-green colour blindness, so a figure that uses all
# four must also label the series directly or vary line style.
ROSE = "#d26088"
CORNFLOWER = "#4493d0"
OCHRE = "#a36e09"
PINE = "#168f70"
SERIES = (ROSE, CORNFLOWER, OCHRE, PINE)

# -- Inks for text, axes and grid lines ------------------------------------------
INK = "#2b2226"
MUTED = "#6b5e63"
GRID = "#ece4e6"

# -- Light tints, for backgrounds and shaded regions -----------------------------
ROSE_TINT = "#fce8ef"
CORNFLOWER_TINT = "#e8f2fb"
OCHRE_TINT = "#fbf1df"
PINE_TINT = "#e3f5ef"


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
