"""Colour scheme and Matplotlib style shared by the notes, the site and figures.

The scheme is "plaster and eucalyptus": a dusty plaster pink paired with its
complement, a cool eucalyptus green, on a warm beige background. In light mode
the site uses deep eucalyptus for headings, deep plaster for links and beige for
the page. Dark mode uses lighter eucalyptus and plaster on a warm charcoal page
(the ``DARK_*`` constants), and these are for the site only.
Figures need colours that can be told apart, including by readers with colour
vision deficiencies, so the series colours set deep eucalyptus and terracotta
(the plaster pink deepened) beside two supporting colours, slate blue and ochre.

The Sphinx configuration (``docs/conf.py``) builds the site's light and dark
themes from these constants, so the site and the figures always match. Figures
look the same in both: white, with the same series colours. In dark mode the
site frames them with a ``DARK_CARD`` panel.
"""

from __future__ import annotations

import matplotlib as mpl

# -- Site accents -----------------------------------------------------------------
# For the site's links, highlights and backgrounds, not for figures.
PLASTER = "#ddb3a6"  # plaster pink: brand fill
PLASTER_DEEP = "#9a5444"  # links; 5.0:1 contrast on BEIGE
EUCALYPTUS = "#7fa39d"  # highlights: rules and underlines, never text
BEIGE = "#f7f1e8"  # page background
CARD = "#fffcf7"  # sidebar, code and panel background on the beige page

# -- Series colours for figures --------------------------------------------------
# Use them in this order. Checked with a colour vision deficiency simulation
# (Machado et al. 2009, full severity): every pair stays at least Delta E 14.1
# apart for deuteranopia, protanopia and tritanopia. Ochre is light (2.6:1 on
# white), so use it for lines at least 2 pt wide, fills or large markers.
EUCALYPTUS_DEEP = "#3b5b57"  # also the site's headings; 6.6:1 contrast on BEIGE
TERRACOTTA = "#c46f5c"
SLATE = "#5b6fa8"
OCHRE = "#c99a3a"
SERIES = (EUCALYPTUS_DEEP, TERRACOTTA, SLATE, OCHRE)

# -- Inks for text, axes and grid lines ------------------------------------------
INK = "#2e2a28"
MUTED = "#6e6661"
GRID = "#e9e1d6"

# -- Light tints, for backgrounds and shaded regions -----------------------------
EUCALYPTUS_TINT = "#e4eeec"
TERRACOTTA_TINT = "#f8e9e3"
SLATE_TINT = "#e6eaf4"
OCHRE_TINT = "#f8eedb"

# -- Dark mode, for the site only ------------------------------------------------
# The same plaster and eucalyptus on a warm charcoal. Every text colour reaches at
# least 5.6:1 on DARK_BACKGROUND. Figures don't change: they keep their white
# background and series colours, framed by a DARK_CARD panel.
DARK_BACKGROUND = "#221e1d"  # page background
DARK_CARD = "#2c2725"  # sidebar, panels and figure frames
DARK_BORDER = "#3e3734"  # hairlines and borders
DARK_CODE_BACKGROUND = "#2a2524"  # code blocks
DARK_TEXT = "#ece4dc"  # body text; 13:1 on DARK_BACKGROUND
DARK_MUTED = "#b3a8a0"  # captions and secondary text; 7:1
DARK_HEADING = "#a3c7c0"  # headings, light eucalyptus; 9:1
DARK_LINK = "#e8b9aa"  # links, light plaster; 9:1
DARK_DATE_BACKGROUND = "#2f4441"  # note, tip and hint admonitions
DARK_TAG_BACKGROUND = "#4a3530"  # highlights; important, warning and caution admonitions


def apply_style() -> None:
    """Set Matplotlib's defaults to the notes' figure style.

    Sets text, axis labels and titles to ``INK``, the axes' edges, ticks and
    tick labels to ``MUTED``, and grid lines to ``GRID``. Sets the colour cycle to
    ``SERIES``, so that lines and markers plotted without a colour use the
    series colours in order. Figures, saved figures and axes keep a white
    background, so they stand out as panels on the site's beige page. The
    style has no dark variant: figures stay white in the site's dark mode too.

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
