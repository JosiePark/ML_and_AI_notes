"""Sphinx configuration for No Black Boxes."""

from importlib.metadata import version as _version

from noblackbox import plotting as _palette

project = "No Black Boxes"
author = "JosiePark"
copyright = "2026, JosiePark"
release = _version("no-black-boxes")

extensions = [
    "myst_nb",  # Markdown (.md) and Jupyter notebook (.ipynb) pages
    "autoapi.extension",  # API reference generated from src/noblackbox
    "sphinx.ext.napoleon",  # NumPy-style docstrings
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
]

exclude_patterns = ["_build", "jupyter_execute", "**.ipynb_checkpoints", "CLAUDE.md"]

# -- MyST / notebooks -------------------------------------------------------
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist"]
# "cache" executes notebooks at build time and re-runs only those that changed.
# Use "off" to publish notebooks exactly as saved (outputs included).
nb_execution_mode = "cache"
nb_execution_timeout = 300
nb_execution_raise_on_error = True

# -- API docs -----------------------------------------------------------------
autoapi_dirs = ["../src/noblackbox"]
autoapi_root = "autoapi"
autoapi_add_toctree_entry = False
autoapi_options = ["members", "undoc-members", "show-inheritance", "show-module-summary"]

napoleon_use_ivar = True  # avoid duplicate entries for dataclass fields

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
}

# -- HTML ---------------------------------------------------------------------
html_theme = "furo"
html_title = "No Black Boxes"
html_static_path = ["_static"]
html_css_files = ["custom.css"]

# The colour scheme lives in noblackbox.plotting, so the site and the figures
# match. "color-heading" is our own variable, used in _static/custom.css.
html_theme_options = {
    "light_css_variables": {
        "color-brand-primary": _palette.SCHEME_SAPPHIRE,
        "color-brand-content": _palette.SCHEME_SAPPHIRE,
        "color-heading": _palette.SCHEME_SAPPHIRE,
        "color-foreground-primary": _palette.INK,
        "color-foreground-secondary": _palette.MUTED,
        "color-sidebar-background": "#f6f6fc",
        "color-code-background": _palette.SCHEME_WHITE,
        "color-highlighted-background": _palette.PINK_TINT,
        "color-admonition-title--note": _palette.LAVENDER,
        "color-admonition-title-background--note": _palette.LAVENDER_TINT,
        "color-admonition-title--tip": _palette.SAGE,
        "color-admonition-title-background--tip": _palette.SAGE_TINT,
        "color-admonition-title--hint": _palette.SAGE,
        "color-admonition-title-background--hint": _palette.SAGE_TINT,
        "color-admonition-title--important": _palette.SAPPHIRE,
        "color-admonition-title-background--important": _palette.SAPPHIRE_TINT,
        "color-admonition-title--warning": _palette.TERRACOTTA,
        "color-admonition-title-background--warning": _palette.TERRACOTTA_TINT,
        "color-admonition-title--caution": _palette.TERRACOTTA,
        "color-admonition-title-background--caution": _palette.TERRACOTTA_TINT,
    },
    "dark_css_variables": {
        "color-brand-primary": "#75bbe2",
        "color-brand-content": "#75bbe2",
        "color-heading": "#9ecbe5",
        "color-sidebar-background": "#11171b",
        "color-code-background": "#161b1f",
        "color-highlighted-background": "#4a2f2c",
        "color-admonition-title--note": _palette.SCHEME_LAVENDER,
        "color-admonition-title-background--note": "#262838",
        "color-admonition-title--tip": "#5cc4b8",
        "color-admonition-title-background--tip": "#1a2d2b",
        "color-admonition-title--hint": "#5cc4b8",
        "color-admonition-title-background--hint": "#1a2d2b",
        "color-admonition-title--important": "#75bbe2",
        "color-admonition-title-background--important": "#172a35",
        "color-admonition-title--warning": _palette.SCHEME_PINK,
        "color-admonition-title-background--warning": "#33221f",
        "color-admonition-title--caution": _palette.SCHEME_PINK,
        "color-admonition-title-background--caution": "#33221f",
    },
}
