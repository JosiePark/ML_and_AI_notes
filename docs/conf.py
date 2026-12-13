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
        "color-brand-primary": _palette.ROSE_DEEP,
        "color-brand-content": _palette.ROSE_DEEP,
        "color-heading": _palette.ROSE_DEEP,
        "color-foreground-primary": _palette.INK,
        "color-foreground-secondary": _palette.MUTED,
        "color-sidebar-background": _palette.BLUSH,
        "color-code-background": _palette.CODE_BACKGROUND,
        "color-highlighted-background": _palette.ROSE_TINT,
        "color-admonition-title--note": _palette.CORNFLOWER,
        "color-admonition-title-background--note": _palette.CORNFLOWER_TINT,
        "color-admonition-title--tip": _palette.PINE,
        "color-admonition-title-background--tip": _palette.PINE_TINT,
        "color-admonition-title--hint": _palette.PINE,
        "color-admonition-title-background--hint": _palette.PINE_TINT,
        "color-admonition-title--important": _palette.ROSE,
        "color-admonition-title-background--important": _palette.ROSE_TINT,
        "color-admonition-title--warning": _palette.OCHRE,
        "color-admonition-title-background--warning": _palette.OCHRE_TINT,
        "color-admonition-title--caution": _palette.OCHRE,
        "color-admonition-title-background--caution": _palette.OCHRE_TINT,
    },
    "dark_css_variables": {
        "color-brand-primary": _palette.ROSE_SOFT,
        "color-brand-content": _palette.ROSE_SOFT,
        "color-heading": _palette.ROSE_SOFT,
        "color-sidebar-background": "#1b1618",
        "color-code-background": "#1e191b",
        "color-highlighted-background": "#4a2433",
        "color-admonition-title--note": "#7fb6e3",
        "color-admonition-title-background--note": "#1a2633",
        "color-admonition-title--tip": "#4cbf9c",
        "color-admonition-title-background--tip": "#142a24",
        "color-admonition-title--hint": "#4cbf9c",
        "color-admonition-title-background--hint": "#142a24",
        "color-admonition-title--important": _palette.ROSE_SOFT,
        "color-admonition-title-background--important": "#33202a",
        "color-admonition-title--warning": "#d6a24a",
        "color-admonition-title-background--warning": "#2e2414",
        "color-admonition-title--caution": "#d6a24a",
        "color-admonition-title-background--caution": "#2e2414",
    },
}
