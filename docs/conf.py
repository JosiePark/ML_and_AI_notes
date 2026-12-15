"""Sphinx configuration for No Black Boxes."""

from importlib.metadata import version as _version

from sphinx.addnodes import pending_xref as _pending_xref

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
# Fonts from Josie's website: Inter for body text, Source Serif 4 for headings.
# Furo's "font-stack" and "font-stack--headings" variables (below) apply them.
_FONTS = (
    "https://fonts.googleapis.com/css2"
    "?family=Inter:ital,wght@0,400..700;1,400..700"
    "&family=Source+Serif+4:opsz,wght@8..60,600..700"
    "&display=swap"
)
html_css_files = [_FONTS, "custom.css"]

# The colour scheme ("plaster and eucalyptus") lives in noblackbox.plotting, so the site
# and the figures match. It has a light and a dark mode: Furo follows the device
# setting, and its toggle cycles through auto, light and dark and remembers the
# choice. "color-heading", "color-accent" and "color-figure-frame" are our own
# variables, used in _static/custom.css. Figures stay white in both modes.
html_theme_options = {
    "light_css_variables": {
        # Fonts are shared by both modes: Furo's dark variables only override colours.
        "font-stack": '"Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif',
        "font-stack--headings": '"Source Serif 4", Georgia, "Times New Roman", serif',
        "color-brand-primary": _palette.EUCALYPTUS_DEEP,
        "color-brand-content": _palette.PLASTER_DEEP,
        "color-heading": _palette.EUCALYPTUS_DEEP,
        "color-accent": _palette.EUCALYPTUS,
        "color-figure-frame": _palette.BEIGE,
        "color-foreground-primary": _palette.INK,
        "color-foreground-secondary": _palette.MUTED,
        "color-background-primary": _palette.BEIGE,
        "color-background-secondary": _palette.CARD,
        "color-background-border": _palette.GRID,
        "color-sidebar-background": _palette.CARD,
        "color-code-background": _palette.CARD,
        "color-highlighted-background": _palette.TERRACOTTA_TINT,
        "color-admonition-background": _palette.CARD,
        "color-admonition-title": _palette.EUCALYPTUS,
        "color-admonition-title-background": _palette.EUCALYPTUS_TINT,
        "color-admonition-title--note": _palette.EUCALYPTUS_DEEP,
        "color-admonition-title-background--note": _palette.EUCALYPTUS_TINT,
        "color-admonition-title--tip": _palette.EUCALYPTUS,
        "color-admonition-title-background--tip": _palette.EUCALYPTUS_TINT,
        "color-admonition-title--hint": _palette.EUCALYPTUS,
        "color-admonition-title-background--hint": _palette.EUCALYPTUS_TINT,
        "color-admonition-title--important": _palette.TERRACOTTA,
        "color-admonition-title-background--important": _palette.TERRACOTTA_TINT,
        "color-admonition-title--warning": _palette.PLASTER_DEEP,
        "color-admonition-title-background--warning": _palette.TERRACOTTA_TINT,
        "color-admonition-title--caution": _palette.PLASTER_DEEP,
        "color-admonition-title-background--caution": _palette.TERRACOTTA_TINT,
    },
    "dark_css_variables": {
        "color-brand-primary": _palette.DARK_HEADING,
        "color-brand-content": _palette.DARK_LINK,
        "color-heading": _palette.DARK_HEADING,
        "color-accent": _palette.EUCALYPTUS,
        "color-figure-frame": _palette.DARK_CARD,
        "color-foreground-primary": _palette.DARK_TEXT,
        "color-foreground-secondary": _palette.DARK_MUTED,
        "color-background-primary": _palette.DARK_BACKGROUND,
        "color-background-secondary": _palette.DARK_CARD,
        "color-background-border": _palette.DARK_BORDER,
        "color-sidebar-background": _palette.DARK_CARD,
        "color-code-background": _palette.DARK_CODE_BACKGROUND,
        "color-highlighted-background": _palette.DARK_TAG_BACKGROUND,
        "color-admonition-background": _palette.DARK_CARD,
        "color-admonition-title": _palette.EUCALYPTUS,
        "color-admonition-title-background": _palette.DARK_DATE_BACKGROUND,
        "color-admonition-title--note": _palette.DARK_HEADING,
        "color-admonition-title-background--note": _palette.DARK_DATE_BACKGROUND,
        "color-admonition-title--tip": _palette.EUCALYPTUS,
        "color-admonition-title-background--tip": _palette.DARK_DATE_BACKGROUND,
        "color-admonition-title--hint": _palette.EUCALYPTUS,
        "color-admonition-title-background--hint": _palette.DARK_DATE_BACKGROUND,
        "color-admonition-title--important": _palette.DARK_LINK,
        "color-admonition-title-background--important": _palette.DARK_TAG_BACKGROUND,
        "color-admonition-title--warning": _palette.DARK_LINK,
        "color-admonition-title-background--warning": _palette.DARK_TAG_BACKGROUND,
        "color-admonition-title--caution": _palette.DARK_LINK,
        "color-admonition-title-background--caution": _palette.DARK_TAG_BACKGROUND,
    },
}


# -- Build steps --------------------------------------------------------------
def _unlink_shape_names(app, doctree):
    """Keep the names in array shapes, e.g. (n_examples, n_features), as plain text.

    Sphinx tries to link every word in a docstring's types. Every objective has
    attributes called n_examples and n_parameters, so those links are ambiguous and
    Sphinx warns about them.
    """
    for node in list(doctree.findall(_pending_xref)):
        is_python = node.get("refdomain") == "py"
        if is_python and node.get("reftarget") in {"n_examples", "n_parameters"}:
            node.replace_self(node.children)


def setup(app):
    app.connect("doctree-read", _unlink_shape_names)
