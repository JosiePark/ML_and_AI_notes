"""Sphinx configuration for ML and AI notes."""

from importlib.metadata import version as _version

project = "ML and AI Notes"
author = "JosiePark"
copyright = "2026, JosiePark"
release = _version("ml-and-ai-notes")

extensions = [
    "myst_nb",  # Markdown (.md) and Jupyter notebook (.ipynb) pages
    "autoapi.extension",  # API reference generated from src/ml_and_ai_notes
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
autoapi_dirs = ["../src/ml_and_ai_notes"]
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
html_title = "ML and AI Notes"
html_static_path = ["_static"]
